"""Bounded task planner and report synthesizer for MILO's specialist team."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from google.genai import types

from core.agents import (
    AssistantAgent,
    BaseSubAgent,
    CoderAgent,
    ResearcherAgent,
    SysAdminAgent,
)
from core.brain import Brain


AGENT_ORDER = ("researcher", "coder", "sysadmin", "assistant")
MAX_TASK_CHARACTERS = 2_000


class Orchestrator:
    """Plan once, run a bounded set of specialists, then synthesize one MILO answer.

    Specialists cannot access this orchestrator, so recursive delegation is impossible.
    Sequential execution is the default; parallel execution is an explicit opt-in.
    """

    def __init__(
        self,
        brain: Brain,
        *,
        agents: dict[str, BaseSubAgent] | None = None,
        max_agents: int = 3,
        parallel: bool = False,
        max_workers: int = 3,
    ) -> None:
        if not 1 <= max_agents <= len(AGENT_ORDER):
            raise ValueError(f"max_agents must be between 1 and {len(AGENT_ORDER)}")
        if max_workers < 1:
            raise ValueError("max_workers must be positive")
        self.brain = brain
        self.max_agents = max_agents
        self.parallel = parallel
        self.max_workers = min(max_workers, max_agents)
        self.agents = agents or {
            "researcher": ResearcherAgent(brain),
            "coder": CoderAgent(brain),
            "sysadmin": SysAdminAgent(brain),
            "assistant": AssistantAgent(brain),
        }
        if not self.agents or any(key not in AGENT_ORDER for key in self.agents):
            raise ValueError("agents must use the known MILO agent identifiers")
        self._lock = threading.RLock()
        self._state: dict[str, Any] = {
            "status": "idle",
            "runs": 0,
            "last_request": "",
            "last_agents": [],
            "last_error": "",
            "execution_mode": "parallel" if parallel else "sequential",
        }

    def _planner_instruction(self) -> str:
        descriptions = "\n".join(
            f"- {agent_id}: {self.agents[agent_id].specialty}"
            for agent_id in AGENT_ORDER if agent_id in self.agents
        )
        return (
            "Eres el planificador del equipo de MILO. Decide si la petición necesita "
            "especialistas. Devuelve exclusivamente un objeto JSON válido con esta forma: "
            '{"delegate":false,"direct_answer":"...","reason":"...","tasks":[]} o '
            '{"delegate":true,"direct_answer":"","reason":"...","tasks":'
            '[{"agent":"researcher","task":"subtarea concreta"}]}. '
            "Selecciona solo agentes de la lista; no inventes identificadores. "
            f"Máximo {self.max_agents} agentes distintos. Cada tarea debe ser autónoma, "
            f"específica y de máximo {MAX_TASK_CHARACTERS} caracteres. "
            "No delegues tareas triviales: en ese caso responde directamente en direct_answer. "
            "No ordenes acciones externas irreversibles ni afirmes que ya se ejecutaron.\n\n"
            f"Agentes disponibles:\n{descriptions}\n\n"
            f"Contexto de memoria del usuario:\n{self.brain._context()}"
        )

    def _create_plan(self, request: str) -> tuple[dict[str, Any], str]:
        contents = [types.Content(
            role="user",
            parts=[types.Part.from_text(text=request.strip())],
        )]
        response = self.brain.generate_with_context(
            contents,
            self._planner_instruction(),
            skills=[],
            use_tools=False,
            response_mime_type="application/json",
        )
        raw_text = (getattr(response, "text", None) or "").strip()
        try:
            decoder = json.JSONDecoder()
            start = raw_text.find("{")
            if start < 0:
                raise ValueError("No JSON object was returned")
            plan, _ = decoder.raw_decode(raw_text[start:])
            if not isinstance(plan, dict):
                raise ValueError("Plan must be a JSON object")
            return plan, raw_text
        except (json.JSONDecodeError, ValueError):
            # Fail closed: malformed planning output is treated as a direct answer,
            # never as permission to delegate arbitrary work.
            return {
                "delegate": False,
                "direct_answer": raw_text or (
                    "No pude estructurar un plan seguro. Reformula la petición, por favor."
                ),
                "reason": "La respuesta del planificador no contenía JSON válido.",
                "tasks": [],
            }, raw_text

    def _validated_tasks(self, plan: dict[str, Any]) -> list[dict[str, str]]:
        if plan.get("delegate") is not True:
            return []
        raw_tasks = plan.get("tasks")
        if not isinstance(raw_tasks, list):
            return []
        tasks: list[dict[str, str]] = []
        seen: set[str] = set()
        for item in raw_tasks:
            if not isinstance(item, dict):
                continue
            agent_id = item.get("agent")
            task = item.get("task")
            if not isinstance(agent_id, str) or agent_id not in self.agents:
                continue
            if agent_id in seen:
                continue
            if not isinstance(task, str) or not task.strip():
                continue
            if len(task) > MAX_TASK_CHARACTERS:
                continue
            seen.add(agent_id)
            tasks.append({"agent": agent_id, "task": task.strip()})
            if len(tasks) >= self.max_agents:
                break
        return tasks

    def _run_one(self, agent_id: str, task: str) -> dict[str, str]:
        agent = self.agents[agent_id]
        try:
            result = agent.run(task)
            return {"agent": agent_id, "status": "completed", "result": result}
        except Exception as exc:
            return {
                "agent": agent_id,
                "status": "failed",
                "result": f"{type(exc).__name__}: {str(exc)[:500]}",
            }

    def _execute_tasks(self, tasks: list[dict[str, str]]) -> list[dict[str, str]]:
        if not self.parallel or len(tasks) < 2:
            return [self._run_one(task["agent"], task["task"]) for task in tasks]

        results: dict[str, dict[str, str]] = {}
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(tasks))) as executor:
            futures = {
                executor.submit(self._run_one, task["agent"], task["task"]): task["agent"]
                for task in tasks
            }
            for future in as_completed(futures):
                agent_id = futures[future]
                results[agent_id] = future.result()
        # Preserve planner order in the final report even when execution is parallel.
        return [results[task["agent"]] for task in tasks]

    def _synthesize(
        self,
        request: str,
        reason: str,
        results: list[dict[str, str]],
    ) -> str:
        payload = json.dumps(results, ensure_ascii=False, indent=2)
        instruction = (
            "Eres MILO, orquestador principal. Consolida los informes de tus subagentes "
            "en una respuesta única, coherente, directa y profesional en el idioma del usuario. "
            "Diferencia los resultados correctos de las tareas fallidas, señala incertidumbres "
            "y evita repetir contenido. No inventes hechos ni acciones.\n\n"
            f"Motivo de delegación: {reason}\n"
            f"Petición original: {request}\n"
            f"Informes de subagentes:\n{payload}"
        )
        response = self.brain.generate_with_context(
            [types.Content(
                role="user",
                parts=[types.Part.from_text(text="Consolida los informes en la respuesta final.")],
            )],
            instruction,
            skills=[],
            use_tools=False,
        )
        answer = (getattr(response, "text", None) or "").strip()
        if not answer:
            return "He recibido los informes, pero no pude generar una síntesis textual.\n\n" + payload
        return answer

    def run(self, request: str) -> str:
        if not isinstance(request, str) or not request.strip():
            raise ValueError("La petición no puede estar vacía.")
        with self._lock:
            self._state.update({
                "status": "planning",
                "runs": self._state["runs"] + 1,
                "last_request": request.strip()[:500],
                "last_agents": [],
                "last_error": "",
            })
        try:
            plan, raw_plan = self._create_plan(request)
            tasks = self._validated_tasks(plan)
            reason = str(plan.get("reason") or "Delegación por especialidad.")
            if not tasks:
                answer = str(plan.get("direct_answer") or raw_plan or "").strip()
                if not answer:
                    answer = "No pude identificar una respuesta ni subtareas válidas."
                with self._lock:
                    self._state.update({
                        "status": "completed",
                        "last_agents": [],
                    })
            else:
                agent_ids = [task["agent"] for task in tasks]
                with self._lock:
                    self._state.update({
                        "status": "delegating",
                        "last_agents": list(agent_ids),
                    })
                results = self._execute_tasks(tasks)
                with self._lock:
                    self._state["status"] = "synthesizing"
                answer = self._synthesize(request, reason, results)
                with self._lock:
                    self._state["status"] = "completed"

            # One authoritative conversation turn is stored after the final answer;
            # workers only receive a read-only view and cannot pollute shared history.
            self.brain.memory.add_message("user", request.strip())
            self.brain.memory.add_message("assistant", answer)
            return answer
        except Exception as exc:
            with self._lock:
                self._state.update({
                    "status": "failed",
                    "last_error": f"{type(exc).__name__}: {str(exc)[:500]}",
                })
            raise

    def status(self) -> dict[str, Any]:
        with self._lock:
            state = dict(self._state)
        state["agents"] = [
            self.agents[agent_id].activity()
            for agent_id in AGENT_ORDER if agent_id in self.agents
        ]
        return state

    def status_report(self) -> str:
        snapshot = self.status()
        lines = [
            "EQUIPO DE SUBAGENTES MILO",
            f"Orquestador: {snapshot['status']} | ejecuciones: {snapshot['runs']} "
            f"| modo: {snapshot['execution_mode']}",
        ]
        for agent in snapshot["agents"]:
            lines.append(
                f"- {agent['name']} [{agent['agent_id']}]: {agent['status']} "
                f"| ejecuciones: {agent['runs']} | llamadas Gemini: {agent['api_calls']}"
            )
            if agent["last_task"]:
                lines.append(f"  Última tarea: {agent['last_task']}")
            if agent["last_error"]:
                lines.append(f"  Error: {agent['last_error']}")
        if snapshot["last_error"]:
            lines.append(f"Último error del orquestador: {snapshot['last_error']}")
        return "\n".join(lines)
