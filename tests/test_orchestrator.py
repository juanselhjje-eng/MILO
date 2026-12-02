import json
from types import SimpleNamespace

from core.brain import Brain
from core.memory import Memory
from core.orchestrator import Orchestrator
from core.skills_loader import SkillsLoader


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def generate_content(self, **kwargs):
        self.requests.append(kwargs)
        if not self.responses:
            raise AssertionError("Unexpected Gemini call")
        response = self.responses.pop(0)
        if callable(response):
            return response(kwargs)
        return response


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)

    def close(self):
        pass


def make_orchestrator(tmp_path, responses, **kwargs):
    client = FakeClient(responses)
    memory = Memory(tmp_path / "milo.sqlite3")
    brain = Brain(
        client=client,
        memory=memory,
        skills_loader=SkillsLoader(tmp_path / "skills"),
    )
    return Orchestrator(brain, **kwargs), brain, client


def response(text):
    return SimpleNamespace(text=text, function_calls=None)


def plan(*, tasks, delegate=True, direct_answer="", reason="Plan de prueba"):
    return response(json.dumps({
        "delegate": delegate,
        "direct_answer": direct_answer,
        "reason": reason,
        "tasks": tasks,
    }, ensure_ascii=False))


def test_orchestrator_delegates_to_one_specialist_and_synthesizes(tmp_path):
    orchestrator, brain, client = make_orchestrator(
        tmp_path,
        [
            plan(tasks=[{"agent": "researcher", "task": "Investiga las opciones"}]),
            response("Hallazgo: opción A es viable."),
            response("MILO recomienda la opción A por su viabilidad."),
        ],
    )

    answer = orchestrator.run("Compara opciones técnicas para mi proyecto")

    assert answer == "MILO recomienda la opción A por su viabilidad."
    assert len(client.models.requests) == 3
    assert orchestrator.status()["last_agents"] == ["researcher"]
    assert orchestrator.status()["agents"][0]["status"] == "completed"
    assert [item["role"] for item in brain.memory.get_history()] == ["user", "assistant"]


def test_orchestrator_delegates_to_multiple_agents_in_sequence(tmp_path):
    orchestrator, _, client = make_orchestrator(
        tmp_path,
        [
            plan(tasks=[
                {"agent": "researcher", "task": "Investiga la documentación"},
                {"agent": "coder", "task": "Revisa la arquitectura de código"},
            ]),
            response("Investigación: documentación oficial disponible."),
            response("Código: conviene separar el servicio."),
            response("Síntesis: documentar primero y separar el servicio después."),
        ],
    )

    answer = orchestrator.run("Investiga la API y revisa nuestra arquitectura")

    assert "separar el servicio" in answer
    assert len(client.models.requests) == 4
    assert orchestrator.status()["last_agents"] == ["researcher", "coder"]
    assert orchestrator.status()["execution_mode"] == "sequential"


def test_direct_request_uses_only_planner_call_and_is_persisted(tmp_path):
    orchestrator, brain, client = make_orchestrator(
        tmp_path,
        [plan(tasks=[], delegate=False, direct_answer="Claro, aquí está la respuesta.")],
    )

    assert orchestrator.run("Hola MILO") == "Claro, aquí está la respuesta."
    assert len(client.models.requests) == 1
    assert brain.memory.get_history() == [
        {"role": "user", "content": "Hola MILO"},
        {"role": "assistant", "content": "Claro, aquí está la respuesta."},
    ]


def test_invalid_duplicate_and_excess_tasks_are_capped(tmp_path):
    tasks = [
        {"agent": "researcher", "task": "Tarea válida uno"},
        {"agent": "unknown-agent", "task": "No permitida"},
        {"agent": "researcher", "task": "Duplicada"},
        {"agent": "coder", "task": "Tarea válida dos"},
        {"agent": "sysadmin", "task": "Tarea que excede el límite"},
    ]
    orchestrator, _, client = make_orchestrator(
        tmp_path,
        [
            plan(tasks=tasks),
            response("Informe de investigación."),
            response("Informe de código."),
            response("Síntesis limitada a dos agentes."),
        ],
        max_agents=2,
    )

    orchestrator.run("Petición compleja")
    assert len(client.models.requests) == 4
    assert orchestrator.status()["last_agents"] == ["researcher", "coder"]


def test_parallel_execution_is_available_and_preserves_plan_order(tmp_path):
    def agent_reply(text):
        return lambda kwargs: response(text)

    def response_by_agent(text_map):
        def generate(kwargs):
            instruction = kwargs["config"].system_instruction
            for agent_id, text in text_map.items():
                if f"Identificador: {agent_id}" in instruction:
                    return response(text)
            raise AssertionError("Unknown specialist prompt")
        return generate

    orchestrator, _, client = make_orchestrator(
        tmp_path,
        [
            plan(tasks=[
                {"agent": "researcher", "task": "Investigar"},
                {"agent": "coder", "task": "Revisar código"},
            ]),
            response_by_agent({
                "researcher": "Resultado research",
                "coder": "Resultado coder",
            }),
            response_by_agent({
                "researcher": "Resultado research",
                "coder": "Resultado coder",
            }),
            response("Informe conjunto"),
        ],
        parallel=True,
        max_workers=2,
    )

    assert orchestrator.run("Coordina investigación y revisión") == "Informe conjunto"
    assert orchestrator.status()["execution_mode"] == "parallel"
    assert orchestrator.status()["last_agents"] == ["researcher", "coder"]
    assert len(client.models.requests) == 4


def test_malformed_plan_fails_closed_without_subagent_calls(tmp_path):
    orchestrator, _, client = make_orchestrator(
        tmp_path,
        [response("No pude construir un plan JSON válido.")],
    )

    assert orchestrator.run("Resuelve esta petición") == "No pude construir un plan JSON válido."
    assert len(client.models.requests) == 1
    assert orchestrator.status()["last_agents"] == []


def test_long_tasks_and_blank_tasks_are_rejected(tmp_path):
    orchestrator, _, client = make_orchestrator(
        tmp_path,
        [
            plan(tasks=[
                {"agent": "researcher", "task": " "},
                {"agent": "coder", "task": "x" * 2_001},
            ], direct_answer="Tareas inválidas"),
        ],
    )
    assert orchestrator.run("Petición con tareas inválidas") == "Tareas inválidas"
    assert len(client.models.requests) == 1
