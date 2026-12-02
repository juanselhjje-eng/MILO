"""Interactive MILO console entry point."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from core.brain import Brain
from core.memory import Memory
from core.orchestrator import Orchestrator
from core.skills_loader import SkillsLoader


PROJECT_ROOT = Path(__file__).resolve().parent


def approve_skill_execution(name: str, arguments: dict[str, Any]) -> bool:
    """Require a visible, per-call confirmation before running external code."""
    print("\nMILO solicita ejecutar una skill externa:")
    print(f"  Herramienta: {name}")
    print(f"  Argumentos: {json.dumps(arguments, ensure_ascii=False, indent=2)}")
    try:
        decision = input("¿Autorizar esta ejecución? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return decision in {"y", "yes", "s", "si", "sí"}


def main() -> int:
    # Resolve .env independently of the directory from which Python was launched.
    load_dotenv(PROJECT_ROOT / ".env")
    print("\n╔══════════════════════════════════════╗")
    print("║              MILO ONLINE             ║")
    print("║      Personal AI Assistant v0.2      ║")
    print("╚══════════════════════════════════════╝")
    print("Escribe 'salir' para terminar | /help para comandos\n")

    memory: Memory | None = None
    brain: Brain | None = None
    try:
        memory = Memory()
        skills_loader = SkillsLoader()
        brain = Brain(
            memory=memory,
            skills_loader=skills_loader,
            tool_approval=approve_skill_execution,
        )
        orchestrator = Orchestrator(brain)
        count = brain.refresh_skills()
        print(f"MILO: Sistemas listos. Skills: {count}. Subagentes: 4. ¿En qué puedo ayudarte?")

        while True:
            try:
                message = input("\nTú: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nMILO: Cerrando sesión. Hasta pronto.")
                break
            if not message:
                continue
            command = message.lower()
            if command in {"salir", "exit", "quit"}:
                print("MILO: Cerrando sesión. Hasta pronto.")
                break
            if command == "/help":
                print("Comandos: /help, /skills, /memory, /refresh, /agents, salir")
                continue
            if command == "/skills":
                for skill in brain.skills:
                    print(f"- {skill.name}: {skill.path}")
                if not brain.skills:
                    print("No hay skills disponibles.")
                continue
            if command == "/memory":
                records = memory.recall()
                if records:
                    for record in records:
                        print(f"- [{record['category']}] {record['key']}: {record['value']}")
                else:
                    print("No hay recuerdos guardados.")
                continue
            if command == "/refresh":
                print(f"Skills recargadas: {brain.refresh_skills()}")
                continue
            if command == "/agents":
                print(orchestrator.status_report())
                continue
            try:
                print(f"\nMILO: {orchestrator.run(message)}")
            except Exception as exc:
                print(f"MILO [ERROR]: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 0
    except (ValueError, OSError) as exc:
        print(f"[ERROR DE CONFIGURACIÓN]: {exc}", file=sys.stderr)
        return 1
    finally:
        if brain is not None:
            brain.close()
        if memory is not None:
            memory.close()


if __name__ == "__main__":
    raise SystemExit(main())
