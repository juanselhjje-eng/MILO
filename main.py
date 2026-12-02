"""Interactive MILO console entry point."""
from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

from core.brain import Brain
from core.memory import Memory
from core.skills_loader import SkillsLoader


def main() -> int:
    load_dotenv()
    print("\n╔══════════════════════════════════════╗")
    print("║              MILO ONLINE             ║")
    print("║      Personal AI Assistant v0.1      ║")
    print("╚══════════════════════════════════════╝")
    print("Escribe 'salir' para terminar | /help para comandos\n")

    try:
        memory = Memory()
        skills_loader = SkillsLoader(os.getenv("SKILLS_DIR", "./skills"))
        brain = Brain(memory=memory, skills_loader=skills_loader)
    except (ValueError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    count = brain.refresh_skills()
    print(f"MILO: Sistemas listos. Skills detectadas: {count}. ¿En qué puedo ayudarte?")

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
            print("Comandos: /help, /skills, /memory, /refresh, salir")
            continue
        if command == "/skills":
            for skill in brain.skills:
                print(f"- {skill.name}: {skill.path}")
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
        try:
            print(f"\nMILO: {brain.reply(message)}")
        except Exception as exc:
            print(f"MILO [ERROR]: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
