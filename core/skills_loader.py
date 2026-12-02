"""Discover Claude-style skill files and adapt their instructions to Gemini.

Scripts are not automatically executed. An explicit adjacent *.tool.json manifest
is required before a Python script can be advertised as a Gemini function tool.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


TEXT_SUFFIXES = {".md", ".txt", ".json"}
MAX_SKILL_BYTES = 256_000


@dataclass(frozen=True)
class Skill:
    name: str
    path: str
    instructions: str
    tool: dict[str, Any] | None = None
    script_path: str | None = None


class SkillsLoader:
    def __init__(self, skills_dir: str | Path | None = None) -> None:
        configured = skills_dir if skills_dir is not None else os.getenv("SKILLS_DIR", "./skills")
        self.skills_dir = Path(configured).expanduser().resolve()

    def load(self) -> list[Skill]:
        if not self.skills_dir.exists():
            return []
        if not self.skills_dir.is_dir():
            raise NotADirectoryError(f"SKILLS_DIR is not a directory: {self.skills_dir}")
        loaded: list[Skill] = []
        for path in sorted(self.skills_dir.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(self.skills_dir)
            if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
                continue
            if path.suffix.lower() not in TEXT_SUFFIXES | {".py"}:
                continue
            if path.stat().st_size > MAX_SKILL_BYTES:
                continue
            try:
                skill = self._load_file(path)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                loaded.append(Skill(path.stem, str(relative), f"Skill parse error: {exc}"))
                continue
            if skill is not None:
                loaded.append(skill)
        return loaded

    def _load_file(self, path: Path) -> Skill | None:
        relative = str(path.relative_to(self.skills_dir))
        if path.suffix.lower() == ".py":
            manifest_path = path.with_suffix(".tool.json")
            if not manifest_path.is_file():
                return Skill(path.stem, relative,
                             "Python reference script. Not executable as a Gemini tool.")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            tool = self._validate_tool_manifest(manifest, path)
            return Skill(path.stem, relative, str(manifest.get("description", "")),
                         tool=tool, script_path=str(path))

        raw = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            document = json.loads(raw)
            if isinstance(document, dict):
                name = str(document.get("name") or path.stem)
                instructions = str(
                    document.get("instructions") or document.get("description")
                    or json.dumps(document, ensure_ascii=False, indent=2)
                )
            else:
                name = path.stem
                instructions = json.dumps(document, ensure_ascii=False, indent=2)
        else:
            name, instructions = path.stem, raw.strip()
        return Skill(name=name, path=relative, instructions=instructions)

    @staticmethod
    def _validate_tool_manifest(data: dict[str, Any], script: Path) -> dict[str, Any]:
        if not isinstance(data, dict):
            raise ValueError("tool manifest must be a JSON object")
        name = str(data.get("name", script.stem))
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,63}", name):
            raise ValueError("invalid function name")
        parameters = data.get("parameters", {"type": "object", "properties": {}})
        if not isinstance(parameters, dict) or parameters.get("type") != "object":
            raise ValueError("parameters must be a JSON Schema object")
        return {
            "name": name,
            "description": str(data.get("description", "External skill tool")),
            "parameters": parameters,
        }

    def system_instructions(self, skills: list[Skill] | None = None) -> str:
        available = skills if skills is not None else self.load()
        if not available:
            return "No external skills are currently available."
        sections = [
            f"### {skill.name} ({skill.path})\n{skill.instructions}"
            for skill in available
        ]
        return "External skills and reference instructions:\n\n" + "\n\n".join(sections)

    def gemini_tools(self, skills: list[Skill] | None = None) -> list[dict[str, Any]]:
        available = skills if skills is not None else self.load()
        declarations = [skill.tool for skill in available if skill.tool is not None]
        return [{"function_declarations": declarations}] if declarations else []

    def execute_tool(
        self, name: str, arguments: dict[str, Any], skills: list[Skill] | None = None
    ) -> str:
        """Execute a specifically manifested script with JSON stdin and a timeout."""
        import subprocess
        import sys

        available = skills if skills is not None else self.load()
        skill = next((item for item in available if item.tool and item.tool["name"] == name), None)
        if skill is None or skill.script_path is None:
            raise KeyError(f"Unknown skill tool: {name}")
        script = Path(skill.script_path).resolve()
        if self.skills_dir not in script.parents:
            raise PermissionError("Skill script is outside SKILLS_DIR")
        completed = subprocess.run(
            [sys.executable, str(script)],
            input=json.dumps(arguments, ensure_ascii=False),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            cwd=str(self.skills_dir),
        )
        if completed.returncode:
            raise RuntimeError(completed.stderr[-4000:] or "Skill script failed")
        return completed.stdout[-12000:]
