"""Discover Claude-style skill files and adapt them to Gemini.

Text and JSON skills become contextual instructions. Python scripts are only exposed
as tools when an adjacent *.tool.json manifest exists, and execution requires explicit
approval from the interactive user.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_SKILL_BYTES = 256_000
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".md", ".txt", ".json"}


@dataclass(frozen=True)
class Skill:
    name: str
    path: str
    instructions: str
    tool: dict[str, Any] | None = None
    script_path: str | None = None


class SkillsLoader:
    def __init__(self, skills_dir: str | Path | None = None) -> None:
        configured = skills_dir if skills_dir is not None else (
            os.getenv("SKILLS_DIR") or "./skills"
        )
        directory = Path(configured).expanduser()
        if not directory.is_absolute():
            directory = PROJECT_ROOT / directory
        self.skills_dir = directory.resolve()

    def load(self) -> list[Skill]:
        # A missing or empty SKILLS_DIR is a valid no-skills configuration.
        if not self.skills_dir.exists():
            return []
        if not self.skills_dir.is_dir():
            raise NotADirectoryError(f"SKILLS_DIR is not a directory: {self.skills_dir}")

        loaded: list[Skill] = []
        declared_names: set[str] = set()
        for path in sorted(self.skills_dir.rglob("*")):
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(self.skills_dir)
            if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
                continue
            suffix = path.suffix.lower()
            # A tool manifest configures its neighbouring script; it is not itself
            # another natural-language skill.
            if path.name.endswith(".tool.json") or suffix not in TEXT_SUFFIXES | {".py"}:
                continue
            try:
                if path.stat().st_size > MAX_SKILL_BYTES:
                    continue
                skill = self._load_file(path)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                loaded.append(Skill(path.stem, str(relative), f"Skill parse error: {exc}"))
                continue
            if skill is None:
                continue
            if skill.tool is not None:
                tool_name = skill.tool["name"]
                if tool_name in declared_names:
                    loaded.append(Skill(
                        skill.name, skill.path,
                        f"Tool disabled: duplicate function name '{tool_name}'.",
                    ))
                    continue
                declared_names.add(tool_name)
            loaded.append(skill)
        return loaded

    def _load_file(self, path: Path) -> Skill | None:
        relative = str(path.relative_to(self.skills_dir))
        if path.suffix.lower() == ".py":
            manifest_path = path.with_suffix(".tool.json")
            if not manifest_path.is_file() or manifest_path.is_symlink():
                return Skill(
                    path.stem, relative,
                    "Python reference script. It is not executable as a Gemini tool.",
                )
            if manifest_path.stat().st_size > 64_000:
                raise ValueError("tool manifest is too large")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            tool = self._validate_tool_manifest(manifest, path)
            return Skill(
                path.stem, relative, str(manifest.get("description", "")),
                tool=tool, script_path=str(path.resolve()),
            )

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
    def _validate_tool_manifest(data: Any, script: Path) -> dict[str, Any]:
        if not isinstance(data, dict):
            raise ValueError("tool manifest must be a JSON object")
        name = str(data.get("name", script.stem))
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,63}", name):
            raise ValueError("invalid function name")
        description = str(data.get("description", "External skill tool")).strip()
        if not description or len(description) > 1024:
            raise ValueError("tool description must contain 1 to 1024 characters")
        parameters = data.get("parameters", {"type": "object", "properties": {}})
        if not isinstance(parameters, dict) or parameters.get("type") != "object":
            raise ValueError("parameters must be a JSON Schema object")
        if not isinstance(parameters.get("properties", {}), dict):
            raise ValueError("parameters.properties must be a JSON object")
        required = parameters.get("required", [])
        if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
            raise ValueError("parameters.required must be a list of strings")
        return {"name": name, "description": description, "parameters": parameters}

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
        # The official google-genai SDK models current function schemas through
        # parameters_json_schema. Manifests retain the simple "parameters" key
        # so external skill authors can write ordinary JSON Schema.
        declarations = [
            {
                "name": skill.tool["name"],
                "description": skill.tool["description"],
                "parameters_json_schema": skill.tool["parameters"],
            }
            for skill in available
            if skill.tool is not None
        ]
        return [{"function_declarations": declarations}] if declarations else []

    def execute_tool(
        self, name: str, arguments: dict[str, Any], skills: list[Skill] | None = None
    ) -> str:
        """Run an explicitly manifested Python script with JSON stdin and a timeout.

        This is not an OS sandbox. Only use scripts from a skills folder you trust.
        """
        available = skills if skills is not None else self.load()
        skill = next(
            (item for item in available if item.tool and item.tool["name"] == name),
            None,
        )
        if skill is None or skill.script_path is None:
            raise KeyError(f"Unknown skill tool: {name}")
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")

        script = Path(skill.script_path).resolve()
        if self.skills_dir not in script.parents or script.is_symlink() or not script.is_file():
            raise PermissionError("Skill script is outside SKILLS_DIR or is not a regular file")

        # Do not leak GEMINI_API_KEY or unrelated parent-process secrets to skill scripts.
        safe_env = {
            key: os.environ[key]
            for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "LANG", "LC_ALL")
            if key in os.environ
        }
        safe_env["PYTHONIOENCODING"] = "utf-8"
        completed = subprocess.run(
            [sys.executable, str(script)],
            input=json.dumps(arguments, ensure_ascii=False),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            cwd=str(self.skills_dir),
            env=safe_env,
        )
        if completed.returncode:
            raise RuntimeError(completed.stderr[-4000:] or "Skill script failed")
        return completed.stdout[-12000:]
