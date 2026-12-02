import json

from core.skills_loader import SkillsLoader


def test_loads_markdown_and_json_skills(tmp_path):
    (tmp_path / "basic.md").write_text("# Skill\nResponde con cuidado.", encoding="utf-8")
    (tmp_path / "structured.json").write_text(json.dumps({
        "name": "JSON skill", "instructions": "Usa formato estructurado."
    }), encoding="utf-8")
    loader = SkillsLoader(tmp_path)
    loaded = loader.load()
    assert [skill.name for skill in loaded] == ["basic", "JSON skill"]
    assert "Responde con cuidado" in loader.system_instructions(loaded)


def test_python_scripts_are_not_executable_without_manifest(tmp_path):
    (tmp_path / "unsafe.py").write_text("raise RuntimeError('must not run')", encoding="utf-8")
    skills = SkillsLoader(tmp_path).load()
    assert len(skills) == 1
    assert skills[0].tool is None
