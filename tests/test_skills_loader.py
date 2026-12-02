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


def test_missing_or_empty_skills_directory_is_valid(tmp_path):
    assert SkillsLoader(tmp_path / "does-not-exist").load() == []
    assert SkillsLoader(tmp_path).load() == []


def test_python_scripts_need_manifest_and_manifest_is_not_a_skill(tmp_path):
    script = tmp_path / "unsafe.py"
    script.write_text("raise RuntimeError('must not run')", encoding="utf-8")
    loader = SkillsLoader(tmp_path)
    loaded = loader.load()
    assert len(loaded) == 1
    assert loaded[0].tool is None

    (tmp_path / "unsafe.tool.json").write_text(json.dumps({
        "name": "unsafe_tool",
        "description": "Runs the explicitly approved example skill",
        "parameters": {
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
        },
    }), encoding="utf-8")
    loaded = loader.load()
    assert len(loaded) == 1
    assert loaded[0].tool["name"] == "unsafe_tool"
    declaration = loader.gemini_tools(loaded)[0]["function_declarations"][0]
    assert declaration["name"] == "unsafe_tool"
    assert declaration["parameters_json_schema"]["properties"]["value"]["type"] == "integer"


def test_duplicate_tool_names_are_disabled(tmp_path):
    manifest = {
        "name": "duplicate_tool",
        "description": "Duplicate",
        "parameters": {"type": "object", "properties": {}},
    }
    for filename in ("one.py", "two.py"):
        (tmp_path / filename).write_text("print('ok')", encoding="utf-8")
        (tmp_path / filename.replace(".py", ".tool.json")).write_text(
            json.dumps(manifest), encoding="utf-8"
        )
    loaded = SkillsLoader(tmp_path).load()
    assert sum(skill.tool is not None for skill in loaded) == 1
    assert any("duplicate function name" in skill.instructions for skill in loaded)


def test_invalid_json_is_reported_without_crashing(tmp_path):
    (tmp_path / "broken.json").write_text("{not valid json", encoding="utf-8")
    loaded = SkillsLoader(tmp_path).load()
    assert len(loaded) == 1
    assert "Skill parse error" in loaded[0].instructions
