from types import SimpleNamespace

import pytest
from google.genai import errors, types

from core.brain import Brain, GeminiRequestError
from core.memory import Memory
from core.skills_loader import SkillsLoader


class FakeModels:
    def __init__(self, responses=None, error=None):
        self.responses = list(responses or [])
        self.error = error
        self.requests = []

    def generate_content(self, **kwargs):
        self.requests.append(kwargs)
        if self.error is not None:
            raise self.error
        if not self.responses:
            raise AssertionError("Unexpected Gemini request")
        return self.responses.pop(0)


class FakeClient:
    def __init__(self, responses=None, error=None):
        self.models = FakeModels(responses, error)
        self.closed = False

    def close(self):
        self.closed = True


def make_brain(tmp_path, client, **kwargs):
    return Brain(
        client=client,
        memory=Memory(tmp_path / "milo.sqlite3"),
        skills_loader=SkillsLoader(tmp_path / "skills"),
        **kwargs,
    )


def test_reply_uses_mocked_gemini_and_persists_conversation(tmp_path):
    client = FakeClient([SimpleNamespace(text="Hola, soy MILO.", function_calls=None)])
    brain = make_brain(tmp_path, client)
    brain.remember_project("MILO", "Asistente personal")
    answer = brain.reply("Preséntate")

    assert answer == "Hola, soy MILO."
    history = brain.memory.get_history()
    assert history == [
        {"role": "user", "content": "Preséntate"},
        {"role": "assistant", "content": "Hola, soy MILO."},
    ]
    request = client.models.requests[0]
    assert "Asistente personal" in request["config"].system_instruction
    assert request["model"] == "gemini-3.5-flash-lite"


def test_empty_message_is_rejected_without_api_call(tmp_path):
    client = FakeClient()
    brain = make_brain(tmp_path, client)
    with pytest.raises(ValueError):
        brain.reply("  ")
    assert client.models.requests == []


def test_function_call_executes_only_after_explicit_approval(tmp_path):
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    script = skills_dir / "double.py"
    script.write_text(
        "import json, sys\nargs = json.load(sys.stdin)\nprint(args['value'] * 2)\n",
        encoding="utf-8",
    )
    (skills_dir / "double.tool.json").write_text(
        '{"name":"double","description":"Doubles an integer",'
        '"parameters":{"type":"object","properties":{"value":{"type":"integer"}},'
        '"required":["value"]}}',
        encoding="utf-8",
    )
    call = SimpleNamespace(name="double", args={"value": 9})
    model_content = types.Content(
        role="model",
        parts=[types.Part.from_function_call(name="double", args={"value": 9})],
    )
    responses = [
        SimpleNamespace(
            text=None,
            function_calls=[call],
            candidates=[SimpleNamespace(content=model_content)],
        ),
        SimpleNamespace(text="El resultado es 18.", function_calls=None),
    ]
    client = FakeClient(responses)
    approved = []
    brain = make_brain(
        tmp_path,
        client,
        tool_approval=lambda name, args: approved.append((name, args)) or True,
    )

    assert brain.reply("Duplica 9") == "El resultado es 18."
    assert approved == [("double", {"value": 9})]
    assert len(client.models.requests) == 2
    tool_content = client.models.requests[1]["contents"][-1]
    assert tool_content.role == "tool"
    assert tool_content.parts[0].function_response.response == {"result": "18\n"}


def test_tool_call_is_denied_when_no_approval_callback_exists(tmp_path):
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    marker = tmp_path / "executed.txt"
    script = skills_dir / "touch.py"
    script.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n",
        encoding="utf-8",
    )
    (skills_dir / "touch.tool.json").write_text(
        '{"name":"touch","description":"Touch marker",'
        '"parameters":{"type":"object","properties":{}}}',
        encoding="utf-8",
    )
    call = SimpleNamespace(name="touch", args={})
    model_content = types.Content(
        role="model",
        parts=[types.Part.from_function_call(name="touch", args={})],
    )
    client = FakeClient([
        SimpleNamespace(
            text=None,
            function_calls=[call],
            candidates=[SimpleNamespace(content=model_content)],
        ),
        SimpleNamespace(text="No ejecuté la acción.", function_calls=None),
    ])
    brain = make_brain(tmp_path, client)

    assert brain.reply("Ejecuta touch") == "No ejecuté la acción."
    assert not marker.exists()


def test_api_key_errors_are_translated_without_exposing_sdk_details(tmp_path):
    client = FakeClient(error=errors.APIError(401, {"message": "invalid key"}))
    brain = make_brain(tmp_path, client)
    with pytest.raises(GeminiRequestError, match="GEMINI_API_KEY"):
        brain.reply("Hola")


def test_network_timeout_is_reported_as_connection_problem(tmp_path):
    client = FakeClient(error=TimeoutError("timed out"))
    brain = make_brain(tmp_path, client)
    with pytest.raises(GeminiRequestError, match="conectar con Gemini"):
        brain.reply("Hola")


def test_close_releases_sdk_client(tmp_path):
    client = FakeClient([SimpleNamespace(text="ok", function_calls=None)])
    brain = make_brain(tmp_path, client)
    brain.close()
    assert client.closed is True
