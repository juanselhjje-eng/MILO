from types import SimpleNamespace

from google.genai import types

from core.agents import (
    AssistantAgent,
    CoderAgent,
    ReadOnlyMemory,
    ResearcherAgent,
    SysAdminAgent,
)
import pytest

from core.brain import Brain, GeminiRequestError
from core.memory import Memory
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


def make_brain(tmp_path, responses, *, approval=None):
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir(exist_ok=True)
    memory = Memory(tmp_path / "milo.sqlite3")
    client = FakeClient(responses)
    brain = Brain(
        client=client,
        memory=memory,
        skills_loader=SkillsLoader(skills_dir),
        tool_approval=approval,
    )
    return brain, client


def test_specialists_have_expected_names_and_specialties(tmp_path):
    brain, _ = make_brain(tmp_path, [])
    agents = [
        ResearcherAgent(brain),
        CoderAgent(brain),
        SysAdminAgent(brain),
        AssistantAgent(brain),
    ]
    assert [agent.agent_id for agent in agents] == [
        "researcher", "coder", "sysadmin", "assistant"
    ]
    assert all(agent.specialty for agent in agents)


def test_memory_view_is_read_only_and_shared(tmp_path):
    brain, _ = make_brain(tmp_path, [])
    brain.memory.remember("project", "MILO", "subagentes")
    agent = ResearcherAgent(brain)
    assert isinstance(agent.memory, ReadOnlyMemory)
    assert agent.memory.recall("project")[0]["value"] == "subagentes"
    assert not hasattr(agent.memory, "add_message")
    assert not hasattr(agent.memory, "remember")
    assert not hasattr(agent, "brain")


def test_each_agent_filters_skills_by_specialty(tmp_path):
    brain, _ = make_brain(tmp_path, [])
    skills = tmp_path / "skills"
    (skills / "api_research.md").write_text("Investigar documentación técnica.", encoding="utf-8")
    (skills / "python_github.md").write_text("Revisar código Python y GitHub.", encoding="utf-8")
    (skills / "ubuntu_shell.md").write_text("Comandos Linux y terminal Ubuntu.", encoding="utf-8")
    (skills / "study_calendar.md").write_text("Organización de estudio y agenda.", encoding="utf-8")
    brain.refresh_skills()

    assert [s.name for s in ResearcherAgent(brain).select_relevant_skills()] == ["api_research"]
    assert [s.name for s in CoderAgent(brain).select_relevant_skills()] == ["python_github"]
    assert [s.name for s in SysAdminAgent(brain).select_relevant_skills()] == ["ubuntu_shell"]
    assert [s.name for s in AssistantAgent(brain).select_relevant_skills()] == ["study_calendar"]


def test_agent_runs_with_shared_client_without_writing_memory(tmp_path):
    brain, client = make_brain(
        tmp_path,
        [SimpleNamespace(text="Informe técnico listo.", function_calls=None)],
    )
    brain.memory.add_message("user", "Contexto previo")
    agent = ResearcherAgent(brain)
    result = agent.run("Analiza la documentación de la API")

    assert result == "Informe técnico listo."
    assert len(client.models.requests) == 1
    assert agent.activity()["status"] == "completed"
    assert agent.activity()["api_calls"] == 1
    assert [m["content"] for m in brain.memory.get_history()] == ["Contexto previo"]


def test_agent_script_execution_requires_brain_approval(tmp_path):
    skills = tmp_path / "skills"
    skills.mkdir(exist_ok=True)
    marker = tmp_path / "executed.txt"
    script = skills / "research_tool.py"
    script.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n",
        encoding="utf-8",
    )
    (skills / "research_tool.tool.json").write_text(
        '{"name":"research_lookup","description":"Research lookup tool",'
        '"parameters":{"type":"object","properties":{}}}',
        encoding="utf-8",
    )
    approvals = []
    brain, _ = make_brain(
        tmp_path,
        [
            SimpleNamespace(
                text=None,
                function_calls=[SimpleNamespace(name="research_lookup", args={})],
                candidates=[SimpleNamespace(content=types.Content(
                    role="model",
                    parts=[types.Part.from_function_call(name="research_lookup", args={})],
                ))],
            ),
            SimpleNamespace(text="No se ejecutó la herramienta.", function_calls=None),
        ],
        approval=lambda name, args: approvals.append((name, args)) or False,
    )
    agent = ResearcherAgent(brain)

    assert agent.run("Haz una búsqueda documental") == "No se ejecutó la herramienta."
    assert approvals == [("research_lookup", {})]
    assert not marker.exists()



def test_agent_tool_rounds_are_bounded_and_cannot_loop_forever(tmp_path):
    skills = tmp_path / "skills"
    skills.mkdir(exist_ok=True)
    script = skills / "research_probe.py"
    script.write_text("print('unused')", encoding="utf-8")
    (skills / "research_probe.tool.json").write_text(
        '{"name":"research_probe","description":"Research probe",'
        '"parameters":{"type":"object","properties":{}}}',
        encoding="utf-8",
    )
    call = SimpleNamespace(name="research_probe", args={})
    tool_response = SimpleNamespace(
        text=None,
        function_calls=[call],
        candidates=[SimpleNamespace(content=types.Content(
            role="model",
            parts=[types.Part.from_function_call(name="research_probe", args={})],
        ))],
    )
    approvals = []
    brain, client = make_brain(
        tmp_path,
        [tool_response, tool_response],
        approval=lambda name, args: approvals.append(name) or False,
    )
    agent = ResearcherAgent(brain, max_tool_rounds=1)

    with pytest.raises(GeminiRequestError, match="límite de rondas"):
        agent.run("Investiga con la herramienta")
    assert len(client.models.requests) == 2
    assert approvals == ["research_probe"]


def test_sysadmin_native_tools_are_offered_to_gemini_and_dispatched(tmp_path):
    tool_response = SimpleNamespace(
        text=None,
        function_calls=[SimpleNamespace(name="pc_status", args={})],
        candidates=[SimpleNamespace(content=types.Content(
            role="model",
            parts=[types.Part.from_function_call(name="pc_status", args={})],
        ))],
    )
    brain, client = make_brain(
        tmp_path,
        [tool_response, SimpleNamespace(text="Control local pausado.", function_calls=None)],
    )
    agent = SysAdminAgent(brain)
    agent.pc_control.status = lambda: {"paused": True, "available": False}

    assert agent.run("Consulta el estado del control local") == "Control local pausado."
    request = client.models.requests[0]
    declarations = request["config"].tools[0].function_declarations
    assert any(item.name == "pc_status" for item in declarations)
    tool_message = client.models.requests[1]["contents"][-1]
    assert tool_message.role == "tool"
    assert tool_message.parts[0].function_response.response == {
        "paused": True, "available": False
    }
    assert not hasattr(agent, "brain")
