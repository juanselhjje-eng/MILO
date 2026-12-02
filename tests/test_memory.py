import pytest

from core.memory import Memory


def test_messages_and_history(tmp_path):
    memory = Memory(tmp_path / "memory.sqlite3")
    memory.add_message("user", "Hola")
    memory.add_message("assistant", "Hola, soy MILO")
    assert memory.get_history() == [
        {"role": "user", "content": "Hola"},
        {"role": "assistant", "content": "Hola, soy MILO"},
    ]
    memory.close()


def test_structured_memories_are_upserted(tmp_path):
    memory = Memory(tmp_path / "memory.sqlite3")
    memory.remember("project", "MILO", "fase 1")
    memory.remember("project", "MILO", "fase 2")
    memory.remember("preference", "language", "es")
    assert memory.recall() == [
        {"category": "preference", "key": "language", "value": "es"},
        {"category": "project", "key": "MILO", "value": "fase 2"},
    ]
    assert memory.forget("project", "MILO") is True
    assert memory.forget("project", "MILO") is False
    memory.close()


def test_in_memory_database_persists_across_operations():
    memory = Memory(":memory:")
    memory.add_message("user", "El dato debe sobrevivir a otra conexión")
    memory.remember("fact", "favorite_color", "morado")
    assert memory.get_history()[0]["content"] == "El dato debe sobrevivir a otra conexión"
    assert memory.recall("fact")[0]["value"] == "morado"
    memory.close()


def test_invalid_inputs_are_rejected(tmp_path):
    memory = Memory(tmp_path / "memory.sqlite3")
    with pytest.raises(ValueError):
        memory.add_message("robot", "Hola")
    with pytest.raises(ValueError):
        memory.add_message("user", "   ")
    with pytest.raises(ValueError):
        memory.get_history(0)
    with pytest.raises(ValueError):
        memory.remember("unknown", "key", "value")
    with pytest.raises(ValueError):
        memory.recall("unknown")
    memory.close()
