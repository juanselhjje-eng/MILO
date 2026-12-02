from core.memory import Memory


def test_messages_and_history(tmp_path):
    memory = Memory(tmp_path / "memory.sqlite3")
    memory.add_message("user", "Hola")
    memory.add_message("assistant", "Hola, soy MILO")
    assert memory.get_history() == [
        {"role": "user", "content": "Hola"},
        {"role": "assistant", "content": "Hola, soy MILO"},
    ]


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
