"""Personal productivity specialist for MILO."""
from __future__ import annotations

from core.agents.base_agent import BaseSubAgent
from core.brain import Brain


class AssistantAgent(BaseSubAgent):
    def __init__(self, brain: Brain, **kwargs):
        super().__init__(
            brain,
            agent_id="assistant",
            display_name="Gestor Diario",
            specialty="Estudio, correos, agenda, planificación y tareas personales",
            instructions=(
                "Ayuda a priorizar, organizar y convertir objetivos en pasos concretos. "
                "Redacta borradores de correo y planes de estudio. Nunca envíes mensajes, "
                "modifiques agendas ni crees compromisos sin una integración y aprobación."
            ),
            skill_keywords=(
                "calendar", "agenda", "email", "correo", "mail", "study",
                "estudio", "task", "tasks", "tarea", "tareas", "daily",
                "productivity", "productividad", "planning", "planificacion",
                "reminder", "recordatorio", "schedule", "organizacion",
            ),
            **kwargs,
        )
