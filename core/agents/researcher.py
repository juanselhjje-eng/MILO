"""Research specialist for MILO."""
from __future__ import annotations

from core.agents.base_agent import BaseSubAgent
from core.brain import Brain


class ResearcherAgent(BaseSubAgent):
    def __init__(self, brain: Brain, **kwargs):
        super().__init__(
            brain,
            agent_id="researcher",
            display_name="Investigador",
            specialty="Síntesis de información, búsqueda técnica y análisis documental",
            instructions=(
                "Investiga y sintetiza documentación técnica, compara fuentes, "
                "identifica evidencia, fechas, contradicciones y vacíos de información. "
                "Distingue hechos verificados de inferencias y nunca afirmes que navegaste "
                "por Internet si no existe una skill de búsqueda disponible."
            ),
            skill_keywords=(
                "research", "investigar", "investigacion", "search", "buscar",
                "documentation", "documentacion", "docs", "paper", "sources",
                "fuentes", "analysis", "sintesis", "api", "web", "consulta",
            ),
            **kwargs,
        )
