from langgraph.graph import END

from src.settings import CONFIDENCE_THRESHOLD, MAX_ITER
from src.state import FactCheckState


def route_after_retrieval(state: FactCheckState) -> str:
    if not state.get("evidence"):
        return "human_review"
    return "analysis"


def route_after_critic(state: FactCheckState) -> str:
    if not state.get("grounding_ok", True):
        return "human_review"
    if not state["reasoning_sound"]:
        if state["iteration_count"] < MAX_ITER:
            return "analysis"
        return "human_review"
    if state["confidence"] < CONFIDENCE_THRESHOLD or state["verdict"] == "not_enough_evidence":
        return "human_review"
    return END
