from langgraph.types import interrupt

from src.state import FactCheckState


def human_review_node(state: FactCheckState) -> dict:
    decision = interrupt({
        "claim": state["claim"],
        "evidence": state.get("evidence", []),
        "verdict": state.get("verdict", "not_enough_evidence"),
        "confidence": state.get("confidence", 0.0),
        "justification": state.get("justification", "The web search returned no evidence."),
    })
    return {
        "verdict": decision.get("verdict", state.get("verdict", "not_enough_evidence")),
        "human_feedback": decision.get("feedback", ""),
    }
