from src.clients import llm
from src.schemas import CritiqueResult
from src.state import FactCheckState
from src.utils import format_evidence

critic_llm = llm.with_structured_output(CritiqueResult)

PROMPT = """You audit the work of a fact-checker.

Claim:
"{claim}"

Evidence:
{evidence}

Proposed verdict: {verdict} (confidence {confidence})
Justification: {justification}

Check ONLY whether the verdict follows logically from the evidence.
Mark the reasoning as not sound if it ignores contradicting evidence, uses information
that is not in the evidence, or draws a conclusion the evidence does not support.
Do NOT judge whether there is enough evidence: only whether it is used correctly."""


def critic_node(state: FactCheckState) -> dict:
    prompt = PROMPT.format(
        claim=state["claim"],
        evidence=format_evidence(state.get("evidence", [])),
        verdict=state["verdict"],
        confidence=state["confidence"],
        justification=state["justification"],
    )
    result = critic_llm.invoke(prompt)
    return {
        "reasoning_sound": result.reasoning_sound,
        "critique_notes": result.critique_notes,
        "iteration_count": state.get("iteration_count", 0) + 1,
    }
