from typing import Literal

from typing_extensions import TypedDict

Verdict = Literal["supported", "refuted", "not_enough_evidence"]


class Evidence(TypedDict):
    url: str
    content: str


class FactCheckState(TypedDict, total=False):
    claim: str
    evidence: list[Evidence]
    verdict: Verdict
    confidence: float
    justification: str
    reasoning_sound: bool
    critique_notes: str | None
    iteration_count: int
    human_feedback: str | None
    flagged_sources: list[str]
    grounding_ok: bool
