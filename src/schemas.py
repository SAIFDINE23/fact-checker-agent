from pydantic import BaseModel, Field

from src.state import Verdict


class AnalysisResult(BaseModel):
    verdict: Verdict = Field(
        description="supported if the evidence confirms the claim, refuted if it contradicts it, "
        "not_enough_evidence if the evidence does not allow a conclusion"
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in the verdict, between 0 and 1")
    justification: str = Field(description="Short justification citing the evidence by number, e.g. [1]")


class CritiqueResult(BaseModel):
    reasoning_sound: bool = Field(description="True if the verdict follows logically from the evidence provided")
    critique_notes: str = Field(
        description="What must be fixed if reasoning_sound is False, otherwise a short confirmation"
    )
