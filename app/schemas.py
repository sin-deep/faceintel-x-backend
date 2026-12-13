from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

DecisionStatus = Literal["MATCH", "NO_MATCH", "INCONCLUSIVE"]


class EnrollRequest(BaseModel):
    user_id: str
    full_name: str
    email: Optional[str] = None
    city: Optional[str] = None
    event_eligible: bool = True
    consent_biometric: bool = True
    consent_research: bool = False
    embedding: List[float] = Field(..., min_length=8)


class VerifyRequest(BaseModel):
    user_id: str
    probe_embedding: List[float] = Field(..., min_length=8)
    sharpness_score: float = Field(..., ge=0.0, le=1.0)
    lighting_score: float = Field(..., ge=0.0, le=1.0)
    requested_claims: List[str] = ["event_eligible"]
    user_approved_claims: List[str] = []


class VerifyResponse(BaseModel):
    decision: DecisionStatus
    similarity_score: float
    calibrated_confidence: float
    quality_passed: bool
    reasons: List[str]
    disclosed_profile: Dict[str, object]
    hidden_fields_count: int