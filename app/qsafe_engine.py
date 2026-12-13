import math
from typing import Dict, List, Tuple


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    if len(vec_a) != len(vec_b) or len(vec_a) == 0:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def evaluate_qsafe(
    stored_embedding: List[float],
    probe_embedding: List[float],
    sharpness: float,
    lighting: float,
    profile_data: Dict[str, object],
    requested_claims: List[str],
    approved_claims: List[str],
) -> Tuple[str, float, float, bool, List[str], Dict[str, object], int]:
    reasons: List[str] = []

    min_quality = 0.55
    quality_passed = sharpness >= min_quality and lighting >= min_quality
    if sharpness < min_quality:
        reasons.append("Image sharpness low hai; clear front-facing photo dein.")
    if lighting < min_quality:
        reasons.append("Lighting kam ya uneven hai; better illumination mein try karein.")

    sim = cosine_similarity(stored_embedding, probe_embedding)
    raw_conf = max(0.0, min(1.0, (sim + 1.0) / 2.0))
    quality_penalty = 0.75 if not quality_passed else 1.0
    calibrated_conf = round(raw_conf * quality_penalty, 4)

    accept_threshold = 0.78
    reject_threshold = 0.45

    if not quality_passed and sim < accept_threshold:
        decision = "INCONCLUSIVE"
        reasons.append("Low image quality ke kaaran system ne uncertain match ko abstain kiya.")
    elif sim >= accept_threshold and quality_passed:
        decision = "MATCH"
        reasons.append("Quality checks pass aur similarity threshold se upar hai.")
    elif sim <= reject_threshold:
        decision = "NO_MATCH"
        reasons.append("Similarity score acceptance threshold se kaafi neeche hai.")
    else:
        decision = "INCONCLUSIVE"
        reasons.append("Ambiguous similarity zone: false match rokne ke liye result inconclusive rakha gaya.")

    disclosed: Dict[str, object] = {}
    if decision == "MATCH":
        for claim in requested_claims:
            if claim in approved_claims and claim in profile_data:
                disclosed[claim] = profile_data[claim]
            else:
                reasons.append(f"Claim '{claim}' user consent ya request policy ke kaaran withhold kiya gaya.")
    else:
        reasons.append("Verification MATCH na hone par koi profile data disclose nahi kiya gaya.")

    total_fields = len(profile_data)
    hidden_count = max(0, total_fields - len(disclosed))
    return decision, round(sim, 4), calibrated_conf, quality_passed, reasons, disclosed, hidden_count