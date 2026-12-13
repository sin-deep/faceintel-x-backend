import json
from pathlib import Path
from typing import Dict, List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from .qsafe_engine import evaluate_qsafe
from .schemas import EnrollRequest, VerifyRequest, VerifyResponse

app = FastAPI(title="FACEINTEL X API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STATE_FILE = DATA_DIR / "state.json"


def load_state() -> tuple[Dict[str, dict], List[dict]]:
    if STATE_FILE.exists():
        try:
            raw = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            users = raw.get("users_db", {})
            logs = raw.get("audit_logs", [])
            if isinstance(users, dict) and isinstance(logs, list):
                return users, logs
        except Exception:
            pass
    return {}, []


def save_state() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "users_db": USERS_DB,
        "audit_logs": AUDIT_LOGS,
    }
    STATE_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")


USERS_DB, AUDIT_LOGS = load_state()
save_state()


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "FACEINTEL X", "persistence": "json"}


@app.post("/api/enroll")
def enroll_user(req: EnrollRequest):
    if not req.consent_biometric:
        raise HTTPException(
            status_code=400,
            detail="Biometric enrollment ke liye explicit consent zaroori hai.",
        )

    USERS_DB[req.user_id] = {
        "embedding": req.embedding,
        "consent_biometric": req.consent_biometric,
        "consent_research": req.consent_research,
        "profile": {
            "full_name": req.full_name,
            "email": req.email,
            "city": req.city,
            "event_eligible": req.event_eligible,
        },
    }
    AUDIT_LOGS.append(
        {
            "action": "ENROLL",
            "user_id": req.user_id,
            "research_consent": req.consent_research,
        }
    )
    save_state()
    return {"message": "User enrolled with consent", "user_id": req.user_id}


@app.post("/api/verify", response_model=VerifyResponse)
def verify_identity(req: VerifyRequest):
    user = USERS_DB.get(req.user_id)
    if not user or not user.get("consent_biometric"):
        raise HTTPException(
            status_code=404,
            detail="Enrolled consent-verified user nahi mila.",
        )

    decision, sim, conf, q_ok, reasons, disclosed, hidden_count = evaluate_qsafe(
        stored_embedding=user["embedding"],
        probe_embedding=req.probe_embedding,
        sharpness=req.sharpness_score,
        lighting=req.lighting_score,
        profile_data=user["profile"],
        requested_claims=req.requested_claims,
        approved_claims=req.user_approved_claims,
    )

    AUDIT_LOGS.append(
        {
            "action": "VERIFY",
            "user_id": req.user_id,
            "decision": decision,
            "disclosed_keys": list(disclosed.keys()),
        }
    )
    save_state()

    return VerifyResponse(
        decision=decision,
        similarity_score=sim,
        calibrated_confidence=conf,
        quality_passed=q_ok,
        reasons=reasons,
        disclosed_profile=disclosed,
        hidden_fields_count=hidden_count,
    )


@app.delete("/api/users/{user_id}/biometrics")
def delete_biometrics(user_id: str):
    if user_id not in USERS_DB:
        raise HTTPException(status_code=404, detail="User nahi mila.")
    USERS_DB[user_id]["embedding"] = []
    USERS_DB[user_id]["consent_biometric"] = False
    AUDIT_LOGS.append({"action": "DELETE_BIOMETRICS", "user_id": user_id})
    save_state()
    return {
        "message": "Biometric template deleted and consent withdrawn",
        "user_id": user_id,
    }


@app.get("/api/audit-summary")
def get_audit_summary():
    total_verifies = sum(1 for log in AUDIT_LOGS if log["action"] == "VERIFY")
    matches = sum(1 for log in AUDIT_LOGS if log.get("decision") == "MATCH")
    inconclusive = sum(1 for log in AUDIT_LOGS if log.get("decision") == "INCONCLUSIVE")
    return {
        "enrolled_users": len(USERS_DB),
        "total_verifications": total_verifies,
        "matches": matches,
        "inconclusive_abstentions": inconclusive,
    }