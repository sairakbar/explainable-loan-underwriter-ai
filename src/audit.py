"""
Append-only audit logging for every underwriting decision.

Each decision is written as a single JSON line (JSONL) capturing: inputs,
model version, PD score, decision, top contributing factors, and whether a
human overrode the recommendation — the minimum record set expected under
UK SM&CR / Consumer Duty style model governance for credit decisioning.
"""
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.config import AUDIT_LOG_PATH


def log_decision(
    applicant_input: dict,
    pd_score: float,
    decision: str,
    model_version: str,
    top_factors: list,
    officer_id: str = "system",
    override: bool = False,
    override_reason: str = None,
) -> str:
    AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "record_id": str(uuid.uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "officer_id": officer_id,
        "model_version": model_version,
        "applicant_input": applicant_input,
        "pd_score": round(float(pd_score), 4),
        "decision": decision,
        "top_factors": top_factors,
        "human_override": override,
        "override_reason": override_reason,
    }

    with open(AUDIT_LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")

    return record["record_id"]


def read_audit_log(limit: int = 200) -> list:
    if not Path(AUDIT_LOG_PATH).exists():
        return []
    lines = Path(AUDIT_LOG_PATH).read_text().strip().splitlines()
    records = [json.loads(l) for l in lines[-limit:]]
    return list(reversed(records))
