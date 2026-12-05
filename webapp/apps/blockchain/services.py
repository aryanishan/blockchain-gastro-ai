"""Cryptographic hashing, chain construction, verification, and audit logging."""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from django.conf import settings
from django.db import transaction

from apps.diagnosis.services import compute_sha256_file

from .models import AccessLog, LedgerBlock

GENESIS_PREVIOUS_HASH = "0" * 64


def _canonical_json(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _compute_block_hash(
    index: int,
    timestamp_iso: str,
    event_type: str,
    actor_username: str,
    image_sha256: str,
    payload_sha256: str,
    previous_hash: str,
) -> str:
    canonical_header = _canonical_json(
        {
            "index": index,
            "timestamp_iso": timestamp_iso,
            "event_type": event_type,
            "actor_username": actor_username,
            "image_sha256": image_sha256,
            "payload_sha256": payload_sha256,
            "previous_hash": previous_hash,
        }
    )
    return _sha256_hex(canonical_header)


def _compute_hmac(block_hash: str) -> str:
    secret = settings.BLOCKCHAIN_SIGNING_SECRET.encode("utf-8")
    return hmac.new(secret, block_hash.encode("utf-8"), hashlib.sha256).hexdigest()


def _extract_client_ip(request) -> Optional[str]:
    if request is None:
        return None
    forwarded = request.META.get("HTTP_X_FORWARDED_FOR")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.META.get("REMOTE_ADDR")


@transaction.atomic
def ensure_genesis_block() -> LedgerBlock:
    """Create Block #0 (Genesis) if the ledger is empty."""
    existing = LedgerBlock.objects.select_for_update().order_by("index").first()
    if existing is not None:
        return existing

    timestamp_iso = datetime.now(timezone.utc).isoformat()
    payload_json = _canonical_json(
        {
            "system": "Blockchain Gastro AI",
            "purpose": "Immutable Clinical Record Integrity & Traceable Access Ledger",
            "hash_algorithm": "SHA-256 + HMAC-SHA256",
        }
    )
    payload_sha256 = _sha256_hex(payload_json)
    block_hash = _compute_block_hash(
        index=0,
        timestamp_iso=timestamp_iso,
        event_type=LedgerBlock.EventType.GENESIS,
        actor_username="system",
        image_sha256="",
        payload_sha256=payload_sha256,
        previous_hash=GENESIS_PREVIOUS_HASH,
    )
    return LedgerBlock.objects.create(
        index=0,
        timestamp_iso=timestamp_iso,
        event_type=LedgerBlock.EventType.GENESIS,
        actor=None,
        actor_username="system",
        record=None,
        image_sha256="",
        payload_json=payload_json,
        payload_sha256=payload_sha256,
        previous_hash=GENESIS_PREVIOUS_HASH,
        block_hash=block_hash,
        hmac_signature=_compute_hmac(block_hash),
    )


@transaction.atomic
def append_block(
    event_type: str,
    payload: Dict[str, Any],
    actor=None,
    record=None,
    image_sha256: str = "",
) -> LedgerBlock:
    """Append a new cryptographically chained block to the clinical ledger."""
    ensure_genesis_block()
    last_block = LedgerBlock.objects.select_for_update().order_by("-index").first()
    assert last_block is not None

    next_index = last_block.index + 1
    timestamp_iso = datetime.now(timezone.utc).isoformat()
    actor_username = actor.username if actor and getattr(actor, "is_authenticated", False) else "system"
    payload_json = _canonical_json(payload)
    payload_sha256 = _sha256_hex(payload_json)
    previous_hash = last_block.block_hash

    block_hash = _compute_block_hash(
        index=next_index,
        timestamp_iso=timestamp_iso,
        event_type=event_type,
        actor_username=actor_username,
        image_sha256=image_sha256,
        payload_sha256=payload_sha256,
        previous_hash=previous_hash,
    )
    hmac_sig = _compute_hmac(block_hash)

    return LedgerBlock.objects.create(
        index=next_index,
        timestamp_iso=timestamp_iso,
        event_type=event_type,
        actor=actor if actor and getattr(actor, "is_authenticated", False) else None,
        actor_username=actor_username,
        record=record,
        image_sha256=image_sha256,
        payload_json=payload_json,
        payload_sha256=payload_sha256,
        previous_hash=previous_hash,
        block_hash=block_hash,
        hmac_signature=hmac_sig,
    )


def record_access_event(
    actor,
    action: str,
    resource_type: str,
    resource_id: str = "",
    record=None,
    details: Optional[Dict[str, Any]] = None,
    request=None,
    anchor_on_chain: bool = False,
    event_type: str = LedgerBlock.EventType.RECORD_ACCESSED,
) -> AccessLog:
    """Create a traceable access log entry, optionally anchored on the blockchain ledger."""
    ledger_block = None
    if anchor_on_chain:
        ledger_block = append_block(
            event_type=event_type,
            payload={
                "action": action,
                "resource_type": resource_type,
                "resource_id": resource_id,
                "details": details or {},
            },
            actor=actor,
            record=record,
            image_sha256=record.image_sha256 if record else "",
        )

    is_auth = actor is not None and getattr(actor, "is_authenticated", False)
    return AccessLog.objects.create(
        actor=actor if is_auth else None,
        actor_username=actor.username if is_auth else "anonymous",
        action=action,
        resource_type=resource_type,
        resource_id=str(resource_id),
        record=record,
        ledger_block=ledger_block,
        ip_address=_extract_client_ip(request),
        user_agent=(request.META.get("HTTP_USER_AGENT", "")[:255] if request else ""),
        details=details or {},
    )


def verify_ledger_integrity(verify_records_and_files: bool = True) -> Dict[str, Any]:
    """Verify every block in the ledger plus linked clinical records and image files."""
    ensure_genesis_block()
    blocks = list(LedgerBlock.objects.select_related("record").order_by("index"))

    issues: List[Dict[str, Any]] = []
    block_results: List[Dict[str, Any]] = []
    latest_record_block: Dict[str, LedgerBlock] = {}

    for pos, block in enumerate(blocks):
        block_errors: List[str] = []

        if block.index != pos:
            block_errors.append(f"Expected index {pos}, found {block.index}.")

        if pos == 0:
            if block.previous_hash != GENESIS_PREVIOUS_HASH:
                block_errors.append("Genesis block previous_hash is invalid.")
        else:
            prev_block = blocks[pos - 1]
            if block.previous_hash != prev_block.block_hash:
                block_errors.append(
                    f"Broken chain link: previous_hash does not match Block #{prev_block.index} hash."
                )

        recomputed_payload_hash = _sha256_hex(block.payload_json)
        if recomputed_payload_hash != block.payload_sha256:
            block_errors.append("Payload SHA-256 mismatch (payload was altered).")

        recomputed_block_hash = _compute_block_hash(
            index=block.index,
            timestamp_iso=block.timestamp_iso,
            event_type=block.event_type,
            actor_username=block.actor_username,
            image_sha256=block.image_sha256,
            payload_sha256=block.payload_sha256,
            previous_hash=block.previous_hash,
        )
        if recomputed_block_hash != block.block_hash:
            block_errors.append("Block SHA-256 hash mismatch (block header tampered).")

        expected_hmac = _compute_hmac(block.block_hash)
        if not hmac.compare_digest(expected_hmac, block.hmac_signature):
            block_errors.append("HMAC signature mismatch.")

        if block.record_id and block.event_type in {
            LedgerBlock.EventType.DIAGNOSIS_CREATED,
            LedgerBlock.EventType.CLINICAL_REVIEW,
        }:
            latest_record_block[str(block.record_id)] = block

        is_valid = len(block_errors) == 0
        if not is_valid:
            issues.append({"block_index": block.index, "errors": block_errors})

        block_results.append(
            {
                "index": block.index,
                "event_type": block.event_type,
                "block_hash": block.block_hash,
                "is_valid": is_valid,
                "errors": block_errors,
            }
        )

    record_checks: List[Dict[str, Any]] = []
    if verify_records_and_files:
        for record_id, block in latest_record_block.items():
            rec = block.record
            rec_errors: List[str] = []
            if rec is None:
                rec_errors.append("Linked DiagnosisRecord is missing from database.")
            else:
                expected_payload = _canonical_json(rec.to_canonical_payload())
                if _sha256_hex(expected_payload) != block.payload_sha256:
                    rec_errors.append(
                        f"Database record {rec.case_code} no longer matches anchored Block #{block.index} payload."
                    )
                if rec.image:
                    img_path = Path(rec.image.path)
                    if not img_path.is_file():
                        rec_errors.append(
                            f"Endoscopic image file missing for {rec.case_code}."
                        )
                    else:
                        disk_sha = compute_sha256_file(img_path)
                        if disk_sha != block.image_sha256:
                            rec_errors.append(
                                f"Image file on disk for {rec.case_code} failed SHA-256 verification."
                            )

            if rec_errors:
                issues.append({"record_id": record_id, "errors": rec_errors})
            record_checks.append(
                {
                    "record_id": record_id,
                    "case_code": rec.case_code if rec else "UNKNOWN",
                    "block_index": block.index,
                    "is_valid": len(rec_errors) == 0,
                    "errors": rec_errors,
                }
            )

    return {
        "is_valid": len(issues) == 0,
        "total_blocks": len(blocks),
        "verified_records": len(record_checks),
        "issues": issues,
        "block_results": block_results,
        "record_checks": record_checks,
        "latest_block_hash": blocks[-1].block_hash if blocks else None,
        "verified_at": datetime.now(timezone.utc).isoformat(),
    }
