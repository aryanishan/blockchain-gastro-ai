from __future__ import annotations

from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_POST

from .models import AccessLog, LedgerBlock
from .services import ensure_genesis_block, record_access_event, verify_ledger_integrity


@login_required
def ledger_view(request):
    ensure_genesis_block()
    blocks = LedgerBlock.objects.select_related("record", "actor").order_by("-index")[:100]
    access_logs = AccessLog.objects.select_related("record", "ledger_block")[:50]
    verification = verify_ledger_integrity(verify_records_and_files=True)
    return render(
        request,
        "blockchain/ledger.html",
        {
            "blocks": blocks,
            "access_logs": access_logs,
            "verification": verification,
        },
    )


@login_required
@require_GET
def api_chain_list(request):
    ensure_genesis_block()
    blocks = LedgerBlock.objects.select_related("record").order_by("-index")[:200]
    return JsonResponse(
        {
            "count": len(blocks),
            "blocks": [
                {
                    "index": b.index,
                    "timestamp_iso": b.timestamp_iso,
                    "event_type": b.event_type,
                    "actor": b.actor_username,
                    "case_code": b.record.case_code if b.record else None,
                    "image_sha256": b.image_sha256,
                    "payload_sha256": b.payload_sha256,
                    "previous_hash": b.previous_hash,
                    "block_hash": b.block_hash,
                    "hmac_signature": b.hmac_signature,
                }
                for b in blocks
            ],
        }
    )


@login_required
@require_POST
def api_verify_chain(request):
    verification = verify_ledger_integrity(verify_records_and_files=True)
    record_access_event(
        actor=request.user,
        action="VERIFY_CHAIN",
        resource_type="Ledger",
        resource_id="all",
        details={
            "is_valid": verification["is_valid"],
            "total_blocks": verification["total_blocks"],
            "verified_records": verification["verified_records"],
        },
        request=request,
        anchor_on_chain=False,
    )
    return JsonResponse(verification)
