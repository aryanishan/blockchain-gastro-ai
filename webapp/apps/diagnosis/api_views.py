from __future__ import annotations

from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.shortcuts import get_object_or_404
from django.views.decorators.http import require_GET, require_POST

from apps.blockchain.services import record_access_event, verify_ledger_integrity

from .models import DiagnosisRecord
from .services import ModelNotReadyError, get_model_status
from .views import _create_diagnosis_from_upload


@require_GET
def api_health(request):
    status = get_model_status()
    return JsonResponse(
        {
            "status": "ok",
            "torch_available": status["torch_available"],
            "checkpoint_loaded": status["checkpoint_loaded"],
            "architecture": status["architecture"],
            "device": status["device_info"]["device"],
        }
    )


@login_required
@require_GET
def api_model_status(request):
    return JsonResponse(get_model_status())


@login_required
@require_POST
def api_predict(request):
    if not request.user.can_create_diagnosis:
        return JsonResponse({"error": "Permission denied."}, status=403)

    uploaded = request.FILES.get("image")
    patient_ref = request.POST.get("patient_ref", "").strip() or "ANONYMOUS"
    clinical_notes = request.POST.get("clinical_notes", "")
    generate_gradcam = request.POST.get("generate_gradcam", "true").lower() != "false"

    if uploaded is None:
        return JsonResponse({"error": "Missing 'image' file upload."}, status=400)

    try:
        record = _create_diagnosis_from_upload(
            uploaded_file=uploaded,
            patient_ref=patient_ref,
            clinical_notes=clinical_notes,
            generate_gradcam=generate_gradcam,
            user=request.user,
            request=request,
        )
    except (ModelNotReadyError, ValueError) as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    return JsonResponse(
        {
            "id": str(record.id),
            "case_code": record.case_code,
            "patient_ref": record.patient_ref,
            "predicted_class": record.predicted_class,
            "predicted_index": record.predicted_index,
            "confidence": record.confidence,
            "probabilities": record.probabilities,
            "image_sha256": record.image_sha256,
            "image_metadata": record.image_metadata,
            "gradcam_url": record.gradcam_image.url if record.gradcam_image else None,
            "blockchain_block_index": record.blockchain_block_index,
            "blockchain_tx_hash": record.blockchain_tx_hash,
        },
        status=201,
    )


@login_required
@require_GET
def api_records_list(request):
    records = DiagnosisRecord.objects.order_by("-created_at")[:100]
    return JsonResponse(
        {
            "count": len(records),
            "records": [
                {
                    "id": str(r.id),
                    "case_code": r.case_code,
                    "patient_ref": r.patient_ref,
                    "predicted_class": r.predicted_class,
                    "effective_class": r.effective_class,
                    "confidence": r.confidence,
                    "review_status": r.review_status,
                    "image_sha256": r.image_sha256,
                    "blockchain_block_index": r.blockchain_block_index,
                    "blockchain_tx_hash": r.blockchain_tx_hash,
                    "created_at": r.created_at.isoformat(),
                }
                for r in records
            ],
        }
    )


@login_required
@require_GET
def api_record_detail(request, pk):
    record = get_object_or_404(DiagnosisRecord, pk=pk)
    record_access_event(
        actor=request.user,
        action="API_VIEW_RECORD",
        resource_type="DiagnosisRecord",
        resource_id=str(record.id),
        record=record,
        request=request,
    )
    verification = verify_ledger_integrity(verify_records_and_files=True)
    rec_check = next(
        (c for c in verification["record_checks"] if c["record_id"] == str(record.id)),
        {"is_valid": verification["is_valid"], "errors": []},
    )
    return JsonResponse(
        {
            "record": record.to_canonical_payload(),
            "created_at": record.created_at.isoformat(),
            "blockchain_block_index": record.blockchain_block_index,
            "blockchain_tx_hash": record.blockchain_tx_hash,
            "integrity_verified": rec_check["is_valid"],
            "integrity_errors": rec_check["errors"],
        }
    )
