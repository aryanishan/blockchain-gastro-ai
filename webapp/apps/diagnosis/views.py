from __future__ import annotations

import json
import tempfile
from pathlib import Path

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.files.base import ContentFile
from django.core.paginator import Paginator
from django.db import transaction
from django.db.models import Count, Q
from django.http import HttpResponseForbidden, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone

from src.config import TARGET_CLASSES

from apps.blockchain.models import AccessLog, LedgerBlock
from apps.blockchain.services import (
    append_block,
    ensure_genesis_block,
    record_access_event,
    verify_ledger_integrity,
)

from .forms import CheckpointUploadForm, ClinicalReviewForm, EndoscopyUploadForm
from .models import DiagnosisRecord
from .services import (
    ModelNotReadyError,
    compute_sha256_bytes,
    get_model_status,
    run_endoscopy_inference,
    save_uploaded_checkpoint,
)


def _create_diagnosis_from_upload(
    *,
    uploaded_file,
    patient_ref: str,
    clinical_notes: str,
    generate_gradcam: bool,
    user,
    request,
) -> DiagnosisRecord:
    """Shared pipeline: validate image, run EfficientNet-B0 inference, save record, anchor on blockchain."""
    raw_bytes = uploaded_file.read()
    image_sha256 = compute_sha256_bytes(raw_bytes)
    suffix = Path(uploaded_file.name).suffix or ".jpg"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_img:
        tmp_img.write(raw_bytes)
        tmp_path = Path(tmp_img.name)

    try:
        inference = run_endoscopy_inference(
            image_path=tmp_path,
            generate_gradcam=generate_gradcam,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    with transaction.atomic():
        record = DiagnosisRecord(
            patient_ref=patient_ref.strip(),
            created_by=user,
            original_filename=Path(uploaded_file.name).name[:255],
            image_sha256=image_sha256,
            image_metadata=inference["image_metadata"],
            predicted_class=inference["predicted_class"],
            predicted_index=inference["predicted_index"],
            confidence=inference["confidence"],
            probabilities=inference["probabilities"],
            architecture=inference["architecture"],
            checkpoint_name=inference["checkpoint_name"],
            checkpoint_sha256=inference["checkpoint_sha256"],
            clinical_notes=clinical_notes.strip(),
        )
        record.image.save(
            f"{image_sha256[:16]}{suffix}",
            ContentFile(raw_bytes),
            save=False,
        )
        if inference.get("gradcam_png"):
            record.gradcam_image.save(
                f"{image_sha256[:16]}_gradcam.png",
                ContentFile(inference["gradcam_png"]),
                save=False,
            )
        record.save()

        block = append_block(
            event_type=LedgerBlock.EventType.DIAGNOSIS_CREATED,
            payload=record.to_canonical_payload(),
            actor=user,
            record=record,
            image_sha256=record.image_sha256,
        )
        record.blockchain_block_index = block.index
        record.blockchain_tx_hash = block.block_hash
        record.save(update_fields=["blockchain_block_index", "blockchain_tx_hash"])

        record_access_event(
            actor=user,
            action="CREATE_DIAGNOSIS",
            resource_type="DiagnosisRecord",
            resource_id=str(record.id),
            record=record,
            details={
                "case_code": record.case_code,
                "predicted_class": record.predicted_class,
                "confidence": round(record.confidence, 4),
                "block_index": block.index,
            },
            request=request,
            anchor_on_chain=False,
        )
    return record


@login_required
def dashboard_view(request):
    ensure_genesis_block()
    total_cases = DiagnosisRecord.objects.count()
    confirmed_cases = DiagnosisRecord.objects.filter(
        review_status__in=[
            DiagnosisRecord.ReviewStatus.CONFIRMED,
            DiagnosisRecord.ReviewStatus.OVERRIDDEN,
        ]
    ).count()
    pending_cases = DiagnosisRecord.objects.filter(
        review_status=DiagnosisRecord.ReviewStatus.PENDING
    ).count()

    class_counts_qs = (
        DiagnosisRecord.objects.values("predicted_class")
        .annotate(count=Count("id"))
        .order_by("predicted_class")
    )
    class_count_map = {cls: 0 for cls in TARGET_CLASSES}
    for row in class_counts_qs:
        class_count_map[row["predicted_class"]] = row["count"]

    recent_records = DiagnosisRecord.objects.select_related("created_by")[:6]
    recent_logs = AccessLog.objects.select_related("record")[:8]
    verification = verify_ledger_integrity(verify_records_and_files=True)
    model_status = get_model_status()

    return render(
        request,
        "diagnosis/dashboard.html",
        {
            "total_cases": total_cases,
            "confirmed_cases": confirmed_cases,
            "pending_cases": pending_cases,
            "total_blocks": verification["total_blocks"],
            "chain_valid": verification["is_valid"],
            "recent_records": recent_records,
            "recent_logs": recent_logs,
            "class_counts_json": json.dumps(class_count_map),
            "model_status": model_status,
        },
    )


@login_required
def analyze_view(request):
    if request.method == "POST":
        if not request.user.can_create_diagnosis:
            msg = "Your account role does not have permission to submit diagnostic analyses."
            if request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return JsonResponse({"error": msg}, status=403)
            return HttpResponseForbidden(msg)

        form = EndoscopyUploadForm(request.POST, request.FILES)
        if not form.is_valid():
            if request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return JsonResponse({"error": "Invalid form input.", "errors": form.errors}, status=400)
            return render(
                request,
                "diagnosis/analyze.html",
                {"form": form, "model_status": get_model_status()},
            )

        try:
            record = _create_diagnosis_from_upload(
                uploaded_file=form.cleaned_data["image"],
                patient_ref=form.cleaned_data["patient_ref"],
                clinical_notes=form.cleaned_data["clinical_notes"],
                generate_gradcam=form.cleaned_data["generate_gradcam"],
                user=request.user,
                request=request,
            )
        except (ModelNotReadyError, ValueError) as exc:
            if request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return JsonResponse({"error": str(exc)}, status=400)
            messages.error(request, str(exc))
            return render(
                request,
                "diagnosis/analyze.html",
                {"form": form, "model_status": get_model_status()},
            )

        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return JsonResponse(
                {
                    "id": str(record.id),
                    "case_code": record.case_code,
                    "patient_ref": record.patient_ref,
                    "predicted_class": record.predicted_class,
                    "confidence": record.confidence,
                    "probabilities": record.probabilities,
                    "image_url": record.image.url,
                    "gradcam_url": record.gradcam_image.url if record.gradcam_image else None,
                    "image_sha256": record.image_sha256,
                    "image_metadata": record.image_metadata,
                    "blockchain_block_index": record.blockchain_block_index,
                    "blockchain_tx_hash": record.blockchain_tx_hash,
                    "detail_url": reverse("diagnosis:record_detail", args=[record.id]),
                }
            )

        messages.success(
            request,
            f"Case {record.case_code} classified as {record.predicted_class} "
            f"and anchored in Block #{record.blockchain_block_index}.",
        )
        return redirect("diagnosis:record_detail", pk=record.id)

    form = EndoscopyUploadForm()
    return render(
        request,
        "diagnosis/analyze.html",
        {"form": form, "model_status": get_model_status()},
    )


@login_required
def records_list_view(request):
    query = request.GET.get("q", "").strip()
    cls_filter = request.GET.get("class", "").strip()
    status_filter = request.GET.get("status", "").strip()

    qs = DiagnosisRecord.objects.select_related("created_by", "reviewed_by")
    if query:
        qs = qs.filter(
            Q(case_code__icontains=query)
            | Q(patient_ref__icontains=query)
            | Q(blockchain_tx_hash__icontains=query)
            | Q(image_sha256__icontains=query)
        )
    if cls_filter:
        qs = qs.filter(predicted_class=cls_filter)
    if status_filter:
        qs = qs.filter(review_status=status_filter)

    paginator = Paginator(qs, 12)
    page_obj = paginator.get_page(request.GET.get("page"))

    return render(
        request,
        "diagnosis/records_list.html",
        {
            "page_obj": page_obj,
            "query": query,
            "cls_filter": cls_filter,
            "status_filter": status_filter,
            "review_choices": DiagnosisRecord.ReviewStatus.choices,
        },
    )


@login_required
def record_detail_view(request, pk):
    record = get_object_or_404(
        DiagnosisRecord.objects.select_related("created_by", "reviewed_by"),
        pk=pk,
    )

    if request.method == "POST":
        if not request.user.can_review_clinical:
            return HttpResponseForbidden(
                "Only clinicians or administrators can submit clinical reviews."
            )
        review_form = ClinicalReviewForm(request.POST)
        if review_form.is_valid():
            with transaction.atomic():
                record.review_status = review_form.cleaned_data["review_status"]
                record.clinician_override_class = (
                    review_form.cleaned_data["clinician_override_class"]
                    if record.review_status == DiagnosisRecord.ReviewStatus.OVERRIDDEN
                    else ""
                )
                record.clinical_notes = review_form.cleaned_data["clinical_notes"].strip()
                record.reviewed_by = request.user
                record.reviewed_at = timezone.now()
                record.save()

                block = append_block(
                    event_type=LedgerBlock.EventType.CLINICAL_REVIEW,
                    payload=record.to_canonical_payload(),
                    actor=request.user,
                    record=record,
                    image_sha256=record.image_sha256,
                )
                record.blockchain_block_index = block.index
                record.blockchain_tx_hash = block.block_hash
                record.save(update_fields=["blockchain_block_index", "blockchain_tx_hash"])

                record_access_event(
                    actor=request.user,
                    action="CLINICAL_REVIEW",
                    resource_type="DiagnosisRecord",
                    resource_id=str(record.id),
                    record=record,
                    details={
                        "case_code": record.case_code,
                        "review_status": record.review_status,
                        "effective_class": record.effective_class,
                        "block_index": block.index,
                    },
                    request=request,
                    anchor_on_chain=False,
                )
            messages.success(
                request,
                f"Clinical review saved and anchored on Block #{block.index}.",
            )
            return redirect("diagnosis:record_detail", pk=record.id)
    else:
        review_form = ClinicalReviewForm(
            initial={
                "review_status": record.review_status,
                "clinician_override_class": record.clinician_override_class,
                "clinical_notes": record.clinical_notes,
            }
        )
        record_access_event(
            actor=request.user,
            action="VIEW_RECORD",
            resource_type="DiagnosisRecord",
            resource_id=str(record.id),
            record=record,
            details={"case_code": record.case_code},
            request=request,
            anchor_on_chain=False,
        )

    ledger_blocks = record.ledger_blocks.order_by("-index")
    access_logs = record.access_logs.all()[:20]
    verification = verify_ledger_integrity(verify_records_and_files=True)
    record_check = next(
        (c for c in verification["record_checks"] if c["record_id"] == str(record.id)),
        {"is_valid": verification["is_valid"], "errors": []},
    )

    sorted_probs = sorted(
        record.probabilities.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    return render(
        request,
        "diagnosis/record_detail.html",
        {
            "record": record,
            "sorted_probs": sorted_probs,
            "review_form": review_form,
            "ledger_blocks": ledger_blocks,
            "access_logs": access_logs,
            "record_check": record_check,
        },
    )


@login_required
def record_export_json_view(request, pk):
    record = get_object_or_404(DiagnosisRecord, pk=pk)
    record_access_event(
        actor=request.user,
        action="EXPORT_RECORD",
        resource_type="DiagnosisRecord",
        resource_id=str(record.id),
        record=record,
        details={"case_code": record.case_code, "format": "json"},
        request=request,
        anchor_on_chain=True,
        event_type=LedgerBlock.EventType.RECORD_ACCESSED,
    )

    blocks = [
        {
            "index": b.index,
            "timestamp_iso": b.timestamp_iso,
            "event_type": b.event_type,
            "actor": b.actor_username,
            "payload_sha256": b.payload_sha256,
            "previous_hash": b.previous_hash,
            "block_hash": b.block_hash,
        }
        for b in record.ledger_blocks.order_by("index")
    ]

    payload = {
        "record": record.to_canonical_payload(),
        "created_at": record.created_at.isoformat(),
        "reviewed_at": record.reviewed_at.isoformat() if record.reviewed_at else None,
        "blockchain_proof": blocks,
    }
    response = JsonResponse(payload, json_dumps_params={"indent": 2})
    response["Content-Disposition"] = f'attachment; filename="{record.case_code}.json"'
    return response


@login_required
def model_status_view(request):
    upload_form = CheckpointUploadForm()
    if request.method == "POST":
        if not request.user.can_manage_model:
            return HttpResponseForbidden(
                "Only AI researchers or administrators can upload model checkpoints."
            )
        upload_form = CheckpointUploadForm(request.POST, request.FILES)
        if upload_form.is_valid():
            try:
                status = save_uploaded_checkpoint(upload_form.cleaned_data["checkpoint_file"])
                block = append_block(
                    event_type=LedgerBlock.EventType.MODEL_CHECKPOINT_REGISTERED,
                    payload={
                        "checkpoint_path": status.get("checkpoint_path"),
                        "checkpoint_sha256": status.get("checkpoint_sha256"),
                        "architecture": status.get("architecture"),
                        "class_names": status.get("target_classes"),
                        "best_val_metrics": status.get("best_val_metrics"),
                    },
                    actor=request.user,
                )
                record_access_event(
                    actor=request.user,
                    action="UPLOAD_CHECKPOINT",
                    resource_type="ModelCheckpoint",
                    resource_id=status.get("checkpoint_sha256", "")[:16],
                    details={"block_index": block.index},
                    request=request,
                    anchor_on_chain=False,
                )
                messages.success(
                    request,
                    f"Trained checkpoint validated, loaded, and anchored on Block #{block.index}.",
                )
                return redirect("diagnosis:model_status")
            except Exception as exc:
                messages.error(request, f"Checkpoint upload failed: {exc}")

    model_status = get_model_status()
    return render(
        request,
        "diagnosis/model_status.html",
        {
            "model_status": model_status,
            "upload_form": upload_form,
            "history_json": json.dumps(model_status.get("history", {})),
            "val_metrics": model_status.get("best_val_metrics", {}),
        },
    )
