from __future__ import annotations

import uuid
from django.conf import settings
from django.db import models


class DiagnosisRecord(models.Model):
    """Clinical endoscopic AI classification record anchored to the blockchain."""

    class ReviewStatus(models.TextChoices):
        PENDING = "pending", "Pending Clinician Review"
        CONFIRMED = "confirmed", "Clinician Confirmed"
        OVERRIDDEN = "overridden", "Clinician Overridden"
        FLAGGED = "flagged", "Flagged for Secondary Review"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    case_code = models.CharField(max_length=32, unique=True, editable=False)
    patient_ref = models.CharField(
        max_length=64,
        help_text="Anonymized patient or procedure reference ID (no PII).",
    )
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        related_name="created_diagnoses",
    )
    image = models.ImageField(upload_to="endoscopy/%Y/%m/%d/")
    gradcam_image = models.ImageField(
        upload_to="gradcam/%Y/%m/%d/",
        null=True,
        blank=True,
    )
    original_filename = models.CharField(max_length=255, blank=True, default="")
    image_sha256 = models.CharField(max_length=64, db_index=True)
    image_metadata = models.JSONField(default=dict, blank=True)

    predicted_class = models.CharField(max_length=64, db_index=True)
    predicted_index = models.IntegerField(default=0)
    confidence = models.FloatField(default=0.0)
    probabilities = models.JSONField(default=dict)

    architecture = models.CharField(max_length=64, default="efficientnet_b0")
    checkpoint_name = models.CharField(max_length=128, blank=True, default="")
    checkpoint_sha256 = models.CharField(max_length=64, blank=True, default="")

    clinical_notes = models.TextField(blank=True, default="")
    review_status = models.CharField(
        max_length=24,
        choices=ReviewStatus.choices,
        default=ReviewStatus.PENDING,
    )
    clinician_override_class = models.CharField(max_length=64, blank=True, default="")
    reviewed_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="reviewed_diagnoses",
    )
    reviewed_at = models.DateTimeField(null=True, blank=True)

    blockchain_block_index = models.PositiveIntegerField(null=True, blank=True)
    blockchain_tx_hash = models.CharField(max_length=64, blank=True, default="", db_index=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["predicted_class", "created_at"]),
            models.Index(fields=["patient_ref"]),
        ]

    def save(self, *args, **kwargs):
        if not self.case_code:
            self.case_code = f"GI-{uuid.uuid4().hex[:8].upper()}"
        super().save(*args, **kwargs)

    def __str__(self) -> str:
        return f"{self.case_code} — {self.predicted_class} ({self.confidence:.1%})"

    @property
    def effective_class(self) -> str:
        if (
            self.review_status == self.ReviewStatus.OVERRIDDEN
            and self.clinician_override_class
        ):
            return self.clinician_override_class
        return self.predicted_class

    def to_canonical_payload(self) -> dict:
        """Return deterministic record payload used for blockchain hashing & verification."""
        return {
            "record_id": str(self.id),
            "case_code": self.case_code,
            "patient_ref": self.patient_ref,
            "image_sha256": self.image_sha256,
            "predicted_class": self.predicted_class,
            "predicted_index": self.predicted_index,
            "confidence": round(float(self.confidence), 6),
            "probabilities": {
                str(k): round(float(v), 6)
                for k, v in sorted(self.probabilities.items())
            },
            "architecture": self.architecture,
            "checkpoint_sha256": self.checkpoint_sha256,
            "clinical_notes": self.clinical_notes,
            "review_status": self.review_status,
            "clinician_override_class": self.clinician_override_class,
        }
