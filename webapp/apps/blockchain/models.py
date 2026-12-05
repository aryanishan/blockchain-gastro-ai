from __future__ import annotations

from django.conf import settings
from django.db import models


class LedgerBlock(models.Model):
    """Immutable cryptographic block anchoring clinical events and image hashes."""

    class EventType(models.TextChoices):
        GENESIS = "GENESIS", "Genesis Block"
        DIAGNOSIS_CREATED = "DIAGNOSIS_CREATED", "Diagnosis Record Created"
        CLINICAL_REVIEW = "CLINICAL_REVIEW", "Clinician Review Updated"
        RECORD_ACCESSED = "RECORD_ACCESSED", "Clinical Record Accessed"
        MODEL_CHECKPOINT_REGISTERED = (
            "MODEL_CHECKPOINT_REGISTERED",
            "Model Checkpoint Registered",
        )
        USER_REGISTERED = "USER_REGISTERED", "Clinician Account Registered"

    index = models.PositiveIntegerField(unique=True, db_index=True)
    timestamp_iso = models.CharField(max_length=40)
    event_type = models.CharField(
        max_length=40,
        choices=EventType.choices,
        db_index=True,
    )
    actor = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="ledger_blocks",
    )
    actor_username = models.CharField(max_length=150, default="system")
    record = models.ForeignKey(
        "diagnosis.DiagnosisRecord",
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="ledger_blocks",
    )
    image_sha256 = models.CharField(max_length=64, blank=True, default="")
    payload_json = models.TextField()
    payload_sha256 = models.CharField(max_length=64)
    previous_hash = models.CharField(max_length=64)
    block_hash = models.CharField(max_length=64, unique=True, db_index=True)
    hmac_signature = models.CharField(max_length=64)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["index"]

    def __str__(self) -> str:
        return f"Block #{self.index} [{self.event_type}] {self.block_hash[:12]}..."


class AccessLog(models.Model):
    """Traceable access management log for clinical data governance."""

    actor = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="access_logs",
    )
    actor_username = models.CharField(max_length=150, default="anonymous")
    action = models.CharField(max_length=48, db_index=True)
    resource_type = models.CharField(max_length=48)
    resource_id = models.CharField(max_length=64, blank=True, default="")
    record = models.ForeignKey(
        "diagnosis.DiagnosisRecord",
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="access_logs",
    )
    ledger_block = models.ForeignKey(
        LedgerBlock,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="access_logs",
    )
    ip_address = models.GenericIPAddressField(null=True, blank=True)
    user_agent = models.CharField(max_length=255, blank=True, default="")
    details = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["action", "created_at"]),
            models.Index(fields=["resource_type", "resource_id"]),
        ]

    def __str__(self) -> str:
        return f"{self.actor_username} -> {self.action} ({self.resource_type}:{self.resource_id})"
