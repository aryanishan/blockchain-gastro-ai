from django.contrib import admin

from .models import DiagnosisRecord


@admin.register(DiagnosisRecord)
class DiagnosisRecordAdmin(admin.ModelAdmin):
    list_display = (
        "case_code",
        "patient_ref",
        "predicted_class",
        "confidence",
        "review_status",
        "blockchain_block_index",
        "created_at",
    )
    list_filter = ("predicted_class", "review_status")
    search_fields = ("case_code", "patient_ref", "image_sha256", "blockchain_tx_hash")
    readonly_fields = ("id", "case_code", "image_sha256", "blockchain_block_index", "blockchain_tx_hash")
