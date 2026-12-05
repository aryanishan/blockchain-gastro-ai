from __future__ import annotations

from django import forms

from src.config import TARGET_CLASSES

from .models import DiagnosisRecord


class EndoscopyUploadForm(forms.Form):
    """Form for submitting an endoscopic image for AI classification."""

    patient_ref = forms.CharField(
        max_length=64,
        label="Anonymized Patient / Procedure ID",
        widget=forms.TextInput(
            attrs={
                "class": "form-input",
                "placeholder": "e.g., PT-2026-0042 (Do not enter PII)",
            }
        ),
    )
    image = forms.ImageField(
        label="Endoscopic Image",
        widget=forms.ClearableFileInput(
            attrs={
                "class": "file-input-hidden",
                "accept": "image/jpeg,image/png,image/webp,image/bmp,image/tiff",
            }
        ),
    )
    clinical_notes = forms.CharField(
        required=False,
        label="Clinical Observation / Procedure Notes",
        widget=forms.Textarea(
            attrs={
                "class": "form-input",
                "rows": 3,
                "placeholder": "Optional endoscopic procedure context, lesion site, or clinician observations...",
            }
        ),
    )
    generate_gradcam = forms.BooleanField(
        required=False,
        initial=True,
        label="Generate Grad-CAM Attention Heatmap",
    )


class ClinicalReviewForm(forms.Form):
    """Form allowing clinicians to confirm, flag, or override an AI prediction."""

    review_status = forms.ChoiceField(
        choices=DiagnosisRecord.ReviewStatus.choices,
        widget=forms.Select(attrs={"class": "form-input"}),
    )
    clinician_override_class = forms.ChoiceField(
        required=False,
        choices=[("", "— Keep AI Prediction —")]
        + [(c, c) for c in TARGET_CLASSES],
        widget=forms.Select(attrs={"class": "form-input"}),
    )
    clinical_notes = forms.CharField(
        required=False,
        widget=forms.Textarea(attrs={"class": "form-input", "rows": 3}),
    )

    def clean(self):
        cleaned = super().clean()
        status = cleaned.get("review_status")
        override = cleaned.get("clinician_override_class")
        if status == DiagnosisRecord.ReviewStatus.OVERRIDDEN and not override:
            self.add_error(
                "clinician_override_class",
                "Please select the corrected class when overriding the AI prediction.",
            )
        return cleaned


class CheckpointUploadForm(forms.Form):
    """Form to upload a trained EfficientNet-B0 .pt checkpoint from Google Colab."""

    checkpoint_file = forms.FileField(
        label="Trained Checkpoint File (.pt)",
        widget=forms.ClearableFileInput(
            attrs={"class": "form-input", "accept": ".pt,.pth,.ckpt"}
        ),
    )
