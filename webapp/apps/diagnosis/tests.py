from __future__ import annotations

import io
import tempfile
from pathlib import Path
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse
from PIL import Image

from src.config import CLASS_TO_IDX, IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE, MODEL_ARCHITECTURE, TARGET_CLASSES
from src.model import build_efficientnet_b0, save_checkpoint

from apps.accounts.models import ClinicianUser
from apps.blockchain.models import AccessLog, LedgerBlock
from apps.blockchain.services import verify_ledger_integrity

from .models import DiagnosisRecord
from .services import clear_model_cache


def _make_test_image_bytes() -> bytes:
    img = Image.new("RGB", (64, 64), color=(180, 75, 90))
    # Vary pixels so min_pixel_std >= 1.0 passes validate_and_convert_rgb
    for x in range(32):
        for y in range(64):
            img.putpixel((x, y), (90, 120, 150))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class DiagnosisWorkflowTests(TestCase):
    def setUp(self):
        self.clinician = ClinicianUser.objects.create_user(
            username="clinician1",
            password="StrongPassword123!",
            role=ClinicianUser.Role.CLINICIAN,
        )
        self.auditor = ClinicianUser.objects.create_user(
            username="auditor1",
            password="StrongPassword123!",
            role=ClinicianUser.Role.AUDITOR,
        )

    def test_auth_required_on_dashboard(self):
        resp = self.client.get(reverse("diagnosis:dashboard"))
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/accounts/login/", resp.url)

    def test_public_health_endpoint(self):
        resp = self.client.get(reverse("diagnosis:api_health"))
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["architecture"], "efficientnet_b0")

    @patch("apps.diagnosis.views.run_endoscopy_inference")
    def test_endoscopy_upload_review_and_blockchain_anchoring(self, mock_infer):
        mock_infer.return_value = {
            "predicted_class": "Polyps",
            "predicted_index": 1,
            "confidence": 0.915,
            "probabilities": {
                "Normal": 0.04,
                "Polyps": 0.915,
                "Esophagitis": 0.025,
                "Ulcerative Colitis": 0.02,
            },
            "image_metadata": {
                "original_width": 64,
                "original_height": 64,
                "original_mode": "RGB",
                "original_format": "PNG",
                "min_pixel_std": 0.0,
                "preprocessed_size": [224, 224],
            },
            "architecture": "efficientnet_b0",
            "checkpoint_name": "best_efficientnet_b0.pt",
            "checkpoint_sha256": "a" * 64,
            "gradcam_png": None,
            "clinical_disclaimer": "Research prototype.",
        }

        self.client.force_login(self.clinician)
        img_file = SimpleUploadedFile(
            "endoscopy_sample.png",
            _make_test_image_bytes(),
            content_type="image/png",
        )
        resp = self.client.post(
            reverse("diagnosis:analyze"),
            {
                "patient_ref": "PT-2026-099",
                "image": img_file,
                "clinical_notes": "Suspected sigmoid polyp",
                "generate_gradcam": "on",
            },
            HTTP_X_REQUESTED_WITH="XMLHttpRequest",
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        self.assertEqual(payload["predicted_class"], "Polyps")
        self.assertEqual(payload["blockchain_block_index"], 1)

        record = DiagnosisRecord.objects.get(case_code=payload["case_code"])
        try:
            # Clinician review appends Block #2
            review_resp = self.client.post(
                reverse("diagnosis:record_detail", args=[record.id]),
                {
                    "review_status": DiagnosisRecord.ReviewStatus.CONFIRMED,
                    "clinician_override_class": "",
                    "clinical_notes": "Confirmed polyp during colonoscopy.",
                },
            )
            self.assertEqual(review_resp.status_code, 302)
            record.refresh_from_db()
            self.assertEqual(record.review_status, DiagnosisRecord.ReviewStatus.CONFIRMED)
            self.assertEqual(record.blockchain_block_index, 2)

            # Export JSON appends Block #3
            export_resp = self.client.get(reverse("diagnosis:record_export", args=[record.id]))
            self.assertEqual(export_resp.status_code, 200)
            self.assertEqual(LedgerBlock.objects.count(), 4)  # Genesis + Create + Review + Export
            self.assertTrue(AccessLog.objects.filter(record=record, action="EXPORT_RECORD").exists())

            integrity = verify_ledger_integrity(verify_records_and_files=True)
            self.assertTrue(integrity["is_valid"])
        finally:
            if record.image:
                record.image.delete(save=False)

    def test_auditor_cannot_submit_diagnosis(self):
        self.client.force_login(self.auditor)
        img_file = SimpleUploadedFile(
            "sample.png",
            _make_test_image_bytes(),
            content_type="image/png",
        )
        resp = self.client.post(
            reverse("diagnosis:api_predict"),
            {"patient_ref": "PT-AUD", "image": img_file},
        )
        self.assertEqual(resp.status_code, 403)

    def test_real_pytorch_checkpoint_inference_gradcam_and_all_pages(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            ckpt_path = tmp_path / "best_efficientnet_b0.pt"
            model = build_efficientnet_b0(num_classes=len(TARGET_CLASSES), pretrained=False)
            save_checkpoint(
                checkpoint_path=ckpt_path,
                model=model,
                class_names=list(TARGET_CLASSES),
                class_to_idx=dict(CLASS_TO_IDX),
                image_size=IMAGE_SIZE,
                normalization_mean=IMAGENET_MEAN,
                normalization_std=IMAGENET_STD,
                architecture=MODEL_ARCHITECTURE,
                training_config={"dropout_rate": 0.2},
                best_val_metrics={"best_epoch": 5, "val_loss": 0.25, "val_accuracy": 0.91, "val_macro_f1": 0.90},
                history={
                    "train_loss": [0.9, 0.5],
                    "val_loss": [0.7, 0.25],
                    "train_accuracy": [0.6, 0.85],
                    "val_accuracy": [0.7, 0.91],
                },
            )
            clear_model_cache()

            with override_settings(
                CHECKPOINT_DIR=tmp_path,
                CHECKPOINT_SEARCH_PATHS=[ckpt_path],
            ):
                self.client.force_login(self.clinician)

                # Verify all main UI pages render cleanly with HTTP 200
                for url_name in (
                    "diagnosis:dashboard",
                    "diagnosis:analyze",
                    "diagnosis:records_list",
                    "diagnosis:model_status",
                    "blockchain:ledger",
                    "accounts:profile",
                ):
                    page_resp = self.client.get(reverse(url_name))
                    self.assertEqual(page_resp.status_code, 200, f"Failed rendering {url_name}")

                # Run real PyTorch EfficientNet-B0 inference + Grad-CAM + Blockchain anchoring
                img_file = SimpleUploadedFile(
                    "real_infer.png",
                    _make_test_image_bytes(),
                    content_type="image/png",
                )
                pred_resp = self.client.post(
                    reverse("diagnosis:api_predict"),
                    {"patient_ref": "PT-REAL-01", "image": img_file, "generate_gradcam": "true"},
                )
                self.assertEqual(pred_resp.status_code, 201)
                data = pred_resp.json()
                self.assertIn(data["predicted_class"], TARGET_CLASSES)
                self.assertAlmostEqual(sum(data["probabilities"].values()), 1.0, places=4)
                self.assertIsNotNone(data["gradcam_url"])

                record = DiagnosisRecord.objects.get(pk=data["id"])
                try:
                    detail_resp = self.client.get(reverse("diagnosis:record_detail", args=[record.id]))
                    self.assertEqual(detail_resp.status_code, 200)

                    verify_resp = self.client.post(reverse("blockchain:api_verify"))
                    self.assertEqual(verify_resp.status_code, 200)
                    self.assertTrue(verify_resp.json()["is_valid"])
                finally:
                    if record.image:
                        record.image.delete(save=False)
                    if record.gradcam_image:
                        record.gradcam_image.delete(save=False)
                    clear_model_cache()
