from __future__ import annotations

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase

from apps.accounts.models import ClinicianUser
from apps.diagnosis.models import DiagnosisRecord
from apps.diagnosis.services import compute_sha256_bytes

from .models import LedgerBlock
from .services import append_block, ensure_genesis_block, verify_ledger_integrity


class BlockchainIntegrityTests(TestCase):
    def setUp(self):
        self.user = ClinicianUser.objects.create_user(
            username="dr_tester",
            password="StrongPassword123!",
            role=ClinicianUser.Role.CLINICIAN,
        )

    def test_genesis_and_chain_verification(self):
        b0 = ensure_genesis_block()
        b0_again = ensure_genesis_block()
        self.assertEqual(b0.id, b0_again.id)
        self.assertEqual(b0.index, 0)

        b1 = append_block(
            event_type=LedgerBlock.EventType.USER_REGISTERED,
            payload={"username": "dr_tester"},
            actor=self.user,
        )
        self.assertEqual(b1.index, 1)
        self.assertEqual(b1.previous_hash, b0.block_hash)

        report = verify_ledger_integrity(verify_records_and_files=True)
        self.assertTrue(report["is_valid"])
        self.assertEqual(report["total_blocks"], 2)

    def test_tamper_detection_on_block_payload(self):
        b1 = append_block(
            event_type=LedgerBlock.EventType.USER_REGISTERED,
            payload={"username": "dr_tester"},
            actor=self.user,
        )
        LedgerBlock.objects.filter(pk=b1.pk).update(payload_json='{"username":"attacker"}')

        report = verify_ledger_integrity(verify_records_and_files=False)
        self.assertFalse(report["is_valid"])
        self.assertTrue(len(report["issues"]) >= 1)

    def test_tamper_detection_on_diagnosis_record_and_image_file(self):
        img_bytes = b"\x89PNG\r\n\x1a\nfake-image-content-for-hash-check"
        img_sha = compute_sha256_bytes(img_bytes)
        record = DiagnosisRecord.objects.create(
            patient_ref="PT-TEST-001",
            created_by=self.user,
            image=SimpleUploadedFile("test.png", img_bytes, content_type="image/png"),
            image_sha256=img_sha,
            predicted_class="Polyps",
            predicted_index=1,
            confidence=0.92,
            probabilities={"Normal": 0.03, "Polyps": 0.92, "Esophagitis": 0.03, "Ulcerative Colitis": 0.02},
        )
        try:
            append_block(
                event_type=LedgerBlock.EventType.DIAGNOSIS_CREATED,
                payload=record.to_canonical_payload(),
                actor=self.user,
                record=record,
                image_sha256=img_sha,
            )

            clean_report = verify_ledger_integrity(verify_records_and_files=True)
            self.assertTrue(clean_report["is_valid"])

            # Tamper with DB classification silently
            DiagnosisRecord.objects.filter(pk=record.pk).update(predicted_class="Normal")
            tampered_report = verify_ledger_integrity(verify_records_and_files=True)
            self.assertFalse(tampered_report["is_valid"])
        finally:
            if record.image:
                record.image.delete(save=False)
