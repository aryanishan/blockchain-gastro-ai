from __future__ import annotations

from django.contrib.auth.models import AbstractUser
from django.db import models


class ClinicianUser(AbstractUser):
    """Custom user model supporting role-based clinical & audit access."""

    class Role(models.TextChoices):
        CLINICIAN = "clinician", "Clinician / Gastroenterologist"
        RESEARCHER = "researcher", "AI Researcher"
        AUDITOR = "auditor", "Blockchain Auditor"
        ADMIN = "admin", "System Administrator"

    role = models.CharField(
        max_length=24,
        choices=Role.choices,
        default=Role.CLINICIAN,
    )
    institution = models.CharField(max_length=120, blank=True, default="")
    department = models.CharField(max_length=120, blank=True, default="")
    license_id = models.CharField(max_length=64, blank=True, default="")

    def __str__(self) -> str:
        display_name = self.get_full_name() or self.username
        return f"{display_name} ({self.get_role_display()})"

    @property
    def can_create_diagnosis(self) -> bool:
        return self.role in {
            self.Role.CLINICIAN,
            self.Role.RESEARCHER,
            self.Role.ADMIN,
        }

    @property
    def can_review_clinical(self) -> bool:
        return self.role in {self.Role.CLINICIAN, self.Role.ADMIN}

    @property
    def can_manage_model(self) -> bool:
        return self.role in {
            self.Role.CLINICIAN,
            self.Role.RESEARCHER,
            self.Role.ADMIN,
        }
