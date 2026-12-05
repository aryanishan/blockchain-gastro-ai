from __future__ import annotations

from django import forms
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm

from .models import ClinicianUser


class ClinicianLoginForm(AuthenticationForm):
    """Styled login form."""

    username = forms.CharField(
        widget=forms.TextInput(
            attrs={
                "class": "form-input",
                "placeholder": "Username",
                "autocomplete": "username",
            }
        )
    )
    password = forms.CharField(
        widget=forms.PasswordInput(
            attrs={
                "class": "form-input",
                "placeholder": "Password",
                "autocomplete": "current-password",
            }
        )
    )


class ClinicianRegistrationForm(UserCreationForm):
    """Registration form for clinicians, researchers, and auditors."""

    role = forms.ChoiceField(
        choices=[
            (ClinicianUser.Role.CLINICIAN, "Clinician / Gastroenterologist"),
            (ClinicianUser.Role.RESEARCHER, "AI Researcher"),
            (ClinicianUser.Role.AUDITOR, "Blockchain Auditor"),
        ],
        widget=forms.Select(attrs={"class": "form-input"}),
    )

    class Meta:
        model = ClinicianUser
        fields = (
            "username",
            "first_name",
            "last_name",
            "email",
            "role",
            "institution",
            "department",
            "license_id",
            "password1",
            "password2",
        )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for field_name, field in self.fields.items():
            existing = field.widget.attrs.get("class", "")
            field.widget.attrs["class"] = f"{existing} form-input".strip()
            if field_name == "institution":
                field.widget.attrs["placeholder"] = "e.g., University GI Center"
            elif field_name == "department":
                field.widget.attrs["placeholder"] = "e.g., Gastroenterology"
            elif field_name == "license_id":
                field.widget.attrs["placeholder"] = "Optional institutional ID"
