from django.contrib import admin
from django.contrib.auth.admin import UserAdmin

from .models import ClinicianUser


@admin.register(ClinicianUser)
class ClinicianUserAdmin(UserAdmin):
    list_display = ("username", "email", "role", "institution", "is_staff")
    list_filter = ("role", "is_staff", "is_active")
    fieldsets = UserAdmin.fieldsets + (
        ("Clinical Profile", {"fields": ("role", "institution", "department", "license_id")}),
    )
