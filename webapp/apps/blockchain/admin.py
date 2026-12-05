from django.contrib import admin

from .models import AccessLog, LedgerBlock


@admin.register(LedgerBlock)
class LedgerBlockAdmin(admin.ModelAdmin):
    list_display = ("index", "event_type", "actor_username", "block_hash", "timestamp_iso")
    list_filter = ("event_type",)
    search_fields = ("block_hash", "previous_hash", "image_sha256", "actor_username")
    readonly_fields = [f.name for f in LedgerBlock._meta.fields]


@admin.register(AccessLog)
class AccessLogAdmin(admin.ModelAdmin):
    list_display = ("created_at", "actor_username", "action", "resource_type", "resource_id", "ip_address")
    list_filter = ("action", "resource_type")
    search_fields = ("actor_username", "resource_id", "ip_address")
