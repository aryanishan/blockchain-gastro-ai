from django.urls import path

from . import api_views, views

app_name = "diagnosis"

urlpatterns = [
    path("", views.dashboard_view, name="dashboard"),
    path("analyze/", views.analyze_view, name="analyze"),
    path("records/", views.records_list_view, name="records_list"),
    path("records/<uuid:pk>/", views.record_detail_view, name="record_detail"),
    path("records/<uuid:pk>/export/", views.record_export_json_view, name="record_export"),
    path("model-status/", views.model_status_view, name="model_status"),
    # REST API endpoints
    path("api/health/", api_views.api_health, name="api_health"),
    path("api/model/status/", api_views.api_model_status, name="api_model_status"),
    path("api/predict/", api_views.api_predict, name="api_predict"),
    path("api/records/", api_views.api_records_list, name="api_records_list"),
    path("api/records/<uuid:pk>/", api_views.api_record_detail, name="api_record_detail"),
]
