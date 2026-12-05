from django.urls import path

from .views import ClinicianLoginView, ClinicianLogoutView, profile_view, register_view

app_name = "accounts"

urlpatterns = [
    path("login/", ClinicianLoginView.as_view(), name="login"),
    path("logout/", ClinicianLogoutView.as_view(), name="logout"),
    path("register/", register_view, name="register"),
    path("profile/", profile_view, name="profile"),
]
