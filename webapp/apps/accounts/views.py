from __future__ import annotations

from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.views import LoginView, LogoutView
from django.shortcuts import redirect, render
from django.urls import reverse_lazy

from apps.blockchain.services import record_access_event

from .forms import ClinicianLoginForm, ClinicianRegistrationForm


class ClinicianLoginView(LoginView):
    template_name = "accounts/login.html"
    authentication_form = ClinicianLoginForm
    redirect_authenticated_user = True

    def form_valid(self, form):
        response = super().form_valid(form)
        record_access_event(
            actor=self.request.user,
            action="LOGIN",
            resource_type="Session",
            resource_id=str(self.request.user.pk),
            details={"username": self.request.user.username, "role": self.request.user.role},
            request=self.request,
            anchor_on_chain=False,
        )
        return response


class ClinicianLogoutView(LogoutView):
    next_page = reverse_lazy("accounts:login")


def register_view(request):
    if request.user.is_authenticated:
        return redirect("diagnosis:dashboard")

    if request.method == "POST":
        form = ClinicianRegistrationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            record_access_event(
                actor=user,
                action="REGISTER",
                resource_type="ClinicianUser",
                resource_id=str(user.pk),
                details={"username": user.username, "role": user.role},
                request=request,
                anchor_on_chain=True,
                event_type="USER_REGISTERED",
            )
            messages.success(request, "Account created and signed in.")
            return redirect("diagnosis:dashboard")
    else:
        form = ClinicianRegistrationForm()

    return render(request, "accounts/register.html", {"form": form})


@login_required
def profile_view(request):
    recent_logs = request.user.access_logs.select_related("record")[:20]
    return render(
        request,
        "accounts/profile.html",
        {"recent_logs": recent_logs},
    )
