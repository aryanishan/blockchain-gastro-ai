from django.urls import path

from .views import api_chain_list, api_verify_chain, ledger_view

app_name = "blockchain"

urlpatterns = [
    path("", ledger_view, name="ledger"),
    path("api/chain/", api_chain_list, name="api_chain"),
    path("api/verify/", api_verify_chain, name="api_verify"),
]
