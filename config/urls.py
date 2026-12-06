from django.urls import path

from classifier import views

urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("api/classify", views.classify, name="classify"),
    path("api/predictions", views.predictions, name="predictions"),
    path("api/model", views.model_info, name="model_info"),
    path("api/health", views.health, name="health"),
]
