from django.urls import path
from .views import Port
urlpatterns = [
    path('',Port,name ='port'),
]
