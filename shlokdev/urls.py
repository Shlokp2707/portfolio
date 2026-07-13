from django.urls import path
from .views import Port, contact_submit, chatbot_query, chatbot_transcribe
urlpatterns = [
    path('',Port,name ='port'),
    path('contact/', contact_submit, name='contact_submit'),
    path('chatbot/', chatbot_query, name='chatbot_query'),
    path('chatbot/transcribe/', chatbot_transcribe, name='chatbot_transcribe'),
]

