"""
Django web server for chatting with Ismo.
Run with: python ismoWebServer.py runserver
"""
import os
import sys
import re
import json
from pathlib import Path

# Django setup
os.environ.setdefault('DJANGO_SETTINGS_MODULE', '__main__')

import django
from django.conf import settings
from django.urls import path
from django.http import JsonResponse, FileResponse, Http404
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.core.wsgi import get_wsgi_application

from dotenv import load_dotenv
from cerebras.cloud.sdk import Cerebras

load_dotenv()

# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent
VOICE_LINES_DIR = BASE_DIR / "voice_lines"

# Django Settings
if not settings.configured:
    settings.configure(
        DEBUG=True,
        SECRET_KEY=os.environ.get("DJANGO_SECRET_KEY", "dev-secret-key-change-in-production"),
        ROOT_URLCONF=__name__,
        ALLOWED_HOSTS=["*"],
        INSTALLED_APPS=[
            'django.contrib.contenttypes',
            'django.contrib.staticfiles',
        ],
        MIDDLEWARE=[
            'django.middleware.common.CommonMiddleware',
        ],
        TEMPLATES=[{
            'BACKEND': 'django.template.backends.django.DjangoTemplates',
            'DIRS': [BASE_DIR / 'templates'],
            'APP_DIRS': False,
            'OPTIONS': {
                'context_processors': [],
            },
        }],
        STATIC_URL='/static/',
        STATICFILES_DIRS=[BASE_DIR / 'static'],
    )
    django.setup()

# --- Load Ismo's brain ---
# Load prompt and voice lines
with open(BASE_DIR / "prompt.txt", "r", encoding="utf-8") as f:
    system_prompt = f.read()

voice_lines = [f[:-4] for f in os.listdir(VOICE_LINES_DIR) if f.endswith(".wav")]
system_prompt += "\n" + ", ".join([f"{i+1}. {line}" for i, line in enumerate(voice_lines)])

# Initialize Cerebras client
client = Cerebras(api_key=os.environ.get("API_KEY"))

# Conversation context per session (simple in-memory storage)
conversations = {}

def get_conversation(session_id):
    if session_id not in conversations:
        conversations[session_id] = [{"role": "system", "content": system_prompt}]
    return conversations[session_id]

# --- Views ---
def index(request):
    """Serve the main chat page."""
    return render(request, 'chat.html')

@csrf_exempt
def chat_api(request):
    """Handle chat messages."""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)
    
    try:
        data = json.loads(request.body)
        user_message = data.get('message', '').strip()
        session_id = data.get('session_id', 'default')
        
        if not user_message:
            return JsonResponse({'error': 'Empty message'}, status=400)
        
        # Get or create conversation context
        convo = get_conversation(session_id)
        convo.append({"role": "user", "content": user_message})
        
        # Maintain context window
        if len(convo) > 5:
            convo.pop(1)
            convo.pop(1)
        
        # Call Cerebras API
        completion = client.chat.completions.create(
            model="zai-glm-4.7",
            messages=convo,
            temperature=1.2,
            top_p=1,
            disable_reasoning=True,
        )
        
        response_text = completion.choices[0].message.content
        if not response_text:
            return JsonResponse({'error': 'Empty response from AI'}, status=500)
        
        response_text = response_text.strip()
        numbers = re.findall(r'\d+', response_text)
        
        # Discard responses with more than 5 numbers
        if len(numbers) > 5:
            return JsonResponse({'error': 'Response too long'}, status=500)
        
        convo.append({"role": "assistant", "content": str(numbers)})
        
        # Build response with voice line info
        response_lines = []
        audio_files = []
        
        for num in numbers:
            index = int(num) - 1
            if 0 <= index < len(voice_lines):
                line_name = voice_lines[index]
                response_lines.append(line_name.replace('_', ' '))
                audio_files.append(f"/audio/{line_name}.wav")
        
        return JsonResponse({
            'response': response_lines,
            'audio_files': audio_files,
            'raw_numbers': numbers
        })
        
    except json.JSONDecodeError:
        return JsonResponse({'error': 'Invalid JSON'}, status=400)
    except Exception as e:
        print(f"Error: {e}")
        return JsonResponse({'error': str(e)}, status=500)

def serve_audio(request, filename):
    """Serve voice line audio files."""
    file_path = VOICE_LINES_DIR / filename
    if not file_path.exists():
        raise Http404("Audio file not found")
    return FileResponse(open(file_path, 'rb'), content_type='audio/wav')

def get_voice_lines(request):
    """Return list of available voice lines."""
    return JsonResponse({'voice_lines': voice_lines})

# --- URL Configuration ---
urlpatterns = [
    path('', index, name='index'),
    path('api/chat', chat_api, name='chat_api'),
    path('api/voice-lines', get_voice_lines, name='voice_lines'),
    path('audio/<str:filename>', serve_audio, name='serve_audio'),
]

# --- Main ---
if __name__ == '__main__':
    from django.core.management import execute_from_command_line
    
    # Create templates directory if it doesn't exist
    templates_dir = BASE_DIR / 'templates'
    templates_dir.mkdir(exist_ok=True)
    
    # Create static directory if it doesn't exist
    static_dir = BASE_DIR / 'static'
    static_dir.mkdir(exist_ok=True)
    
    execute_from_command_line(sys.argv)
