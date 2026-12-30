"""Run once WITH internet so that listening also works without it:  python setup_offline.py"""
from assistant.config import env
from assistant.voice import vosk_model

for name in (env("VOSK_MODEL", "vosk-model-small-en-in-0.4"), "vosk-model-small-hi-0.22"):
    print("Downloading", name, "...")
    vosk_model(name)
print("Done. For offline Hindi, set VOSK_MODEL=vosk-model-small-hi-0.22 in .env")
