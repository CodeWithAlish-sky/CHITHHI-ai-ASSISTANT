"""Voice: speech to text, natural text to speech and the "Hey Chitthi" greeting.

Online:  Gemini TTS -> Edge voice -> Google voice. Groq Whisper for listening.
Offline: the computer's own voice (pyttsx3). Vosk for listening.
"""
import base64
import io
import json
import os
import re
import tempfile
import unicodedata
import wave
from functools import lru_cache
from urllib.request import Request, urlopen

from openai import OpenAI, OpenAIError

from .config import env
from .llm import SPECS
from .net import offline

NAME = "Chitthi"
GREETING = "Namaste! Main Chitthi hoon 😊 Boliye, main aapki kya madad karun?"
WAKE = re.compile(
    r"^\s*(?:(?:hey|hi|hello|ok|okay|namaste|हे|हेलो|नमस्ते)[\s,!.]+)?"
    r"(?:ch?it+h?i|चिट्ठी|चिठ्ठी|चिट्टी|चिठी)(?=$|[\s,!.?:।-])[\s,!.?:।-]*",
    re.IGNORECASE)
CHILD_STYLE = ("A sweet, adorable little Indian girl talking to someone she loves: soft, "
               "smiling, warm and natural, with a gentle Indian accent and lively, unhurried pacing.")
NORMAL_STYLE = "A warm, friendly, natural Indian voice with a gentle smile."


def strip_wake_word(text: str) -> tuple[bool, str]:
    """Return (was Chitthi called?, the rest of the message)."""
    match = WAKE.match(text)
    return (True, text[match.end():].strip()) if match else (False, text.strip())


def clean_for_speech(text: str) -> str:
    """Keep only what a person would say: no emoji names, symbols, code or links."""
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+|[*_#`|>~^]", " ", text)
    text = re.sub(r"\([^()]*(?:smil|laugh|wink|giggle)[^()]*\)", " ", text, flags=re.IGNORECASE)
    text = re.sub(r":[a-z_]+:|[:;]-?[)(DP]|<3|[0-9#*]\ufe0f?\u20e3", " ", text)
    # emoji, pictures, skin tones and invisible joiners
    text = "".join(c for c in text
                   if unicodedata.category(c) not in ("So", "Cs", "Co")
                   and not ("\U0001F3FB" <= c <= "\U0001F3FF")
                   and c not in "\ufe0f\u200d\u20e3")
    text = re.sub(r"\s+([,.!?।])", r"\1", re.sub(r"\s+", " ", text))
    return text.strip()[:600]


# ---------- listening ----------

@lru_cache(maxsize=2)
def vosk_model(name: str):
    from vosk import Model, SetLogLevel

    SetLogLevel(-1)
    return Model(model_name=name)  # downloaded once, then works without internet


def transcribe_offline(audio: bytes) -> str:
    try:
        from vosk import KaldiRecognizer

        model = vosk_model(env("VOSK_MODEL", "vosk-model-small-en-in-0.4"))
        with wave.open(io.BytesIO(audio)) as sound:
            if sound.getnchannels() != 1 or sound.getsampwidth() != 2:
                raise ValueError("the recording must be mono 16-bit")
            recognizer = KaldiRecognizer(model, sound.getframerate())
            parts = []
            while data := sound.readframes(4000):
                if recognizer.AcceptWaveform(data):
                    parts.append(json.loads(recognizer.Result())["text"])
        parts.append(json.loads(recognizer.FinalResult())["text"])
        return " ".join(p for p in parts if p)
    except Exception as error:
        raise RuntimeError("Offline listening is not ready. Run 'python setup_offline.py' "
                           f"once with internet. ({error})") from error


def transcribe(audio: bytes) -> str:
    key = env("GROQ_API_KEY")
    if offline() or not key:
        return transcribe_offline(audio)
    client = OpenAI(api_key=key, base_url=SPECS["groq"][1], timeout=30)
    try:
        result = client.audio.transcriptions.create(
            model=env("GROQ_STT_MODEL", "whisper-large-v3-turbo"),
            file=("voice.wav", audio),
            prompt="Hey Chitthi. The speaker uses English, Hindi or Hinglish.")
    except OpenAIError:
        return transcribe_offline(audio)
    return result.text.strip()


# ---------- speaking ----------

def as_wav(data: bytes) -> bytes:
    """Gemini may send raw 24 kHz sound; browsers need a WAV header."""
    if data[:4] == b"RIFF":
        return data
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(24000)
        out.writeframes(data)
    return buffer.getvalue()


def gemini_voice(text: str, style: str) -> tuple[bytes, str]:
    key = env("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("no Gemini key")
    model = env("GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts")
    body = {
        "contents": [{"role": "user", "parts": [{"text": text, "speech_metadata": {
            "style": CHILD_STYLE if style == "Cute child" else NORMAL_STYLE}}]}],
        "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {
            "voiceConfig": {"voice": env("GEMINI_VOICE", "Leda")}}}}
    request = Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urlopen(request, timeout=30) as response:
        reply = json.load(response)
    data = reply["candidates"][0]["content"]["parts"][0]["inlineData"]["data"]
    return as_wav(base64.b64decode(data)), "audio/wav"


def edge_voice(text: str, style: str) -> tuple[bytes, str]:
    """Microsoft Edge voices through edge-tts (free and unofficial)."""
    import edge_tts

    child = style == "Cute child"
    if re.search(r"[\u0900-\u097F]", text):
        voice = "hi-IN-SwaraNeural"
    else:
        voice = "en-IN-NeerjaExpressiveNeural"
    # a small pitch change sounds far more natural than a big one
    talk = edge_tts.Communicate(text, voice, pitch="+22Hz" if child else "+0Hz",
                                connect_timeout=8, receive_timeout=20)
    return b"".join(c["data"] for c in talk.stream_sync() if c["type"] == "audio"), "audio/mpeg"


def google_voice(text: str, style: str) -> tuple[bytes, str]:
    from gtts import gTTS

    hindi = re.search(r"[\u0900-\u097F]", text)
    buffer = io.BytesIO()
    gTTS(text, lang="hi" if hindi else "en", tld="co.in").write_to_fp(buffer)
    return buffer.getvalue(), "audio/mpeg"


def computer_voice(text: str, style: str) -> tuple[bytes, str]:
    """The voice built into the computer. Works without internet."""
    import pyttsx3

    handle, path = tempfile.mkstemp(suffix=".wav")
    os.close(handle)
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 165)
        engine.save_to_file(text, path)
        engine.runAndWait()
        with open(path, "rb") as file:
            return file.read(), "audio/wav"
    finally:
        os.remove(path)


def speak(text: str, style: str = "Cute child") -> tuple[bytes, str, str] | None:
    """Return (audio, type, engine name), or None when speech is not possible."""
    text = clean_for_speech(text)
    if not text:
        return None
    engines = [("Computer voice", computer_voice)]
    if not offline():
        engines = [("Gemini voice", gemini_voice), ("Edge voice", edge_voice),
                   ("Google voice", google_voice), *engines]
    for name, make in engines:
        try:
            audio, kind = make(text, style)
            if audio:
                return audio, kind, name
        except Exception:  # a voice problem must never break the chat
            pass
    return None
