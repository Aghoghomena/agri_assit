import os
import uuid
from dotenv import load_dotenv

load_dotenv()

AUDIO_OUTPUT_DIR = "audio_outputs"
os.makedirs(AUDIO_OUTPUT_DIR, exist_ok=True)

# Check which TTS is available
ELEVENLABS_KEY = os.getenv("ELEVENLABS_API_KEY")
USE_ELEVENLABS = bool(ELEVENLABS_KEY)

if USE_ELEVENLABS:
    from elevenlabs import ElevenLabs, VoiceSettings
    client = ElevenLabs(api_key=ELEVENLABS_KEY)
    print("✅ TTS: ElevenLabs ready")
else:
    print("✅ TTS: gTTS ready (free fallback)")


VOICES = {
    "pidgin": "pNInz6obpgDQGcFmaJgB",
    "en":     "pNInz6obpgDQGcFmaJgB",
    "yo":     "pNInz6obpgDQGcFmaJgB",
    "ha":     "pNInz6obpgDQGcFmaJgB",
}


def speak_gtts(text: str, language_code: str = "en",
               output_path: str = None) -> dict:
    """
    Free TTS using Google Text-to-Speech.
    No API key needed. No credit limits.
    Lower quality than ElevenLabs but works for demo.
    """
    from gtts import gTTS

    if not output_path:
        filename = f"response_{uuid.uuid4().hex[:8]}.mp3"
        output_path = os.path.join(AUDIO_OUTPUT_DIR, filename)

    # gTTS language mapping
    lang_map = {
        "pidgin": "en",   # Pidgin → English TTS
        "en":     "en",
        "yo":     "yo",   # Yoruba supported by gTTS
        "ha":     "ha",   # Hausa supported by gTTS
    }

    lang = lang_map.get(language_code, "en")

    try:
        tts = gTTS(text=text, lang=lang, slow=False)
        tts.save(output_path)
        return {
            "audio_path": output_path,
            "engine": "gtts",
            "success": True,
            "error": None
        }
    except Exception as e:
        return {
            "audio_path": None,
            "engine": "gtts",
            "success": False,
            "error": str(e)
        }


def speak_elevenlabs(text: str, language_code: str = "en",
                     output_path: str = None) -> dict:
    """ElevenLabs TTS — higher quality, uses credits."""
    if not output_path:
        filename = f"response_{uuid.uuid4().hex[:8]}.mp3"
        output_path = os.path.join(AUDIO_OUTPUT_DIR, filename)

    voice_id = VOICES.get(language_code, VOICES["en"])

    try:
        audio = client.text_to_speech.convert(
            voice_id=voice_id,
            text=text,
            model_id="eleven_multilingual_v2",
            voice_settings=VoiceSettings(
                stability=0.5,
                similarity_boost=0.75,
                style=0.3,
                use_speaker_boost=True
            )
        )

        with open(output_path, "wb") as f:
            for chunk in audio:
                f.write(chunk)

        return {
            "audio_path": output_path,
            "engine": "elevenlabs",
            "success": True,
            "error": None
        }
    except Exception as e:
        return {
            "audio_path": None,
            "engine": "elevenlabs",
            "success": False,
            "error": str(e)
        }


def speak(text: str, language_code: str = "en",
          output_path: str = None) -> dict:
    """
    Main TTS function.
    Uses ElevenLabs if available and has credits.
    Falls back to gTTS automatically.
    """
    if not text or not text.strip():
        return {
            "audio_path": None,
            "success": False,
            "error": "No text provided"
        }

    # Try ElevenLabs first
    if USE_ELEVENLABS:
        result = speak_elevenlabs(text, language_code, output_path)
        if result["success"]:
            return result
        # If ElevenLabs fails fall back to gTTS
        print("      ⚠️  ElevenLabs failed — using gTTS")

    # Use gTTS
    return speak_gtts(text, language_code, output_path)


def speak_text(text: str, language_code: str = "en") -> str:
    """Simplified — returns audio path only."""
    result = speak(text, language_code)
    return result["audio_path"] if result["success"] else None


if __name__ == "__main__":
    print("🌱 Testing TTS")
    print(f"Primary: {'ElevenLabs' if USE_ELEVENLABS else 'gTTS'}")

    result = speak(
        "Oga farmer, your cassava get Mosaic Disease. "
        "Remove the sick leaf quick quick.",
        language_code="pidgin"
    )

    if result["success"]:
        print(f"✅ Audio saved: {result['audio_path']}")
        print(f"   Engine: {result['engine']}")
    else:
        print(f"❌ Error: {result['error']}")