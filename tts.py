import os
import uuid

from config import llm, voice_client
from elevenlabs import VoiceSettings


VOICES = {
    "pidgin": "pNInz6obpgDQGcFmaJgB",  # Adam — warm male voice
    "en":     "pNInz6obpgDQGcFmaJgB",  # Adam — same for English
    "yo":     "pNInz6obpgDQGcFmaJgB",  # Adam — fallback for Yoruba
    "ha":     "pNInz6obpgDQGcFmaJgB",  # Adam — fallback for Hausa
}

AUDIO_OUTPUT_DIR = "audio_outputs"
os.makedirs(AUDIO_OUTPUT_DIR, exist_ok=True)

def speak(text: str, language_code: str = "en", output_path: str = None) -> dict:

    """
    Converts text to speech using ElevenLabs.

    Args:
        text:          Response text from Claude RAG
        language_code: Language code for voice selection
        output_path:   Where to save the audio file
                       If None a unique filename is generated

    Returns:
        dict with audio_path and success status
    """

    if not text or not text.strip():
        return {
            "audio_path": None,
            "success": False,
            "error": "No text provided"
        }
    
        # Generate unique filename if not provided
    if not output_path:
        filename = f"response_{uuid.uuid4().hex[:8]}.mp3"
        output_path = os.path.join(AUDIO_OUTPUT_DIR, filename)

     # Select voice based on language
    voice_id = VOICES.get(language_code, VOICES["en"])

    try:
        # Generates audio
        audio = voice_client.text_to_speech.convert(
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

        # Save to file
        with open(output_path, "wb") as f:
            for chunk in audio:
                f.write(chunk)

        return {
            "audio_path": output_path,
            "success": True,
            "error": None
        }

    except Exception as e:
        return {
            "audio_path": None,
            "success": False,
            "error": str(e)
        }
    

def speak_text(text: str, language_code: str = "en") -> str:
    """
    Simplified function — returns audio file path.
    Used by pipeline.py.
    """
    result = speak(text, language_code)
    return result["audio_path"] if result["success"] else None


# ── Test ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🌱 Testing ElevenLabs TTS")
    print("=" * 50)

 # Test 1 — English
    print("\n📍 TEST 1 — English")
    text_en = (
        "Hello farmer. Your cassava shows signs of "
        "Cassava Mosaic Disease. Please remove infected "
        "leaves immediately and use resistant varieties."
    )
    result = speak(text_en, language_code="en")
    if result["success"]:
        print(f"✅ Audio saved: {result['audio_path']}")
    else:
        print(f"❌ Error: {result['error']}")

    # Test 2 — Pidgin
    print("\n📍 TEST 2 — Pidgin")
    text_pidgin = (
        "Oga farmer, wetin dey affect your cassava na "
        "Cassava Mosaic Disease. Na whitefly carry the virus. "
        "Remove the sick leaf quick quick before e spread."
    )
    result = speak(text_pidgin, language_code="pidgin")
    if result["success"]:
        print(f"✅ Audio saved: {result['audio_path']}")
    else:
        print(f"❌ Error: {result['error']}")

    print("\n📂 Check audio_outputs/ folder for generated files")

