import whisper
import os


# ── Load model ────────────────────────────────────────────────
# We load the model once at module level so it is not
# reloaded every time a farmer submits a query.
# "base" model is fast and accurate enough for demo.
# Options: tiny, base, small, medium, large
# Larger = more accurate but slower to load and run

print("⏳ Loading Whisper model...")
MODEL = whisper.load_model("base")
print("✅ Whisper ready")

def transcribe(audio_path: str) -> dict:
    """
    Transcribes an audio file to text using Whisper.

    Whisper automatically detects the language.
    It handles English, Pidgin English, Yoruba,
    and Hausa without any configuration needed.

    Args:
        audio_path: Path to audio file (.wav, .mp3, .m4a)

    Returns:
        dict with:
            text     — transcribed text
            language — detected language code
            segments — timestamped segments
            success  — True/False
    """

    if not audio_path:
        return {
            "text": "",
            "language": "en",
            "segments": [],
            "success": False,
            "error": "No audio file provided"
        }

    if not os.path.exists(audio_path):
        return {
            "text": "",
            "language": "en",
            "segments": [],
            "success": False,
            "error": f"Audio file not found: {audio_path}"
        }

    try:
        # transcribe — Whisper detects language automatically
        result = MODEL.transcribe(
            audio_path,
            fp16=False,       # fp16=False for CPU — avoids warning
            verbose=False
        )

        text = result["text"].strip()
        language = result["language"]

        return {
            "text": text,
            "language": language,
            "segments": result.get("segments", []),
            "success": True,
            "error": None
        }

    except Exception as e:
        return {
            "text": "",
            "language": "en",
            "segments": [],
            "success": False,
            "error": str(e)
        }
    

def get_transcription_text(audio_path: str) -> str:
    """
    Simplified function — just returns the transcribed text.
    Used by pipeline.py when it only needs the text.
    """
    result = transcribe(audio_path)
    return result["text"] if result["success"] else ""
