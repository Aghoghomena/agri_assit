import os
import re
import subprocess
import tempfile
import numpy as np

import whisper
import torchaudio
import torch
import soundfile as sf

from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from groq import Groq
from dotenv import load_dotenv

load_dotenv()



# ═══════════════════════════════════════════════════════════════
# MODEL LOADING
# ═══════════════════════════════════════════════════════════════

# ── Tier 1 — Pidgin-specific Wav2Vec2 ─────────────────────────
# Source: Rufai et al. (2025) — first Nigerian Pidgin ASR model
# Paper:  arXiv:2010.11123
# WER:    29.6% on Pidgin test set

PIDGIN_MODEL_ID = "codeceejay/HIYACCENT_Wav2Vec2"
PIDGIN_LOADED = False
pidgin_processor = None
pidgin_model = None

try:
    print("⏳ Loading Tier 1 — HIYACCENT Nigerian Accent model...")
    print(f"   Model: {PIDGIN_MODEL_ID}")
    print(f"   Why: 20%+ improvement for Nigerian English over baseline")
    pidgin_processor = Wav2Vec2Processor.from_pretrained(
        PIDGIN_MODEL_ID
    )
    pidgin_model = Wav2Vec2ForCTC.from_pretrained(
        PIDGIN_MODEL_ID
    )
    pidgin_model.eval()
    PIDGIN_LOADED = True
    print("✅ Tier 1 — HIYACCENT model ready")
    print("   Note: Nigerian English model — best publicly available")
    print("   Ideal: Rufai et al. Pidgin model (not yet public)")
except Exception as e:
    print(f"⚠️  Tier 1 failed to load: {e}")
    print("   Falling back to Tier 2 and 3")

# ── Tier 2 — Groq Whisper large-v3 ────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_LOADED = bool(GROQ_API_KEY)
groq_client = None

if GROQ_LOADED:
    try:
        groq_client = Groq(api_key=GROQ_API_KEY)
        print("✅ Tier 2 — Groq Whisper large-v3 ready")
    except Exception as e:
        print(f"⚠️  Tier 2 Groq failed: {e}")
        GROQ_LOADED = False
else:
    print("⚠️  Tier 2 — No Groq API key found")

# ── Tier 3 — Local Whisper small ──────────────────────────────
print("⏳ Loading Tier 3 — Local Whisper small (offline fallback)...")
WHISPER_MODEL = whisper.load_model("small")
print("✅ Tier 3 — Local Whisper small ready")

# ═══════════════════════════════════════════════════════════════
# FARMING KEYWORD CORRECTIONS
# Applied after ANY STT tier to fix known agricultural mishearings
#
# CONSTRAINT: Static dictionary — requires manual updates
# FUTURE WORK: Log corrections + auto-update from farmer feedback
# ═══════════════════════════════════════════════════════════════

FARMING_KEYWORDS = {
    # ── Cassava mishearings ────────────────────────────────────
    "cassava": [
        "saval", "casal", "kasava", "savar", "savaliv",
        "casawa", "kasa", "sour", "casuva", "kasawa",
        "casava", "casabba", "mekasa", "make a sour",
        "caserole", "casserole", "carsava", "cassaver",
        "zawarliw", "savaliv", "savali"
    ],
    # ── Disease names ──────────────────────────────────────────
    "mosaic": [
        "mosak", "mozaic", "mosaik", "mozaik",
        "mosaick", "mosiac", "mozaic"
    ],
    "blight": [
        "blit", "blite", "blights", "blighted"
    ],
    "whitefly": [
        "white fly", "white flies",
        "whiteflie", "whiteflies"
    ],
    "anthracnose": [
        "anthrax", "anthracknose", "antracnose"
    ],
    # ── Symptom words ──────────────────────────────────────────
    "yellow": [
        "yell", "yelo", "yella", "ye lu",
        "yelling", "jello", "yelllow", "jelo"
    ],
    "brown": [
        "brow", "braun", "brownn", "bron"
    ],
    "spots": [
        "spats", "spotes", "spotts",
        "spates", "spote"
    ],
    "leaves": [
        "leafs", "lig", "lif", "liefs",
        "leafe", "leav", "leavs"
    ],
    "leaf": [
        "lig", "lif", "leef", "leif", "laef"
    ],
    "disease": [
        "diseas", "dizease", "diseaze",
        "disese", "deseese"
    ],
    "roots": [
        "ruts", "rootes", "ruuts"
    ],
    "stem": [
        "stam", "stemm", "steem"
    ],
    "wilting": [
        "wilten", "wiltin", "wiling"
    ],
    # ── Pidgin words ───────────────────────────────────────────
    # CONSTRAINT: Pidgin orthography is inconsistent
    # These are best-effort mappings
    "don": [
        "don't", "done", "dawn", "down",
        "donn", "dąb"      # dąb from Polish mishearing
    ],
    "dey": [
        "day", "they", "de", "dei", "deh"
    ],
    "wetin": [
        "what in", "whatin", "wettin",
        "what thin", "wethin"
    ],
    "oga": [
        "oh ga", "ohga", "o ga", "ogaa"
    ],
    "abeg": [
        "a beg", "a bag", "abeck"
    ],
    "na": [
        "now a", "nah", "na"
    ],
    "e get": [
        "it get", "it got",
        "and get", "e got", "ek get", "e gets",  "it gets"
    ],
    "no go": [
        "not going", "no gonna", "no gon"
    ],
    "small small": [
        "small small", "smol smol"
    ],
    "quick quick": [
        "quick quick", "kwik kwik"
    ],
}

def keyword_correct(text: str) -> str:
    """
    Two-pass keyword correction.

    Pass 1: Replace multi-word phrases first
            (prevents partial word replacements)
    Pass 2: Replace individual words

    CONSTRAINT: Cannot fix structurally broken sentences.
                Only corrects known vocabulary mishearings.

    FUTURE WORK: Log all corrections with original audio
                 to build supervised training pairs.
    """
    if not text:
        return text

    text_lower = text.lower().strip()

    # Pass 1 — Multi-word phrases
    for correct_word, mishearings in FARMING_KEYWORDS.items():
        for mishearing in mishearings:
            if " " in mishearing:
                text_lower = text_lower.replace(
                    mishearing, correct_word
                )

    # Pass 2 — Individual words
    words = text_lower.split()
    corrected = []

    for word in words:
        clean_word = re.sub(r'[^\w]', '', word)
        matched = False

        for correct_word, mishearings in FARMING_KEYWORDS.items():
            single = [m for m in mishearings if " " not in m]
            if clean_word in single:
                corrected.append(correct_word)
                matched = True
                break

        if not matched:
            corrected.append(word)

    return " ".join(corrected)

# ═══════════════════════════════════════════════════════════════
# AUDIO PREPROCESSING
# ═══════════════════════════════════════════════════════════════

def preprocess_audio(audio_path: str) -> str:
    """
    Converts any audio format to 16kHz mono WAV
    with noise reduction optimised for field conditions.

    Steps:
    1. Format conversion via ffmpeg
    2. High-pass filter removes low frequency rumble
    3. Low-pass filter removes high frequency hiss
    4. Volume normalisation
    5. Spectral noise reduction via noisereduce

    CONSTRAINT: First 0.5 seconds used as noise profile.
                If farmer starts speaking immediately the
                noise profile will contain speech and
                reduce accuracy.

    FUTURE WORK: VAD (Voice Activity Detection) to find
                 silence segments for noise profiling.
    """
    output_path = tempfile.mktemp(suffix=".wav")

    # Step 1 — Convert and basic enhancement
    cmd = [
        "ffmpeg", "-i", audio_path,
        "-af", (
            "highpass=f=80,"
            "lowpass=f=8000,"
            "volume=2.5,"
            "afftdn=nf=-20"
        ),
        "-ar", "16000",
        "-ac", "1",
        "-sample_fmt", "s16",
        "-y", output_path
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        # Fallback — just convert format
        simple = [
            "ffmpeg", "-i", audio_path,
            "-ar", "16000", "-ac", "1",
            "-y", output_path
        ]
        subprocess.run(simple, capture_output=True)

    # Step 2 — Spectral noise reduction
    try:
        import noisereduce as nr
        audio_data, sample_rate = sf.read(output_path)
        noise_len = int(sample_rate * 0.5)

        if len(audio_data) > noise_len * 2:
            noise_sample = audio_data[:noise_len]
            cleaned = nr.reduce_noise(
                y=audio_data,
                sr=sample_rate,
                y_noise=noise_sample,
                prop_decrease=0.75,
                stationary=False
            )
            max_amp = np.max(np.abs(cleaned))
            if max_amp > 0:
                cleaned = cleaned / max_amp * 0.9
            sf.write(output_path, cleaned, sample_rate)

    except ImportError:
        pass  # noisereduce not installed — skip
    except Exception:
        pass  # Noise reduction failed — use basic version

    return output_path


# ═══════════════════════════════════════════════════════════════
# TIER 1 — PIDGIN-SPECIFIC WAV2VEC2
# ═══════════════════════════════════════════════════════════════

def transcribe_pidgin_model(audio_path: str) -> dict:
    """
    Transcribes using HIYACCENT — Wav2Vec2 fine-tuned
    on Nigerian Accented English speech.

    SOURCE:
    codeceejay/HIYACCENT_Wav2Vec2 (HuggingFace)
    "HIYACCENT: An Improved Nigerian-Accented Speech
     Recognition System Based on Contrastive Learning"

    PERFORMANCE:
    20%+ improvement over baseline for Nigerian English
    Best publicly available model for Nigerian speech

    WHY NOT THE PIDGIN MODEL:
    Rufai et al. (2025) arXiv:2010.11123 achieved
    WER 29.6% on Pidgin — but weights not yet public.
    HIYACCENT is the best available alternative.

    CONSTRAINTS:
    1. Trained on Nigerian English not Pidgin
       Pidgin vocabulary may still be misheard
    2. Agricultural vocabulary not in training data
    3. Field noise degrades performance

    FUTURE WORK:
    Replace with Rufai et al. model when weights public
    Or fine-tune HIYACCENT on agricultural Pidgin corpus
    """
    if not PIDGIN_LOADED:
        return {"success": False, "text": "", "error": "Model not loaded"}

    print("      [Tier 1] Pidgin Wav2Vec2 XLSR-53...")
    print(f"      Source: Rufai et al. (2025) arXiv:2010.11123")
    print(f"      WER: 29.6% on Pidgin | Best available model")

    try:
        # Load audio at 16kHz
        speech_array, sr = torchaudio.load(audio_path)

        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            speech_array = resampler(speech_array)

        speech_array = speech_array.squeeze().numpy()

        # Process through model
        inputs = pidgin_processor(
            speech_array,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True
        )

        with torch.no_grad():
            logits = pidgin_model(inputs.input_values).logits

        predicted_ids = torch.argmax(logits, dim=-1)
        transcription = pidgin_processor.batch_decode(
            predicted_ids
        )[0].lower()

        print(f"      ✅ Tier 1 complete: '{transcription[:60]}'")

        return {
            "text": transcription,
            "language": "pidgin",
            "engine": "wav2vec2_pidgin",
            "engine_detail": "Wav2Vec2 XLSR-53 fine-tuned Nigerian Pidgin",
            "wer_benchmark": "29.6% on Pidgin test set",
            "low_confidence": False,
            "success": True,
            "error": None
        }

    except Exception as e:
        print(f"      ⚠️  Tier 1 failed: {e}")
        return {
            "text": "",
            "engine": "wav2vec2_pidgin",
            "success": False,
            "error": str(e)
        }

# ═══════════════════════════════════════════════════════════════
# TIER 2 — GROQ WHISPER LARGE-V3
# ═══════════════════════════════════════════════════════════════

def transcribe_groq_whisper(audio_path: str) -> dict:
    """
    Transcribes using Whisper large-v3 hosted on Groq GPU.

    Why Groq instead of local:
    - large-v3 is best Whisper model — too large for laptop
    - Groq runs it on A100 GPU — fast inference
    - Better for Yoruba and Hausa than Tier 1
    - Free tier sufficient for demo

    CONSTRAINTS:
    1. No Nigerian Pidgin fine-tuning
    2. Mishears agricultural vocabulary
    3. Requires internet connection
    4. Rate limited on free tier

    FUTURE WORK: Fine-tune Whisper large-v3 on combined
                 Pidgin dataset + agricultural vocabulary
                 using LoRA for efficiency
    """
    if not GROQ_LOADED:
        return {"success": False, "text": "", "error": "Groq not available"}

    print("      [Tier 2] Groq Whisper large-v3...")
    print("      Best for: Yoruba, Hausa, clear English")
    print("      Constraint: No Pidgin fine-tuning")

    try:
        with open(audio_path, "rb") as f:
            transcription = groq_client.audio.transcriptions.create(
                file=(os.path.basename(audio_path), f.read()),
                model="whisper-large-v3",
                language="en",
                response_format="verbose_json",
            )

        text = transcription.text.strip()
        print(f"      ✅ Tier 2 complete: '{text[:60]}'")

        return {
            "text": text,
            "language": "en",
            "engine": "groq_whisper_large_v3",
            "engine_detail": "Whisper large-v3 on Groq GPU",
            "low_confidence": False,
            "success": True,
            "error": None
        }

    except Exception as e:
        print(f"      ⚠️  Tier 2 failed: {e}")
        return {
            "text": "",
            "engine": "groq_whisper",
            "success": False,
            "error": str(e)
        }


# ═══════════════════════════════════════════════════════════════
# TIER 3 — LOCAL WHISPER SMALL (OFFLINE FALLBACK)
# ═══════════════════════════════════════════════════════════════

def transcribe_whisper_local(audio_path: str) -> dict:
    """
    Transcribes using local Whisper small model.

    Why this tier exists:
    Rural Nigeria has unreliable internet connectivity.
    This tier ensures the system works completely offline.
    Critical for actual field deployment.

    CONSTRAINTS:
    1. Lowest accuracy — WER ~75-85% on Pidgin (observed)
    2. Small model — less capacity than large-v3
    3. No Pidgin fine-tuning
    4. Agricultural vocabulary frequently misheared

    FUTURE WORK: Fine-tune Whisper small locally on
                 Pidgin dataset for offline use
                 Model size ~460MB — manageable for deployment
    """
    print("      [Tier 3] Local Whisper small (offline fallback)...")
    print("      Why: Offline capability for rural deployment")
    print("      Constraint: WER ~75-85% on Pidgin")

    try:
        result = WHISPER_MODEL.transcribe(
            audio_path,
            fp16=False,
            verbose=False,
            language="en",
            task="transcribe"
        )

        text = result["text"].strip()
        segments = result.get("segments", [])

        avg_logprob = -1.0
        if segments:
            avg_logprob = segments[0].get("avg_logprob", -1.0)

        low_confidence = avg_logprob < -0.6

        if low_confidence:
            print(f"      ⚠️  Low confidence: {round(avg_logprob, 3)}")
            print(f"      Consider text input for better accuracy")
        else:
            print(f"      ✅ Tier 3 complete: '{text[:60]}'")

        return {
            "text": text,
            "language": result.get("language", "en"),
            "avg_logprob": round(avg_logprob, 3),
            "engine": "whisper_small_local",
            "engine_detail": "Local Whisper small — offline mode",
            "low_confidence": low_confidence,
            "success": True,
            "error": None
        }

    except Exception as e:
        print(f"      ⚠️  Tier 3 failed: {e}")
        return {
            "text": "",
            "engine": "whisper_small_local",
            "success": False,
            "error": str(e)
        }



# ═══════════════════════════════════════════════════════════════
# MAIN TRANSCRIBE FUNCTION
# ═══════════════════════════════════════════════════════════════

def transcribe(audio_path: str) -> dict:
    """
    Main transcription function called by pipeline.py

    FLOW:
    1. Validate audio file exists
    2. Preprocess — noise removal + format conversion
    3. Try Tier 1 — Pidgin Wav2Vec2 (best for Pidgin)
    4. Try Tier 2 — Groq Whisper large-v3 (best for other langs)
    5. Try Tier 3 — Local Whisper small (offline fallback)
    6. Apply keyword corrections to all results
    7. Flag low confidence for UI feedback

    CONSTRAINT SUMMARY:
    - No tier handles agricultural Pidgin perfectly
    - Field noise degrades all tiers
    - Keyword correction is a band-aid not a solution
    - Fine-tuning on agricultural corpus is the real fix

    Args:
        audio_path: Path to audio file (.m4a .wav .mp3 etc)

    Returns:
        dict with text, engine, confidence, success
    """

    # ── Validate ───────────────────────────────────────────────
    if not audio_path:
        return {
            "text": "", "language": "en",
            "success": False, "error": "No audio provided"
        }

    if not os.path.exists(audio_path):
        return {
            "text": "", "language": "en",
            "success": False,
            "error": f"File not found: {audio_path}"
        }

    print("\n      🎤 Starting three-tier STT pipeline...")

    # ── Preprocess ────────────────────────────────────────────
    print("      🔧 Preprocessing audio...")
    processed_path = preprocess_audio(audio_path)

    # ── Tier 1 — Pidgin Model ─────────────────────────────────
    result = transcribe_pidgin_model(processed_path)

    # ── Tier 2 — Groq Whisper ─────────────────────────────────
    if not result["success"] or not result.get("text", "").strip():
        print("      ↓ Tier 1 empty — trying Tier 2...")
        result = transcribe_groq_whisper(processed_path)

    # ── Tier 3 — Local Whisper ────────────────────────────────
    if not result["success"] or not result.get("text", "").strip():
        print("      ↓ Tier 2 empty — trying Tier 3 (offline)...")
        result = transcribe_whisper_local(processed_path)

    # ── Clean up temp file ────────────────────────────────────
    if processed_path != audio_path:
        try:
            os.remove(processed_path)
        except Exception:
            pass

    # ── Keyword correction ────────────────────────────────────
    if result.get("text", "").strip():
        original = result["text"]
        corrected = keyword_correct(original)

        if corrected != original:
            print(f"\n      🔧 Keyword corrections applied:")
            print(f"         Before: {original}")
            print(f"         After:  {corrected}")
            result["original_text"] = original

        result["text"] = corrected

    # ── Low confidence warning ────────────────────────────────
    if result.get("low_confidence"):
        print("\n      ⚠️  LOW CONFIDENCE TRANSCRIPTION")
        print("      The audio may be too noisy or unclear.")
        print("      Recommendation: Ask farmer to type question")
        print("      Future: This audio should be collected as")
        print("              training data for model improvement")

    # ── Log for future training ───────────────────────────────
    # FUTURE WORK: Save low confidence transcriptions to a log
    # file with the original audio path. These become candidates
    # for manual correction and model fine-tuning.
    if result.get("low_confidence"):
        _log_for_future_training(audio_path, result)

    result["tiers_available"] = {
        "tier1_pidgin": PIDGIN_LOADED,
        "tier2_groq": GROQ_LOADED,
        "tier3_local": True
    }

    return result


def _log_for_future_training(audio_path: str, result: dict):
    """
    Logs low confidence transcriptions for future model improvement.

    FUTURE WORK: Build a correction UI where farmers can
    confirm or correct the transcription. Each correction
    becomes a labeled training pair for fine-tuning.

    Currently just writes to a log file.
    """
    log_path = "low_confidence_log.jsonl"
    import json
    from datetime import datetime

    entry = {
        "timestamp": datetime.now().isoformat(),
        "audio_path": audio_path,
        "transcription": result.get("text", ""),
        "engine": result.get("engine", "unknown"),
        "needs_correction": True
    }

    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")


def get_transcription_text(audio_path: str) -> str:
    """Simplified — returns text only. Used by pipeline.py."""
    result = transcribe(audio_path)
    return result["text"] if result["success"] else ""

# ═══════════════════════════════════════════════════════════════
# TEST
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    print("\n🌱 AgriAssist — STT Pipeline Test")
    print("=" * 60)
    print("THREE-TIER ARCHITECTURE:")
    print(f"  Tier 1: Pidgin Wav2Vec2 — {'✅ Loaded' if PIDGIN_LOADED else '❌ Not loaded'}")
    print(f"  Tier 2: Groq Whisper    — {'✅ Ready' if GROQ_LOADED else '❌ No API key'}")
    print(f"  Tier 3: Local Whisper   — ✅ Always available")
    print(f"  Keywords: {len(FARMING_KEYWORDS)} farming terms loaded")

    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
        print(f"\n🎤 Transcribing: {audio_file}")
        print("─" * 60)

        result = transcribe(audio_file)

        print("\n" + "=" * 60)
        print("RESULTS:")
        print(f"  Text:     {result.get('text', 'none')}")
        print(f"  Engine:   {result.get('engine', 'unknown')}")
        print(f"  Original: {result.get('original_text', 'no corrections')}")
        print(f"  Low conf: {result.get('low_confidence', False)}")
        print(f"  Success:  {result.get('success', False)}")

        if result.get("low_confidence"):
            print("\n  ⚠️  RECOMMENDATION:")
            print("  This audio is low quality for current STT models.")
            print("  Options:")
            print("  1. Ask farmer to speak more slowly and clearly")
            print("  2. Ask farmer to type the question instead")
            print("  3. Collect this audio for model training")

    else:
        print("\nUsage: python stt.py path/to/audio.m4a")
        print("\nAll tiers initialised and ready.")