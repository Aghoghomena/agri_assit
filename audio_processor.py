import numpy as np
import soundfile as sf
import noisereduce as nr
import subprocess
import tempfile
import os
import whisper

def convert_to_wav(audio_path: str) -> str:
    """
    Converts any audio format to 16kHz mono WAV.
    This is the format Whisper works best with.
    """
    output_path = tempfile.mktemp(suffix=".wav")

    command = [
        "ffmpeg",
        "-i", audio_path,
        "-ar", "16000",    # 16kHz sample rate
        "-ac", "1",        # mono
        "-sample_fmt", "s16",
        "-y",
        output_path
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise Exception(f"FFmpeg conversion failed: {result.stderr}")

    return output_path

def remove_noise(audio_path: str) -> str:
    """
    Removes background noise from audio using spectral gating.

    How it works:
    1. Reads the audio as a numpy array
    2. Uses first 0.5 seconds as noise profile
       (assumes farmer has not started speaking yet)
    3. Learns the noise pattern from that sample
    4. Subtracts that noise pattern from the whole audio
    5. Saves cleaned audio to temp file

    This handles:
    - Wind noise in fields
    - Market background chatter
    - Motorbike engine noise
    - Room echo
    """

    # First convert to WAV
    wav_path = convert_to_wav(audio_path)

    # Load audio
    audio_data, sample_rate = sf.read(wav_path)

    # Use first 0.5 seconds as noise sample
    # This assumes a brief moment of background
    # before the farmer starts speaking
    noise_sample_duration = 0.5
    noise_sample_length = int(sample_rate * noise_sample_duration)

    if len(audio_data) > noise_sample_length:
        noise_sample = audio_data[:noise_sample_length]
    else:
        # Audio too short — use full audio as noise sample
        noise_sample = audio_data

    # Remove noise
    print("      🔧 Removing background noise...")
    cleaned_audio = nr.reduce_noise(
        y=audio_data,
        sr=sample_rate,
        y_noise=noise_sample,
        prop_decrease=0.75,    # How aggressively to remove noise
                               # 0.0 = no removal
                               # 1.0 = full removal (may distort voice)
                               # 0.75 = good balance
        stationary=False,      # Non-stationary handles changing
                               # background noise like wind
        n_fft=512,
        time_constant_s=1.0
    )

    # Normalise volume
    # Brings quiet recordings up to a consistent level
    max_amplitude = np.max(np.abs(cleaned_audio))
    if max_amplitude > 0:
        cleaned_audio = cleaned_audio / max_amplitude * 0.9

    # Save cleaned audio
    cleaned_path = tempfile.mktemp(suffix=".wav")
    sf.write(cleaned_path, cleaned_audio, sample_rate)

    # Clean up intermediate file
    if wav_path != audio_path:
        os.remove(wav_path)

    print("      ✅ Noise removed")
    return cleaned_path

def enhance_speech(audio_path: str) -> str:
    """
    Full audio enhancement pipeline:
    1. Convert to WAV
    2. Remove noise
    3. Boost speech frequencies
    4. Normalise volume

    This is the main function called by stt.py
    """

    # Step 1 — Convert format and remove noise
    cleaned_path = remove_noise(audio_path)

    # Step 2 — Boost speech frequencies using ffmpeg
    # Human voice lives in 80Hz to 8000Hz range
    # Boosting 1000-4000Hz makes speech clearer
    output_dir = "processed_audio"
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    enhanced_path = os.path.join(output_dir, f"{base_name}_enhanced.wav")

    command = [
        "ffmpeg",
        "-i", cleaned_path,
        "-af", (
            "equalizer=f=1000:width_type=o:width=2:g=3,"
            "equalizer=f=3000:width_type=o:width=2:g=2,"
            "highpass=f=80,"
            "lowpass=f=8000,"
            "volume=2.0"
        ),
        "-y",
        enhanced_path
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    # Clean up noise-removed file
    os.remove(cleaned_path)

    if result.returncode != 0:
        # If EQ fails just return the noise-cleaned version
        return cleaned_path

    return enhanced_path


def get_audio_info(audio_path: str) -> dict:
    """
    Returns basic info about an audio file.
    Useful for debugging transcription quality.
    """
    command = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        audio_path
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    import json
    try:
        info = json.loads(result.stdout)
        stream = info["streams"][0]
        return {
            "duration": float(stream.get("duration", 0)),
            "sample_rate": int(stream.get("sample_rate", 0)),
            "channels": int(stream.get("channels", 0)),
            "codec": stream.get("codec_name", "unknown")
        }
    except Exception:
        return {}


# ── Test ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python audio_processor.py audio_tests/audio1.m4a")
        sys.exit(1)

    audio_path = sys.argv[1]

    print(f"\n🔧 Processing: {audio_path}")
    print("=" * 50)

    # Show original audio info
    info = get_audio_info(audio_path)
    print(f"\nOriginal audio:")
    print(f"  Duration:    {info.get('duration', 'unknown')}s")
    print(f"  Sample rate: {info.get('sample_rate', 'unknown')}Hz")
    print(f"  Channels:    {info.get('channels', 'unknown')}")
    print(f"  Codec:       {info.get('codec', 'unknown')}")

    # Process audio
    enhanced_path = enhance_speech(audio_path)

    print(f"\n✅ Enhanced audio saved to: {enhanced_path}")
    print(f"\nNow transcribing enhanced audio with Whisper...")

    # Transcribe enhanced audio
    model = whisper.load_model("small")
    result = model.transcribe(
        enhanced_path,
        fp16=False,
        language="en",
        task="transcribe"
    )

    print(f"\n📝 Transcription: {result['text']}")
    print(f"🌍 Language:      {result['language']}")

    segments = result.get("segments", [])
    if segments:
        confidence = segments[0].get("avg_logprob", -1.0)
        print(f"📊 Confidence:    {round(confidence, 3)}")
        if confidence < -0.6:
            print("   ⚠️  Low confidence — audio may still be unclear")
        else:
            print("   ✅ Good confidence")

    # Clean up
    #os.remove(enhanced_path)