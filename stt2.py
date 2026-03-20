from google.cloud import speech

def transcribe_google(audio_path: str) -> dict:
    client = speech.SpeechClient()

    with open(audio_path, "rb") as f:
        audio_content = f.read()

    audio = speech.RecognitionAudio(content=audio_content)

    config = speech.RecognitionConfig(
        encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
        sample_rate_hertz=16000,
        language_code="en-NG",   # Nigerian English specifically
        alternative_language_codes=["en-GB", "en-US"],
        enable_automatic_punctuation=True,
    )

    response = client.recognize(config=config, audio=audio)

    if response.results:
        text = response.results[0].alternatives[0].transcript
        confidence = response.results[0].alternatives[0].confidence
        return {
            "text": text,
            "confidence": confidence,
            "success": True
        }
    return {
        "text": "",
        "success": False
    }