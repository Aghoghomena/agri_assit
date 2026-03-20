from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException


# Makes language detection deterministic
# Without this you get different results on same text
DetectorFactory.seed = 42

# ── Language definitions ──────────────────────────────────────
# Languages supported by AgriAssist
SUPPORTED_LANGUAGES = {
    "en":      "English",
    "pidgin":  "Nigerian Pidgin English",
    "yo":      "Yoruba",
    "ha":      "Hausa",
}


# Nigerian Pidgin English regardless of what
# langdetect returns
PIDGIN_MARKERS = [
    "don", "dey", "wetin", "oga", "wahala",
    "abeg", "make", "wey", "dem", "na na",
    "sabi", "chop", "kpele", "e don", "e dey",
    "no be", "fit", "small small", "quick quick",
    "sef", "abi", "sha", "nah", "comot","e get",
    "shey", "una", "im", "em", "dis", "dat", "de", "go", "go dey", "go don", "go fit"
]

# Yoruba markers
YORUBA_MARKERS = [
    "mo", "ewe", "agbado", "kini", "bawo",
    "eso", "igi", "arun", "joko", "wa",
    "ogun", "omi", "ile", "oko", "se",
    "ni", "ti", "fun", "si", "bi"
]

# Hausa markers
HAUSA_MARKERS = [
    "nawa", "yaya", "gida", "gonar", "ina",
    "wannan", "tsire", "ganye", "cuta", "magani",
    "noma", "kasa", "ruwa", "rana", "dare",
    "na", "da", "mai", "ba", "ne"
]

def detect_language(text: str) -> dict:
    """
    Detects the language of a text string.

    Checks for Nigerian Pidgin first using marker words
    since langdetect cannot identify Pidgin natively.
    Then checks for Yoruba and Hausa markers.
    Falls back to langdetect for standard languages.

    Args:
        text: Transcribed text from farmer's voice note

    Returns:
        dict with:
            code     — language code
            name     — human readable name
            method   — how it was detected
    """

    if not text or not text.strip():
        return {
            "code": "en",
            "name": "English",
            "method": "default"
        }

    text_lower = text.lower()
    words = set(text_lower.split())

    # ── Check Pidgin first ────────────────────────────────────
    # Pidgin is most common for Nigerian farmers
    # langdetect cannot detect it so we use markers
    pidgin_hits = sum(
        1 for marker in PIDGIN_MARKERS
        if marker in text_lower
    )

    if pidgin_hits >= 2:
        return {
            "code": "pidgin",
            "name": "Nigerian Pidgin English",
            "method": "marker_detection",
            "confidence": pidgin_hits
        }
    
    # ── Check Yoruba ──────────────────────────────────────────
    yoruba_hits = sum(
        1 for marker in YORUBA_MARKERS
        if marker in words
    )

    if yoruba_hits >= 3:
        return {
            "code": "yo",
            "name": "Yoruba",
            "method": "marker_detection",
            "confidence": yoruba_hits
        }
    
    # ── Check Hausa ───────────────────────────────────────────
    hausa_hits = sum(
        1 for marker in HAUSA_MARKERS
        if marker in words
    )

    if hausa_hits >= 3:
        return {
            "code": "ha",
            "name": "Hausa",
            "method": "marker_detection",
            "confidence": hausa_hits
        }
    
     # ── Fall back to langdetect ───────────────────────────────
    # For standard English and other languages
    try:
        detected = detect(text)

        # Map to our supported languages
        if detected in SUPPORTED_LANGUAGES:
            return {
                "code": detected,
                "name": SUPPORTED_LANGUAGES[detected],
                "method": "langdetect"
            }
        else:
            # Default to English for unsupported languages
            return {
                "code": "en",
                "name": "English",
                "method": "langdetect_fallback",
                "original_detection": detected
            }

    except LangDetectException:
        return {
            "code": "en",
            "name": "English",
            "method": "error_fallback"
        }
    
def get_response_language_instruction(language_code: str) -> str:
        """
            Returns the instruction to give Claude about
            which language to respond in.

            This goes directly into the Claude system prompt.
        """

        instructions = {
            "pidgin": (
                "Respond in Nigerian Pidgin English. "
                "Use warm, simple Pidgin that a rural farmer understands. "
                "Example style: 'Oga farmer, wetin dey happen na...'"
            ),
            "yo": (
                "Respond in Yoruba language. "
                "Use simple, clear Yoruba that a farmer understands. "
                "Keep agricultural terms simple."
            ),
            "ha": (
                "Respond in Hausa language. "
                "Use simple, clear Hausa that a farmer understands. "
                "Keep agricultural terms simple."
            ),
            "en": (
                "Respond in simple, clear English. "
                "Avoid technical jargon. "
                "Use short sentences a farmer can understand."
            )
        }

        return instructions.get(
            language_code,
            instructions["en"]
        )


def get_language_name(language_code: str) -> str:
    """Returns human readable language name."""
    return SUPPORTED_LANGUAGES.get(language_code, "English")


# ── Test ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🌱 Testing Language Detection")
    print("=" * 50)

    test_texts = [
        # Pidgin
        "My cassava leaf don yellow and e dey fall",
        "Oga wetin I go do my cassava don spoil",
        "The plant dey sick abeg help me",

        # Yoruba
        "Ewe cassava mi ti di ofeefee ati brown",
        "Bawo ni mo se le dena arun yii",

        # Hausa
        "Ganyen cassava na na rawaya kuma yana faduwa",
        "Yaya zan magance wannan cuta",

        # English
        "My cassava leaves are turning yellow with brown spots",
        "When should I plant cassava in dry season",
        "How do I treat cassava mosaic disease",
    ]

    for text in test_texts:
        result = detect_language(text)
        print(f"\n📝 Text: {text[:50]}...")
        print(f"   Language: {result['name']}")
        print(f"   Code: {result['code']}")
        print(f"   Method: {result['method']}")

    # Show response instructions
    print("\n\n📋 Response Instructions:")
    print("─" * 40)
    for code in ["pidgin", "yo", "ha", "en"]:
        print(f"\n{get_language_name(code)}:")
        print(f"  {get_response_language_instruction(code)}")