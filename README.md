# AgriAssist — AI Crop Advisory for Nigerian Farmers

AgriAssist is a voice and text-based AI advisory system that helps Nigerian smallholder cassava farmers diagnose crop diseases and get farming advice. It supports English, Nigerian Pidgin, Yoruba, and Hausa, and uses real-time climate data to give location-specific recommendations.

---

## How It Works

1. **Input** — Farmer asks a question by voice or text
2. **Transcribe** — Voice input is enhanced (noise removal, EQ) then transcribed using Whisper
3. **Language Detection** — Detects English, Pidgin, Yoruba, or Hausa automatically
4. **Location Context** — Pulls agro-ecological zone data for the farmer's Nigerian state
5. **Climate Context** — Fetches live 14-day rainfall and temperature data
6. **Knowledge Retrieval** — Searches a FAISS vector index of cassava disease knowledge
7. **RAG Response** — Generates a grounded advisory response via an LLM (Groq, Gemini, Cloudflare, DeepSeek, or OpenAI — configurable via `lms.py`)
8. **Text-to-Speech** — Converts response to audio using ElevenLabs (falls back to gTTS if unavailable)

---

## Project Structure

```
agriassist/
├── app.py              # Main entry point — run this
├── rag.py              # RAG response generation (LLM)
├── retriever.py        # FAISS vector search
├── embedder.py         # Build the FAISS index from chunks
├── load_dataset.py     # Load and chunk source documents
├── stt.py              # Speech-to-text (Whisper)
├── stt2.py             # Alternative STT using Wav2Vec2
├── tts.py              # Text-to-speech (ElevenLabs + gTTS fallback)
├── audio_processor.py  # Audio enhancement (noise removal, EQ)
├── language.py         # Language detection
├── climate.py          # Real-time climate data
├── nigeria_context.py  # Nigerian state/zone data
├── lms.py              # LLM model selector (Groq, Gemini, Cloudflare, DeepSeek)
├── evaluate.py         # Pipeline evaluation runner
├── evaluator.py        # Evaluation metrics
├── knowledge_base/     # Source documents and processed chunks
├── indexes/            # Generated FAISS index (created by embedder.py)
├── audio_outputs/      # Generated audio responses
├── processed_audio/    # Enhanced audio files (created by audio_processor.py)
├── audio_tests/        # Test audio input files
├── requirements.txt
└── .env
```

---

## Setup

### 1. Clone and create a virtual environment

```bash
git clone <your-repo-url>
cd agriassist
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

You also need `ffmpeg` installed on your system (used for audio conversion):
```bash
brew install ffmpeg        # macOS
sudo apt install ffmpeg    # Ubuntu/Debian
```

### 3. Create your `.env` file

```
GROQ_API_KEY=your_groq_api_key
ELEVENLABS_API_KEY=your_elevenlabs_api_key   # optional — falls back to gTTS
GEMINI_API_KEY=your_gemini_api_key
GEMINI_API_MODEL=gemini-2.5-flash-lite
TOKENIZERS_PARALLELISM=false

LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=agriassist
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
```

> `ELEVENLABS_API_KEY` is optional. If not set, the system automatically falls back to gTTS (free, no credits needed).

### 4. Build the knowledge base index

Run once, or whenever you update your knowledge base documents:

```bash
python load_sources.py   # processes documents into chunks
python embedder.py       # builds the FAISS vector index
```

---

## Running the App

```bash
python app.py
```

You will be prompted to select a mode:

```
Select mode:
  1. text  — runs predefined text queries (no microphone needed)
  2. audio — runs audio file queries through the full pipeline
```

### Text mode

Runs through predefined queries in `app.py`. Edit `text_query_test_cases` to add your own.

### Audio mode

Runs audio files through the full pipeline — transcription, language detection, RAG, and speech output. Add files to `audio_tests/` and update `audio_query_test_cases` in `app.py`.

---

## TTS Behaviour

| Condition                        | Engine Used  |
|----------------------------------|--------------|
| `ELEVENLABS_API_KEY` set + valid | ElevenLabs   |
| ElevenLabs fails or key missing  | gTTS (free)  |

Audio responses are saved to `audio_outputs/`.

---

## Supported States

Lagos, Ogun, Benue, Kogi, Kano, Kaduna, Abuja, Rivers, Enugu, Imo
(Falls back to Guinea Savanna defaults for unlisted states)

## Supported Languages

| Language         | Code     |
|------------------|----------|
| English          | `en`     |
| Nigerian Pidgin  | `pidgin` |
| Yoruba           | `yo`     |
| Hausa            | `ha`     |

---

## Testing Individual Components

```bash
python nigeria_context.py    # test zone/location data
python climate.py            # test climate data fetching
python language.py           # test language detection
python retriever.py          # test knowledge base search
python audio_processor.py audio_tests/audio1.m4a   # test audio enhancement
python tts.py                # test text-to-speech
```
