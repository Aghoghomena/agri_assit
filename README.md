# AgriAssist — AI Crop Advisory for Nigerian Farmers

AgriAssist is a voice and text-based AI advisory system that helps Nigerian smallholder cassava farmers diagnose crop diseases and get farming advice. It supports English, Nigerian Pidgin, Yoruba, and Hausa, and uses real-time climate data to give location-specific recommendations.

---

## How It Works

1. **Input** — Farmer asks a question by voice or text
2. **Transcribe** — Voice input is transcribed using Whisper (OpenAI)
3. **Language Detection** — Detects English, Pidgin, Yoruba, or Hausa
4. **Location Context** — Pulls agro-ecological zone data for the farmer's Nigerian state
5. **Climate Context** — Fetches live 14-day rainfall and temperature data
6. **Knowledge Retrieval** — Searches a FAISS vector index of cassava disease knowledge
7. **RAG Response** — Generates a grounded advisory response via an LLM (Groq/Gemini)
8. **Text-to-Speech** — Converts response to audio using ElevenLabs (audio mode only)

---

## Project Structure

```
agriassist/
├── app.py              # Main entry point — run this
├── pipeline.py         # Full pipeline orchestration
├── rag.py              # RAG response generation (LLM)
├── retriever.py        # FAISS vector search
├── embedder.py         # Build the FAISS index from chunks
├── stt.py              # Speech-to-text (Whisper)
├── tts.py              # Text-to-speech (ElevenLabs)
├── language.py         # Language detection
├── climate.py          # Real-time climate data
├── nigeria_context.py  # Nigerian state/zone data
├── config.py           # LLM and API client setup
├── knowledge_base/     # Source documents and processed chunks
├── indexes/            # Generated FAISS index (created by embedder.py)
├── audio_outputs/      # Generated audio responses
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

### 3. Create your `.env` file

```
GROQ_API_KEY=your_groq_api_key
ELEVENLABS_API_KEY=your_elevenlabs_api_key
GEMINI_API_KEY=your_gemini_api_key
GEMINI_API_MODEL=gemini-2.5-flash-lite

LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=agriassist
LANGCHAIN_ENDPOINT=https://eu.api.smith.langchain.com
```

### 4. Build the knowledge base index

This only needs to be run once (or when you update your knowledge base documents).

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
  1. text  — type your question
  2. audio — provide an audio file path
```

### Text mode example

```
Enter mode (text/audio): text
Enter your Nigerian state (e.g. Lagos): Benue
Enter your question: my cassava leaf don yellow and e get brown spot
```

### Audio mode example

```
Enter mode (text/audio): audio
Enter your Nigerian state (e.g. Lagos): Ogun
Enter path to audio file: audio_tests/test1.wav
```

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
python nigeria_context.py   # test zone/location data
python climate.py           # test climate data
python language.py          # test language detection
python retriever.py         # test knowledge base search
python tts.py               # test text-to-speech
```
