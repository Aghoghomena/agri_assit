![Python](https://img.shields.io/badge/Python-3.13-blue)
![LangChain](https://img.shields.io/badge/LangChain-enabled-blueviolet)
![LangSmith](https://img.shields.io/badge/LangSmith-traced-orange)
# AgriAssist — AI Crop Advisory for Nigerian Farmers 🟢 v1 · Terminal · Working    🟡 v2 · WhatsApp · In Development

AgriAssist is a voice and text-based AI system that gives Nigerian smallholder cassava farmers instant, localised crop disease advice — in their own language, spoken back to them as audio. A farmer can send a voice note asking why their cassava leaves are turning yellow and receive a spoken response grounded in real agricultural knowledge, tailored to their state's climate and agro-ecological zone.

### Why it matters

Nigeria is the world's largest cassava producer, yet most smallholder farmers have no affordable access to agronomists. Crop disease can wipe out an entire harvest before help arrives. AgriAssist bridges that gap — it works with voice (no typing required) and messages, supports Nigerian Pidgin and local languages, and gives grounded advice backed by a knowledge base rather than hallucinated recommendations.

---

## Demo

> Coming soon — link will be added here when deployed.

To run locally, see [How to Run](#how-to-run) below.

### Versions

**v1 (current)** — Terminal-based. Run queries via text or audio file through the command line. Designed for testing and evaluation of the core pipeline.

**v2 (planned)** — WhatsApp integration. Farmers will be able to send voice notes directly via WhatsApp and receive spoken advisory responses — no app download required.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    FARMER INPUT                         │
│              Voice Recording or Text Query              │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│               AUDIO PROCESSOR  (audio_processor.py)     │
│   Noise removal · EQ boost · Format conversion (ffmpeg) │
└────────────────────────┬────────────────────────────────┘
                         │ cleaned WAV
                         ▼
┌─────────────────────────────────────────────────────────┐
│                  STT  (stt.py)                          │
│             Whisper — multilingual transcription        │
└──────────────┬──────────────────────────────────────────┘
               │ transcribed text
               ▼
┌──────────────────────────────┐   ┌───────────────────────────────┐
│   LANGUAGE DETECTION         │   │   LOCATION + CLIMATE CONTEXT  │
│   (language.py)              │   │   (nigeria_context.py)        │
│   English / Pidgin /         │   │   (climate.py)                │
│   Yoruba / Hausa             │   │   Zone · Rainfall · Season    │
└──────────────┬───────────────┘   └───────────────┬───────────────┘
               │                                   │
               └──────────────┬────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│              RETRIEVER  (retriever.py)                  │
│   FAISS vector index · Sentence-BERT embeddings         │
│   Top-k semantic search over cassava knowledge base     │
└────────────────────────┬────────────────────────────────┘
                         │ top-k chunks
                         ▼
┌─────────────────────────────────────────────────────────┐
│                RAG  (rag.py)                            │
│   LLM prompt = query + chunks + zone + climate          │
│   Groq / Gemini / Cloudflare / DeepSeek (via lms.py)   │
│   Grounded response — no hallucinated treatments        │
└────────────────────────┬────────────────────────────────┘
                         │ advisory text
                         ▼
┌─────────────────────────────────────────────────────────┐
│                TTS  (tts.py)                            │
│   ElevenLabs (primary) → gTTS fallback                  │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
                  🔊 Audio Response
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | Groq (Llama 3.1), Gemini, Cloudflare Workers AI, DeepSeek |
| Embeddings | Sentence-BERT (`all-MiniLM-L6-v2`) via `sentence-transformers` |
| Vector Store | FAISS (Facebook AI Similarity Search) |
| Orchestration | LangChain Core (`langchain-groq`, `langchain-google-genai`) |
| Observability | LangSmith |
| STT | OpenAI Whisper |
| TTS | ElevenLabs (primary), gTTS (fallback) |
| Audio Processing | noisereduce, soundfile, ffmpeg |
| Climate Data | Open-Meteo API |
| Language | Python 3.13 |

---

## What I Learned / Challenges

**Multi-language detection without a model** — `langdetect` cannot identify Nigerian Pidgin English, so I built a marker-word detection layer that runs before the fallback. Getting the threshold right (≥2 Pidgin markers) without false-positives from English sentences that happen to contain "don" or "na" took iteration.

**Grounding the LLM** — Early versions of the system would hallucinate treatments not in the knowledge base. The fix was tightening the system prompt rules and only passing retrieved chunks as context, forcing the model to cite what it knows or admit uncertainty.

**Audio quality from real field recordings** — Test audio from a phone recorded near a market was nearly unusable. Adding a noise reduction + EQ pipeline (`audio_processor.py`) using `noisereduce` with a 0.5s noise sample significantly improved Whisper accuracy.

**FAISS path bugs** — `os.makedirs("indexes")` only creates the top-level directory; `os.path.join("indexes", "indexes/text_index.faiss")` doubles the path. This caused silent write failures. Fixed by building paths consistently from a single `index_dir` root.

**LangChain vs Anthropic SDK differences** — The RAG module was originally written using the Anthropic SDK call style (`llm.messages.create`, `message.content[0].text`, `message.usage.input_tokens`). Switching to a LangChain `ChatGroq` object required rewriting the call to `llm.invoke()` and reading `message.content` and `message.response_metadata` instead.

---

## How to Run

### 1. Clone and set up environment

```bash
git clone <your-repo-url>
cd agriassist
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
brew install ffmpeg   # macOS — required for audio processing
```

### 2. Create your `.env` file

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

### 3. Build the knowledge base index

Run once, or whenever you update your source documents:

```bash
python load_sources.py   # chunks documents
python embedder.py       # builds FAISS index
```

### 4. Run

```bash
python app.py
```

Select `text` to run predefined queries, or `audio` to run audio files through the full pipeline.

---

## Supported Languages

| Language | Code |
|---|---|
| English | `en` |
| Nigerian Pidgin | `pidgin` |
| Yoruba | `yo` |
| Hausa | `ha` |

## Supported States

Lagos, Ogun, Benue, Kogi, Kano, Kaduna, Abuja, Rivers, Enugu, Imo
(Falls back to Guinea Savanna defaults for unlisted states)

---

## Project Structure

```
agriassist/
├── app.py              # Entry point and test runner
├── rag.py              # RAG response generation
├── retriever.py        # FAISS semantic search
├── embedder.py         # Build knowledge base index
├── load_dataset.py     # Chunk source documents
├── stt.py              # Whisper speech-to-text
├── tts.py              # ElevenLabs + gTTS text-to-speech
├── audio_processor.py  # Noise removal and audio enhancement
├── language.py         # Language detection
├── climate.py          # Real-time climate data
├── nigeria_context.py  # Nigerian state and zone data
├── lms.py              # LLM selector (Groq, Gemini, Cloudflare, DeepSeek)
├── evaluate.py         # Evaluation runner
├── evaluator.py        # Evaluation metrics
├── knowledge_base/     # Source documents and chunks
├── indexes/            # Generated FAISS index
├── audio_outputs/      # Generated audio responses
└── requirements.txt
```
Built by Aghogho Joy Olokpa — connect with me on LinkedIn https://www.linkedin.com/in/aghogho-olokpa-1b0b11115.
