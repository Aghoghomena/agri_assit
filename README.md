![Python](https://img.shields.io/badge/Python-3.13-blue)
![LangChain](https://img.shields.io/badge/LangChain-enabled-blueviolet)
![LangSmith](https://img.shields.io/badge/LangSmith-traced-orange)
# AgriAssist — AI Crop Advisory for Nigerian Farmers 🟢 v1 · Terminal · Working    🟡 v2 · WhatsApp · In Development

AgriAssist is a voice and text-based AI system that gives Nigerian smallholder cassava farmers instant, localised crop disease advice — in their own language, spoken back to them as audio. A farmer can ask why their cassava leaves are turning yellow and receive a spoken response grounded in real agricultural research, tailored to their state's climate and agro-ecological zone.

### Why it matters

Nigeria is the world's largest cassava producer, yet most smallholder farmers have no affordable access to agronomists. Crop disease can wipe out an entire harvest before help arrives. AgriAssist bridges that gap — it works with voice (no typing required), supports Nigerian Pidgin and local languages, and gives grounded advice backed by a knowledge base rather than hallucinated recommendations.

---

## Demo

> Coming soon — link will be added here when deployed.

To run locally, see [How to Run](#how-to-run) below.

### Versions

**v1 (current)** — Terminal-based. Ask questions interactively via the command line or send audio files through the full pipeline. Designed for testing and evaluation of the core pipeline.

**v2 (planned)** — WhatsApp integration. Farmers will be able to send voice notes directly via WhatsApp and receive spoken advisory responses — no app download required.

---

## Agent Architecture (LangGraph)

The core advisory pipeline runs as a LangGraph state machine. Each node receives the full `AgriAssistState` and returns updated fields only.

```
                        Farmer's Question
                               │
                               ▼
                    ┌─────────────────────┐
                    │   classify_query    │  Classifies into: disease_diagnosis /
                    │   (agent.py)        │  pest_management / farming_advice /
                    └──────────┬──────────┘  variety_selection / post_harvest / general
                               │
                               ▼
                    ┌─────────────────────┐
                    │   enrich_query      │  Attaches: Nigerian state, agro-ecological
                    │   (agent.py)        │  zone, season (wet/dry), climate data
                    └──────────┬──────────┘  via Open-Meteo API
                               │
                               ▼
                    ┌─────────────────────┐
                    │   retrieve          │  Multi-embedder retrieval — queries all
                    │   (retriever.py)    │  FAISS indexes in parallel:
                    └──────────┬──────────┘  MiniLM · MPNet · BGE · BM25
                               │
                               ▼
                    ┌─────────────────────┐
                    │   rrf_merge         │  Reciprocal Rank Fusion — merges ranked
                    │   (retriever.py)    │  lists from all embedders into one list
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   rerank            │  Cross-encoder + FlashRank reranking.
                    │   (retriever.py)    │  Scores are normalised and averaged when
                    └──────────┬──────────┘  both models are enabled.
                               │
                               ▼
                    ┌─────────────────────┐
                    │  summarise_retrieved │  LLM compresses each chunk to 3-4
                    │   (agent.py)        │  sentences, keeping all clinical facts.
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │  generate_answer    │  LLM synthesises a grounded advisory
                    │   (agent.py)        │  response citing sources by number.
                    └──────────┬──────────┘  Falls back to "I don't know" if
                               │             evidence is missing.
                               ▼
                          Final Answer
                        + Cited Sources
```

### State fields (`state.py`)

| Field | Set by | Description |
|---|---|---|
| `question` | Input | Raw farmer question |
| `question_type` | classify_query | Category label |
| `location_state` / `zone` / `season` | enrich_query | Nigerian context |
| `climate_data` / `climate_context` | enrich_query | Open-Meteo weather |
| `enriched_query` | enrich_query | Query string passed to retriever |
| `ranked_lists` | retrieve | Per-embedder result lists |
| `retrieved_docs` | rrf_merge → rerank | Merged + reranked chunks |
| `summarised_docs` | summarise_retrieved | Compressed chunks |
| `answer` / `sources` | generate_answer | Final output |

---

## Full System Architecture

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
│   (language.py)              │   │   (knowledge_base/            │
│   English / Pidgin /         │   │    nigeria_context.py)        │
│   Yoruba / Hausa             │   │   (climate.py)                │
└──────────────┬───────────────┘   └───────────────┬───────────────┘
               │                                   │
               └──────────────┬────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│              LANGGRAPH AGENT  (agent.py)                │
│   classify → enrich → retrieve → rrf → rerank →        │
│   summarise → generate_answer                           │
│                                                         │
│   Embedders : MiniLM · MPNet · BGE · BM25              │
│   Rerankers : Cross-encoder · FlashRank                 │
│   LLM       : DeepSeek / Groq / OpenRouter              │
└────────────────────────┬────────────────────────────────┘
                         │ advisory text
                         ▼
┌─────────────────────────────────────────────────────────┐
│                TTS  (tts.py)                            │
│   ElevenLabs (primary) → gTTS fallback                  │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
                  Audio Response
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph (state machine agent) |
| LLM | DeepSeek, Groq (Qwen 32B), OpenRouter |
| Embeddings | MiniLM, MPNet, BGE (`sentence-transformers`), BM25 |
| Vector Store | FAISS (one index per embedder) |
| Reranking | Cross-encoder + FlashRank (normalised ensemble) |
| Observability | LangSmith |
| STT | OpenAI Whisper |
| TTS | ElevenLabs (primary), gTTS (fallback) |
| Audio Processing | noisereduce, soundfile, ffmpeg |
| Climate Data | Open-Meteo API |
| Language Detection | langdetect + Pidgin marker-word layer |
| Language | Python 3.11+ |

---

## What I Learned / Challenges

**Multi-embedder retrieval + RRF** — No single embedding model dominates across all question types. Running MiniLM, MPNet, BGE, and BM25 in parallel then fusing their ranked lists with Reciprocal Rank Fusion consistently outperforms any single embedder.

**Multi-language detection without a model** — `langdetect` cannot identify Nigerian Pidgin English, so I built a marker-word detection layer that runs before the fallback. Getting the threshold right (≥2 Pidgin markers) without false-positives from English sentences that happen to contain "don" or "na" took iteration.

**Grounding the LLM** — Early versions of the system would hallucinate treatments not in the knowledge base. The fix was tightening the system prompt rules and only passing retrieved chunks as context, forcing the model to cite what it knows or admit uncertainty.

**Audio quality from real field recordings** — Test audio from a phone recorded near a market was nearly unusable. Adding a noise reduction + EQ pipeline (`audio_processor.py`) using `noisereduce` with a 0.5s noise sample significantly improved Whisper accuracy.

**FAISS path bugs** — `os.makedirs("indexes")` only creates the top-level directory; `os.path.join("indexes", "indexes/text_index.faiss")` doubles the path. This caused silent write failures. Fixed by building paths consistently from a single `index_dir` root.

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
DEEPSEEK_API_KEY=your_deepseek_api_key
OPENROUTER_API_KEY=your_openrouter_api_key
ELEVENLABS_API_KEY=your_elevenlabs_api_key   # optional — falls back to gTTS

TOKENIZERS_PARALLELISM=false

LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=agriassist
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
```

### 3. Build the knowledge base indexes

Run once, or whenever you update your source documents:

```bash
python load_dataset.py   # chunks documents (sentence / recursive / semantic / token)
python embedder.py --all # builds FAISS indexes for all embedders
```

### 4. Run the agent interactively

```bash
python agent.py
```

```
AgriAssist — Cassava Farming Advisor
Type your question and press Enter. Enter 'quit' to exit.

Your question: How do I treat cassava mosaic disease?
...
Your question: When is the best time to plant in Kano?
...
Your question: quit
```

### 5. Run the full app (audio + text)

```bash
python app.py
```

### 6. Run the embedder evaluation

```bash
# Quick check — no LLM scoring
python -m evaluator.embedder_eval --no-llm --questions 5

# Full scored evaluation
python -m evaluator.embedder_eval --questions 10
```

---

## Supported Languages

| Language | Code |
|---|---|
| English | `en` |
| Nigerian Pidgin | `pidgin` |
| Yoruba | `yo` |
| Hausa | `ha` |

## Supported States

All 36 Nigerian states + FCT. Falls back to Guinea Savanna defaults for any unlisted state.

---

## Project Structure

```
agriassist/
├── agent.py                  # LangGraph agent — interactive entry point
├── app.py                    # Full pipeline runner (audio + text)
├── state.py                  # AgriAssistState TypedDict
├── config.py                 # Config loader
├── config.yaml               # Chunking, embedder, retrieval settings
├── lms.py                    # LLM factory (DeepSeek, Groq, OpenRouter, Ollama)
├── retriever.py              # MultiRetriever + RRF + Reranker
├── embedder.py               # Build FAISS indexes
├── load_dataset.py           # Chunk source documents
├── climate.py                # Open-Meteo climate data
├── rag.py                    # Legacy RAG module
├── stt.py                    # Whisper speech-to-text
├── tts.py                    # ElevenLabs + gTTS text-to-speech
├── audio_processor.py        # Noise removal and audio enhancement
├── language.py               # Language detection
├── evaluator/
│   ├── embedder_eval.py      # Per-embedder retrieval evaluation
│   ├── dataset.py            # 30-question evaluation dataset
│   └── ...
├── knowledge_base/
│   ├── nigeria_context.py    # Nigerian state and zone data
│   ├── cassava_papers.json   # Source documents
│   └── processed/            # Chunked JSON files (gitignored)
├── indexes/                  # Generated FAISS indexes (gitignored)
├── audio_outputs/            # Generated audio responses (gitignored)
└── requirements.txt
```

---

Built by Aghogho Joy Olokpa — [LinkedIn](https://www.linkedin.com/in/aghogho-olokpa-1b0b11115)
