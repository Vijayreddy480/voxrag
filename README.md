# VoxRAG

VoxRAG is a voice assistant that answers questions from your own documents. You speak; it transcribes your speech, searches the documents, answers in a few spoken sentences and says which document the answer came from. Everything runs on your own machine with open models: no cloud API keys.

## What it does

- **Streaming speech-to-text service** built on [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR). It has an OpenAI-compatible HTTP endpoint and a WebSocket endpoint for live captions, with voice activity detection (Silero VAD) and filters that drop the text speech models invent on silence and noise.
- **Voice agent** built on [LiveKit Agents](https://github.com/livekit/agents), with a custom STT plugin for the service above, a local LLM (Qwen3 through [Ollama](https://ollama.com)) and local text-to-speech ([Kokoro](https://github.com/remsky/Kokoro-FastAPI)).
- **Agentic RAG.** The LLM decides when to call a `search_documents` tool. Retrieval is hybrid: BM25 keyword search and dense embeddings, fused with reciprocal rank fusion, then reordered by a cross-encoder. Every passage carries its source, so answers can cite it.
- **Optional safety guard** using Qwen3Guard on what the user says.
- **Evaluation scripts** for retrieval (hit@k, MRR) and speech recognition (word error rate, latency).
- **One-command deployment** with Docker Compose, on CPU or NVIDIA GPU.

## Architecture

```
  Browser (mic + speaker)
        |  WebRTC audio, transcripts
        v
  +-------------------+        +------------------------------------------------+
  |  LiveKit server   |<------>|  Agent (LiveKit Agents worker)                 |
  |  :7880            |        |                                                |
  +-------------------+        |  Silero VAD -> QwenASRSTT ---> ASR service     |
        ^                      |                                Qwen3-ASR :8000 |
        | token                |  LLM (Ollama, Qwen3) <-> tools:                |
  +-------------------+        |     search_documents -> hybrid index           |
  |  Web :8090        |        |     list_documents, current_date               |
  |  page + /api/token|        |  TTS (Kokoro) -> audio back to the room        |
  +-------------------+        +------------------------------------------------+
```

A spoken question goes through these steps:

1. The browser sends microphone audio to the LiveKit server over WebRTC.
2. The agent receives it. Silero VAD marks where the user starts and stops speaking.
3. Each finished utterance is sent as a WAV file to the ASR service, which runs Qwen3-ASR and returns the text.
4. The LLM reads the conversation and calls `search_documents` with a search phrase.
5. The hybrid index returns the top passages with their sources; the LLM writes a short spoken answer from them.
6. Kokoro turns the answer into speech, streamed back to the browser sentence by sentence.

Design decisions and the problems they solve are written up in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start with Docker

Requirements: Docker Desktop (or Docker Engine with Compose v2), about 30 GB of free disk for images and models (the Ollama image alone is about 8.5 GB), and 16 GB of RAM. An NVIDIA GPU is optional but makes answers several times faster.

```bash
git clone https://github.com/Vijayreddy480/voxrag.git
cd voxrag
cp .env.example .env

# CPU
docker compose up --build

# or NVIDIA GPU
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

The first start downloads the models (Qwen3-ASR about 1.2 GB, Qwen3 8B about 5 GB), which takes a while. When the logs show the agent is registered, open http://localhost:8090, press **Start talking** and ask, for example, "What is the late fee for tuition?"

To use your own documents, put `.md`, `.txt` or `.pdf` files in `data/docs/` and restart the agent. The index is rebuilt automatically the first time; to force a rebuild after changing files:

```bash
docker compose run --rm agent python -m voxrag.ingest
docker compose restart agent
```

## Services

| Service | What it runs | Port |
|---|---|---|
| `livekit` | LiveKit server (WebRTC media and signalling) | 7880, 7881/tcp, 7882/udp |
| `asr` | Speech-to-text API, Qwen3-ASR | 8000 |
| `ollama` | LLM server, Qwen3 8B by default | internal |
| `tts` | Kokoro text-to-speech, OpenAI-compatible | internal |
| `agent` | The voice agent and the document index | internal |
| `web` | Browser page and LiveKit token endpoint | 8090 |

## Running without Docker

Useful while developing. Python 3.11 or newer.

```bash
# 1. LLM
ollama pull qwen3:8b

# 2. Speech-to-text service
cd asr
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # or /whl/cpu
pip install -r requirements.txt
ASR_DEVICE=cuda:0 ASR_DTYPE=bfloat16 uvicorn app.main:app --port 8000

# 3. Text-to-speech
docker run -p 8880:8880 ghcr.io/remsky/kokoro-fastapi-cpu:latest

# 4. Agent, talking through your terminal's microphone (no LiveKit server needed)
cd agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m voxrag.agent download-files
DOCS_DIR=../data/docs INDEX_DIR=../data/index python -m voxrag.agent console
```

## Using the speech-to-text service on its own

```bash
# A file
curl -F file=@question.wav -F language=en http://localhost:8000/v1/audio/transcriptions
# {"text": "What is the late fee for tuition?", "language": "en", "duration": 2.4, "latency_ms": 180}
```

Live captions over WebSocket at `ws://localhost:8000/v1/stream`:

```
-> {"type": "start", "sample_rate": 48000, "format": "s16le", "language": null}
-> binary PCM frames
<- {"type": "partial", "text": "what is the late"}
<- {"type": "final", "text": "What is the late fee for tuition?", "language": "en", "start": 0.4, "end": 2.8}
-> {"type": "stop"}
<- {"type": "done"}
```

## Configuration

All settings are environment variables; see [.env.example](.env.example).

| Variable | Default | Meaning |
|---|---|---|
| `ASR_MODEL` | `Qwen/Qwen3-ASR-0.6B` | Speech model. `Qwen/Qwen3-ASR-1.7B` is more accurate and slower. |
| `ASR_LANGUAGE` | empty | Fix the spoken language (`en`, `hi`, ...). Empty means auto-detect. |
| `LLM_MODEL` | `qwen3:8b` | Any Ollama model that supports tool calling and can answer without a long thinking phase. Avoid thinking-only models such as the current `qwen3:4b` tag: they ignore `/no_think` and reason for 20 to 60 seconds before each reply, so the agent times out. `qwen3:4b-instruct` is a smaller choice that does not think. |
| `TTS_VOICE` | `af_heart` | Kokoro voice. |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Embedding model for dense search. |
| `RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Cross-encoder. Empty turns reranking off. |
| `TOP_K` | `4` | Passages given to the LLM per search. |
| `GUARD_BASE_URL` | empty | OpenAI-compatible endpoint serving Qwen3Guard. Empty turns the guard off. |

## Evaluation

```bash
pip install -r requirements-dev.txt
python eval/retrieval_eval.py
```

Results on the sample documents in `data/docs` (24 questions written in different words from the documents, 19 chunks, laptop CPU):

| Setup | hit@1 | hit@4 | MRR | Time per query |
|---|---|---|---|---|
| BM25 + dense, RRF | 0.71 | 0.96 | 0.82 | 18 ms |
| BM25 + dense, RRF, cross-encoder | 0.83 | 1.00 | 0.90 | about 300 ms |

The sample set is small; treat it as a regression check, not a benchmark. For speech recognition, put `.wav` files with matching `.txt` transcripts in a folder (a slice of FLEURS or Common Voice works well) and run:

```bash
python eval/asr_eval.py --data path/to/clips --url http://localhost:8000 --language en
```

To test the whole voice loop without a microphone, record a question as a WAV file and play it into a call against the running stack. The script joins a room like the browser does, waits for the greeting, speaks the question, records the spoken answer, re-transcribes it with the ASR service and checks it for the expected words:

```bash
pip install livekit livekit-api httpx numpy
python eval/e2e_voice.py --wav question.wav --expect "100|hundred" --out answer.wav
```

On Windows, if the call fails with "transport timed out", add `--livekit-url ws://127.0.0.1:7880` (`localhost` may resolve to IPv6 first).

## Tests

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

The tests need no GPU and no model downloads: the ASR tests use a stand-in engine and an energy-based VAD, and the retrieval tests use a hashing embedder. CI runs them on every push, then validates the Compose files and builds the agent image.

## Project layout

```
asr/                    Speech-to-text service (FastAPI)
  app/main.py           HTTP and WebSocket endpoints
  app/engine.py         Qwen3-ASR wrapper
  app/streaming.py      VAD-based utterance segmenter
  app/filters.py        Silence gate and hallucination filters
agent/                  Voice agent and web server (one image, two services)
  voxrag/agent.py       LiveKit Agents worker: session, tools, prompt
  voxrag/stt_plugin.py  STT plugin that calls the ASR service
  voxrag/rag/           Loader, chunker, models, hybrid index
  voxrag/guard.py       Optional Qwen3Guard check
  voxrag/web.py         Token endpoint and static page
data/docs/              Documents to answer from (sample: a fictional college handbook)
eval/                   Retrieval and ASR evaluation scripts
tests/                  Unit tests
docs/ARCHITECTURE.md    Design decisions and known limits
```

## Roadmap

- Native streaming STT plugin over the WebSocket endpoint, so partial transcripts reach the agent while the user is still speaking
- Noise suppression (DeepFilterNet) before recognition
- Answer-quality evaluation (faithfulness, answer relevance) with an LLM judge
- Indian-language documents and voices

## Acknowledgements

Built on LiveKit Agents (Apache-2.0), Qwen3-ASR and Qwen3 (Apache-2.0), Ollama (MIT), Kokoro-FastAPI (Apache-2.0), fastembed (Apache-2.0), rank-bm25 (Apache-2.0) and Silero VAD (MIT).

## License

MIT. See [LICENSE](LICENSE).
