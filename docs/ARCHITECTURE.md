# Architecture and design decisions

This document explains why VoxRAG is built the way it is, the problems each part solves, and the known limits.

## Goals

1. Answer spoken questions from a private set of documents, with the source named.
2. Run entirely on one machine with open models, so no document or voice leaves it.
3. Keep each model behind its own service, so any one of them can be swapped without touching the rest.

## The request path and where the time goes

A voice turn has five waits in a row: end-of-speech detection, speech recognition, the LLM (including one tool call), retrieval, and the first sentence of speech. The user hears nothing until all five are done, so each stage is chosen to keep its share small.

| Stage | Component | How the wait is kept short |
|---|---|---|
| End of speech | Silero VAD in the agent | About half a second of silence ends a turn (VAD default plus LiveKit's endpointing delay); shorter cuts people off mid-sentence |
| Speech to text | Qwen3-ASR 0.6B | Only the finished utterance is sent; silence and very short clips never reach the model |
| LLM | Qwen3 8B through Ollama | `/no_think` turns off long reasoning; answers limited to two or three sentences |
| Retrieval | BM25 + dense + cross-encoder | Only the top 10 fused passages are reranked (about 0.3 s on CPU instead of 0.5 s for 20) |
| Speech out | Kokoro | LiveKit streams the answer to TTS sentence by sentence, so speech starts before the answer is complete |

LiveKit Agents logs the timing of every stage (`metrics_collected`), so slow turns can be traced to one stage.

## Decisions

### A separate speech-to-text service instead of running the model inside the agent

The ASR model needs a GPU and PyTorch; the agent does not. Keeping them apart gives a small CPU-only agent image, lets one GPU service serve several agents, and makes the ASR usable on its own (HTTP and WebSocket). The HTTP endpoint follows the OpenAI transcription API shape, so other tools can call it without changes.

### Batch recognition per utterance, wrapped as streaming

The agent sends one request per finished utterance rather than streaming audio continuously. LiveKit's `StreamAdapter` combines the batch plugin with VAD to behave like a streaming STT. This is simpler and, for short questions, almost as fast: the user has stopped talking when recognition starts, and a 0.6B model on a GPU takes a fraction of a second for a few seconds of audio. The cost is no partial transcripts inside the agent; the WebSocket endpoint already produces them, and a native streaming plugin is on the roadmap.

### The client declares its audio format

The WebSocket protocol starts with a message naming the sample rate and PCM format (`s16le` or `f32le`). Guessing the format from the bytes is fragile: the same bytes can be read either way, and a wrong guess produces loud noise that the model then "transcribes". An explicit contract removes that class of bug.

### Guarding against invented text

Speech models trained on subtitles produce phrases such as "Thanks for watching" on silence, and sometimes get stuck repeating a word. VoxRAG handles this in two places:

- **Before the model:** clips under 0.3 s or quieter than -50 dBFS are not sent at all.
- **After the model:** a run of a repeated word or phrase is cut to three repetitions, and known filler phrases are dropped when the clip was short.

### Hybrid retrieval with reranking

Questions about rules mix two kinds of words. Exact terms ("revaluation", "B.Tech", "31 July") are matched best by BM25. Paraphrases ("can my parents come to my room" against "visitors are not allowed in rooms") are matched best by embeddings. Running both and merging with reciprocal rank fusion needs no score calibration: only ranks are combined. A cross-encoder then reads the question and each passage together, which is more accurate than comparing two separate embeddings. On the sample set this raised hit@1 from 0.71 to 0.83.

### Chunks remember their heading

Each chunk stores the Markdown heading it sits under, and the heading is indexed with the text. A paragraph that says "The fee is 500 rupees per course" is ambiguous on its own; under the heading "Revaluation" it is not. The heading is also the citation the agent reads out.

### The index refuses a mismatched embedding model

The saved index records which embedding model produced its vectors. Loading it with a different model raises an error and triggers a rebuild. Vectors from two models are not comparable, and searching them returns plausible-looking but wrong results with no error, which is hard to notice.

### Retrieval as a tool, not a fixed step

The LLM calls `search_documents` when it needs to, and writes the search phrase itself. Greetings and follow-ups such as "say that again" skip retrieval. A vague question ("what about the deadline?") becomes a precise search using the conversation so far.

### WebRTC inside Docker

WebRTC media goes to an IP address the LiveKit server advertises. Inside Docker the server sees its container address, which the browser on the host cannot reach. VoxRAG advertises `127.0.0.1` and publishes the media ports, which works for the browser. The agent then runs in the LiveKit container's network namespace (`network_mode: service:livekit`), where `127.0.0.1` is also the server, so the same address works for both. On a real server the advertised address would be its public IP and the agent would run normally.

### Fail open on the guard

If the Qwen3Guard service is down, the turn continues and the failure is logged. For a document Q&A assistant, refusing all conversation when a side service fails is worse than briefly running without the guard. A deployment with stricter needs would change this to fail closed.

## Known limits

- One ASR request runs at a time per model instance (a lock around `generate`). Several simultaneous users queue; the vLLM backend of `qwen-asr` would batch them.
- PDF support uses the text layer only; scanned PDFs need OCR first.
- The sample evaluation set has 24 questions over 19 chunks. It catches regressions; it does not measure quality on real document collections.
- The LiveKit configuration is for local use only: no TLS and a development key.
