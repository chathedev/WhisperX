# WhisperX Forced Alignment — RunPod Serverless Worker

Runs forced alignment on full meeting audio using [WhisperX](https://github.com/m-bain/whisperX) + [KBLab/wav2vec2-large-voxrex-swedish](https://huggingface.co/KBLab/wav2vec2-large-voxrex-swedish). Takes assembled raw transcript from all 19 transcription chunks, returns precise word-level timestamps with confidence scores.

**FlashBoot optimized**: Alignment model loaded at module level, pre-cached in Docker image at build time.

## Pipeline

```
Audio → Split 19 chunks → 19x kbgpu workers (parallel) → TIVLY assembles → 1x WhisperX (this) → Word timestamps
```

This worker fires **after** all 19 transcription chunks return and are assembled by the TIVLY server.

## Deploy on RunPod

1. **Serverless → New Endpoint → Deploy from GitHub**
2. Connect repo: `chathedev/WhisperX`, branch: `main`
3. Dockerfile path: `Dockerfile` (auto-detected)
4. GPU: **RTX 4090**
5. Max Workers: **5** (one per concurrent meeting)
6. **Enable FlashBoot** in Endpoint Settings after creation

### How FlashBoot works here

The wav2vec2 alignment model is baked into the Docker image at build time (`builder/fetch_model.py`). At runtime, `handler.py` loads it at module level. FlashBoot snapshots this state — subsequent cold starts skip all downloads and model loading.

## API

**Input:**
```json
{
  "input": {
    "audio_url": "https://storage.example.com/full_meeting.wav",
    "segments": [
      { "text": "Hej och välkommen till mötet", "start": 0.0, "end": 2.5 },
      { "text": "Vi ska gå igenom punkterna", "start": 2.8, "end": 5.1 }
    ]
  }
}
```

**Output:**
```json
{
  "segments": [{
    "text": "Hej och välkommen till mötet",
    "start": 0.0,
    "end": 2.5,
    "words": [
      { "word": "Hej", "start": 0.0, "end": 0.25, "score": 0.98 },
      { "word": "och", "start": 0.3, "end": 0.45, "score": 0.95 }
    ]
  }],
  "words": [
    { "word": "Hej", "start": 0.0, "end": 0.25, "score": 0.98 }
  ]
}
```

## Example (Node.js)

```javascript
const RUNPOD_API_KEY = process.env.RUNPOD_API_KEY;
const ENDPOINT_ID = "your-alignment-endpoint-id";

async function alignTranscript(fullAudioUrl, assembledSegments) {
  const resp = await fetch(`https://api.runpod.ai/v2/${ENDPOINT_ID}/runsync`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${RUNPOD_API_KEY}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      input: { audio_url: fullAudioUrl, segments: assembledSegments },
    }),
  });
  return resp.json();
}
```

## Repo structure

```
├── Dockerfile              # CUDA 12.3 + cuDNN 9, installs deps, pre-caches model
├── builder/fetch_model.py  # Downloads wav2vec2 at build time
├── handler.py              # RunPod handler, alignment model at module level
├── requirements.txt        # Pinned deps
├── runpod.toml             # RunPod project config
└── test_input.json         # Local testing
```
