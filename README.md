# WhisperX Forced Alignment — RunPod Serverless Worker

Runs forced alignment on full meeting audio using [WhisperX](https://github.com/m-bain/whisperX) with [KBLab/wav2vec2-large-voxrex-swedish](https://huggingface.co/KBLab/wav2vec2-large-voxrex-swedish). Takes the assembled raw transcript from all 19 transcription chunks and returns precise word-level timestamps with confidence scores.

This worker fires **after** all 19 transcription chunks have returned and been assembled by the TIVLY server.

## Deploy on RunPod (Deploy from GitHub)

1. Go to **RunPod Console → Serverless → New Endpoint**
2. Select **Deploy from GitHub**
3. Connect this repo: `https://github.com/chathedev/WhisperX`
4. RunPod will detect `runpod.toml` and build automatically — no Dockerfile needed

### Enable FlashBoot

1. After creating the endpoint, go to **Endpoint Settings**
2. Toggle **FlashBoot** ON
3. The alignment model loads at module level so FlashBoot snapshots the loaded state — subsequent cold starts skip model loading entirely

### Environment Variables

Set in `runpod.toml` — verify they appear in your endpoint config:

| Variable | Value |
|---|---|
| `HF_HOME` | `/models` |
| `TRANSFORMERS_CACHE` | `/models` |
| `HF_DATASETS_CACHE` | `/models` |

### GPU & Scaling

- **GPU**: RTX 4090 recommended
- **Max Workers**: 5 (one per concurrent meeting — alignment runs once per meeting, not in parallel)
- **Idle Timeout**: 5s recommended (FlashBoot makes cold starts cheap)

## API

### Input

```json
{
  "input": {
    "audio_url": "https://example.com/full_meeting.wav",
    "segments": [
      { "text": "Hej och välkommen till mötet", "start": 0.0, "end": 2.5 },
      { "text": "Vi ska gå igenom punkterna", "start": 2.8, "end": 5.1 }
    ]
  }
}
```

The `segments` array is the assembled output from all 19 transcription workers, sorted by time.

### Output

```json
{
  "segments": [
    {
      "text": "Hej och välkommen till mötet",
      "start": 0.0,
      "end": 2.5,
      "words": [
        { "word": "Hej", "start": 0.0, "end": 0.25, "score": 0.98 },
        { "word": "och", "start": 0.3, "end": 0.45, "score": 0.95 }
      ]
    }
  ],
  "words": [
    { "word": "Hej", "start": 0.0, "end": 0.25, "score": 0.98 },
    { "word": "och", "start": 0.3, "end": 0.45, "score": 0.95 }
  ]
}
```

## Example: Call After Transcription Assembly (Node.js)

```javascript
const RUNPOD_API_KEY = process.env.RUNPOD_API_KEY;
const ALIGNMENT_ENDPOINT_ID = "your-alignment-endpoint-id";

async function alignTranscript(fullAudioUrl, assembledSegments) {
  const response = await fetch(
    `https://api.runpod.ai/v2/${ALIGNMENT_ENDPOINT_ID}/runsync`,
    {
      method: "POST",
      headers: {
        "Authorization": `Bearer ${RUNPOD_API_KEY}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        input: {
          audio_url: fullAudioUrl,
          segments: assembledSegments,
        },
      }),
    }
  );

  return response.json();
}

// Usage: after all 19 transcription chunks return
const allChunkResults = await transcribeAllChunks(chunkUrls);
const assembledSegments = allChunkResults
  .sort((a, b) => a.chunk_index - b.chunk_index)
  .flatMap((chunk) => chunk.segments);

const aligned = await alignTranscript(fullAudioUrl, assembledSegments);
console.log("Aligned words:", aligned.output.words.length);
```

## Pipeline Flow

```
Audio File
    ↓
Split into 19 chunks
    ↓
19x kbgpu workers (parallel transcription)  ← chathedev/kbgpu
    ↓
TIVLY server assembles chunks in order
    ↓
1x WhisperX worker (forced alignment)       ← this repo
    ↓
Word-level timestamps with confidence scores
```

## FlashBoot Details

The alignment model is loaded at **module level** (outside the handler function):

```python
model_a, metadata = whisperx.load_align_model(
    language_code="sv", device="cuda",
    model_name="KBLab/wav2vec2-large-voxrex-swedish", model_dir="/models"
)
```

When FlashBoot is enabled, RunPod snapshots the worker state after the first boot. On subsequent requests, the snapshot is restored — the model is already in memory, zero loading time.
