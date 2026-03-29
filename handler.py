"""
RunPod Serverless Handler — WhisperX Forced Alignment
Takes assembled transcript segments + full audio and returns precise word-level timestamps
using KBLab/wav2vec2-large-voxrex-swedish.
Optimized for FlashBoot: alignment model loaded at module level.
"""

import os
import time
import requests
import torch
import whisperx
import runpod

# ── Alignment model loading (module level for FlashBoot snapshot) ────────────
print(f"[{time.strftime('%H:%M:%S')}] Loading WhisperX alignment model (wav2vec2-large-voxrex-swedish)...")
model_a, metadata = whisperx.load_align_model(
    language_code="sv",
    device="cuda",
    model_name="KBLab/wav2vec2-large-voxrex-swedish",
    model_dir="/models",
)
print(f"[{time.strftime('%H:%M:%S')}] Worker ready - WhisperX alignment model loaded")


def handler(job):
    job_input = job["input"]
    audio_url = job_input["audio_url"]
    segments = job_input["segments"]
    tmp_path = f"/tmp/align_{int(time.time())}.wav"

    try:
        # Download full audio
        print(f"[{time.strftime('%H:%M:%S')}] Downloading audio: {audio_url}")
        resp = requests.get(audio_url, timeout=300)
        resp.raise_for_status()
        with open(tmp_path, "wb") as f:
            f.write(resp.content)
        print(f"[{time.strftime('%H:%M:%S')}] Downloaded ({len(resp.content)} bytes)")

        # Load audio for WhisperX
        print(f"[{time.strftime('%H:%M:%S')}] Loading audio waveform...")
        audio = whisperx.load_audio(tmp_path)

        # Run forced alignment
        print(f"[{time.strftime('%H:%M:%S')}] Aligning {len(segments)} segments...")
        result = whisperx.align(
            segments,
            model_a,
            metadata,
            audio,
            device="cuda",
            return_char_alignments=False,
        )

        # Extract aligned segments and words
        aligned_segments = []
        all_words = []

        for seg in result.get("segments", []):
            seg_words = []
            for w in seg.get("words", []):
                word_entry = {
                    "word": w.get("word", ""),
                    "start": round(w.get("start", 0), 3),
                    "end": round(w.get("end", 0), 3),
                    "score": round(w.get("score", 0), 3),
                }
                seg_words.append(word_entry)
                all_words.append(word_entry)

            aligned_segments.append({
                "text": seg.get("text", ""),
                "start": round(seg.get("start", 0), 3),
                "end": round(seg.get("end", 0), 3),
                "words": seg_words,
            })

        print(f"[{time.strftime('%H:%M:%S')}] Alignment complete — {len(aligned_segments)} segments, {len(all_words)} words")

        return {
            "segments": aligned_segments,
            "words": all_words,
        }

    except Exception as e:
        print(f"[{time.strftime('%H:%M:%S')}] ERROR — {e}")
        return {"error": str(e)}

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


runpod.serverless.start({"handler": handler})
