"""
RunPod Serverless — WhisperX Forced Alignment
Alignment model loaded at module level for FlashBoot cold-start snapshot.
"""
import os
import time
import runpod
from runpod.serverless.utils import download_files_from_urls, rp_cleanup
import whisperx

# ── Load alignment model at module level (FlashBoot snapshots this state) ────
_t = time.time()
print("[BOOT] Loading WhisperX alignment model (wav2vec2-large-voxrex-swedish)...")
model_a, metadata = whisperx.load_align_model(
    language_code="sv",
    device="cuda",
    model_name="KBLab/wav2vec2-large-voxrex-swedish",
    model_dir="/models",
)
print(f"[BOOT] Alignment model loaded in {time.time() - _t:.1f}s — worker ready")


def handler(job):
    t0 = time.time()
    job_input = job["input"]
    audio_url = job_input["audio_url"]
    segments = job_input["segments"]

    try:
        # Download full audio via RunPod's optimized downloader
        t1 = time.time()
        local_paths = download_files_from_urls(job["id"], [audio_url])
        audio_path = local_paths[0]
        print(f"[align] Downloaded in {time.time() - t1:.2f}s")

        # Load audio waveform
        t2 = time.time()
        audio = whisperx.load_audio(audio_path)
        print(f"[align] Audio loaded in {time.time() - t2:.2f}s ({len(segments)} segments to align)")

        # Run forced alignment
        t3 = time.time()
        result = whisperx.align(
            segments,
            model_a,
            metadata,
            audio,
            device="cuda",
            return_char_alignments=False,
        )
        print(f"[align] Aligned in {time.time() - t3:.2f}s")

        # Build response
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

        print(f"[align] Done — {len(aligned_segments)} segs, {len(all_words)} words, total {time.time() - t0:.2f}s")

        return {
            "segments": aligned_segments,
            "words": all_words,
        }

    except Exception as e:
        print(f"[align] ERROR: {e}")
        return {"error": str(e)}

    finally:
        rp_cleanup.clean(["input_objects"])


runpod.serverless.start({"handler": handler})
