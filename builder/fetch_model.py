"""Pre-download Swedish wav2vec2 alignment model at build time."""
import os
os.environ["HF_HOME"] = "/models"
os.environ["TRANSFORMERS_CACHE"] = "/models"

from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

MODEL_NAME = "KBLab/wav2vec2-large-voxrex-swedish"

print(f"Downloading {MODEL_NAME} ...")
processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME, cache_dir="/models")
model = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME, cache_dir="/models")
print("Alignment model downloaded and cached.")
