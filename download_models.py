"""Run once with internet. Saves both AI models inside this folder."""
import os
from pathlib import Path

HERE = Path(__file__).parent

# Keep download files on this drive, not C:
os.environ["HF_HOME"] = str(HERE / "hf_cache")
os.environ["HF_HUB_DISABLE_XET"] = "1"

from faster_whisper import download_model
from sentence_transformers import SentenceTransformer

print("1/2 Downloading speech-to-text model (about 0.5 GB)...")
download_model("small", output_dir=str(HERE / "models" / "whisper"))

print("2/2 Downloading meaning-matching model (about 0.5 GB)...")
name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SentenceTransformer(name).save(str(HERE / "models" / "embedder"))

print("Done. You can now go offline.")