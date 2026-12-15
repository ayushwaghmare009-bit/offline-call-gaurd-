"""Turns call audio into text using Whisper, fully offline."""
from pathlib import Path

from faster_whisper import WhisperModel

MODEL_DIR = Path(__file__).parent / "models" / "whisper"
SENTENCE_END = (".", "?", "!", "\u0964")


class Transcriber:
    def __init__(self):
        if not MODEL_DIR.exists():
            raise FileNotFoundError("Models not found. Run: python download_models.py")
        self.model = WhisperModel(str(MODEL_DIR), device="cpu", compute_type="int8")

    def transcribe(self, path, language=None):
        """Return a list of (start_seconds, sentence)."""
        segments, _ = self.model.transcribe(path, language=language, vad_filter=True)
        result, start, text = [], None, ""
        for segment in segments:
            if start is None:
                start = segment.start
            text = (text + " " + segment.text.strip()).strip()
            # Join pieces so "returns are not / guaranteed" stays together.
            if text.endswith(SENTENCE_END) or len(text) > 200:
                result.append((start, text))
                start, text = None, ""
        if text:
            result.append((start, text))
        return result