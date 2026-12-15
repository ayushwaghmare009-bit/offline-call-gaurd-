"""CallGuard web app. Open http://127.0.0.1:5001"""
import os
import tempfile

from flask import Flask, jsonify, render_template, request

from analyzer import Analyzer, split_sentences
from transcriber import Transcriber

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB
print("Loading models, please wait...")
analyzer = Analyzer()
transcriber = Transcriber()


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/analyze-text")
def analyze_text():
    data = request.get_json(silent=True) or {}
    sentences = split_sentences(str(data.get("text", ""))[:20000])
    if not sentences:
        return jsonify(error="Please enter a transcript."), 400
    return jsonify(analyzer.analyze([(None, s) for s in sentences]))


@app.post("/analyze-audio")
def analyze_audio():
    audio = request.files.get("audio")
    if not audio:
        return jsonify(error="Please choose or record an audio file."), 400
    language = request.form.get("language") or None
    if language not in (None, "en", "hi"):
        return jsonify(error="Unknown language."), 400

    handle, path = tempfile.mkstemp(suffix=".audio")
    os.close(handle)
    try:
        audio.save(path)
        segments = transcriber.transcribe(path, language)
    except Exception as err:
        app.logger.exception("Transcription failed")
        return jsonify(error=f"Could not read this audio: {err}"), 400
    finally:
        os.remove(path)  # recordings are not kept
    if not segments:
        return jsonify(error="No speech found in the audio."), 400
    return jsonify(analyzer.analyze(segments))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)