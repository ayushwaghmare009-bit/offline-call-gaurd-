# CallGuard: Sales Call Risk Checker

Flags risky promises in sales calls, such as "guaranteed returns".
Audio is processed on your own computer.

## Features
- Record a call, upload audio or paste a transcript
- English and Hindi phrase rules
- AI matching for sentences with a similar meaning
- Risk score out of 100 and a downloadable report

## Workflow

![Workflow](workflow.png)

## Tech stack
Python, Flask, faster-whisper, Sentence Transformers, HTML, CSS, JavaScript

## Setup (Windows)
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    python download_models.py
    python app.py

Then open http://127.0.0.1:5001

## Limitations
- A prototype, not a legal or compliance check.
- It can miss risky statements and raise false alarms.
- Record calls only with the consent of the people on them.
