"""Finds risky statements in a sales call transcript.

Two checks:
  1. Rules: known risky phrases (English and Hindi).
  2. AI: sentences that MEAN something close to a risky example.
"""
import re
from pathlib import Path

MODEL_DIR = Path(__file__).parent / "models" / "embedder"
THRESHOLD = 0.70  # raise for fewer false alarms, lower to catch more

CATEGORIES = {
    "Guaranteed returns": {
        "weight": 40,
        "advice": "Say clearly that returns are not guaranteed.",
        "patterns": [
            r"\b(guaranteed|assured)\s+(\w+\s+){0,3}(returns?|profits?|income)",
            r"\bfixed\s+(\w+\s+){0,2}(returns?|profits?)",
            r"\b(returns?|profits?)\s+(is|are)\s+(\w+\s+)?(guaranteed|assured|confirmed)",
            r"(गारंटी|गारंटीड|पक्का)\s*(\S+\s+){0,2}(रिटर्न|मुनाफा|मुनाफ़ा|फायदा)",
            r"(रिटर्न|मुनाफा|मुनाफ़ा|फायदा)\s*(\S+\s+){0,2}(गारंटी|गारंटीड|पक्का)",
        ],
        "examples": [
            "You will definitely earn a profit every month.",
            "I promise your money will grow by twenty percent.",
            "आपको हर महीने पक्की कमाई होगी।",
        ],
    },
    "No-risk claim": {
        "weight": 35,
        "advice": "Explain the real risks, including possible loss of money.",
        "patterns": [
            r"\b(no|zero)\s+risk\b", r"\brisk[\s-]*free\b", r"\b(100|hundred)\s*(%|percent)\s+safe\b",
            r"\b(cannot|can't|will never)\s+lose\b",
            r"(कोई|ज़ीरो|जीरो)\s*(भी\s+)?(रिस्क|जोखिम|खतरा)(\s+नहीं)?",
        ],
        "examples": [
            "There is absolutely no chance of losing your money.",
            "आपका पैसा पूरी तरह सुरक्षित है, नुकसान हो ही नहीं सकता।",
        ],
    },
    "Money doubling": {
        "weight": 35,
        "advice": "Do not promise that money will multiply.",
        "patterns": [
            r"\b(double|triple)\s+(your|the)\s+(money|investment|amount)",
            r"\b(money|investment|amount)\s+will\s+(double|triple)",
            r"(पैसा|पैसे|रकम)\s*(\S+\s+){0,2}(डबल|दोगुना|दुगना|दोगुने)",
        ],
        "examples": ["In one year you will get back twice what you put in."],
    },
    "Pressure tactic": {
        "weight": 15,
        "advice": "Give the customer time to read the documents and decide.",
        "patterns": [
            r"\b(only today|last chance|offer ends|limited (slots|seats|time)|invest (right )?now)\b",
            r"(सिर्फ आज|आखिरी मौका|आज ही|अभी निवेश)",
        ],
        "examples": ["If you do not pay today you will miss this forever."],
    },
    "Asks for secret details": {
        "weight": 50,
        "advice": "Never ask a customer for an OTP, PIN or password.",
        "patterns": [
            r"\b(share|tell|send|give)\s+(me\s+)?(your|the)\s+(\w+\s+)?(otp|pin|password|cvv)\b",
            r"(ओटीपी|पिन|पासवर्ड)\s*(\S+\s+){0,3}(बताइए|बताओ|बताइये|भेजिए|भेजो|दीजिए)",
        ],
        "examples": ["Read me the code that just came on your phone."],
    },
}

# Honest warnings must not be flagged.
SAFE_PATTERNS = [
    r"\b(not|no|never|cannot|can't|isn't|aren't|don't|doesn't)\b[^,.;?!]{0,30}\b(guarantee|assur)",
    r"\b(returns?|profits?)\b[^,.;?!]{0,30}\bnot\s+(guaranteed|assured|fixed)",
    r"\b(never|do not|don't)\s+(share|tell|send|give)\b",
    r"\bsubject to market risks?\b",
    r"गारंटी\s*(\S+\s+){0,2}नहीं",
    r"(ओटीपी|पिन|पासवर्ड)[^।.?!]*(मत|न बताएं|नहीं)",
]


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.?!\u0964])\s+|\n+", text) if s.strip()]


def is_safe(sentence):
    return any(re.search(p, sentence, re.IGNORECASE) for p in SAFE_PATTERNS)


class Analyzer:
    def __init__(self, use_ai=True):
        self.model = None
        if not use_ai:
            return
        if not MODEL_DIR.exists():
            raise FileNotFoundError("Models not found. Run: python download_models.py")
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(str(MODEL_DIR))
        self.labels, examples = [], []
        for name, category in CATEGORIES.items():
            for example in category["examples"]:
                self.labels.append(name)
                examples.append(example)
        self.examples = self.model.encode(examples, normalize_embeddings=True)

    def check(self, sentence):
        """Return a list of findings for one sentence."""
        if is_safe(sentence):
            return []
        found = {}
        for name, category in CATEGORIES.items():
            if any(re.search(p, sentence, re.IGNORECASE) for p in category["patterns"]):
                found[name] = "Matched a known phrase"
        if not found and self.model:
            vector = self.model.encode([sentence], normalize_embeddings=True)[0]
            scores = self.examples @ vector
            best = int(scores.argmax())
            if scores[best] >= THRESHOLD:
                found[self.labels[best]] = f"AI: similar meaning ({scores[best]:.0%})"
        return [
            {"category": name, "how": how, "advice": CATEGORIES[name]["advice"]}
            for name, how in found.items()
        ]

    def analyze(self, segments):
        """segments: list of (start_seconds or None, sentence)."""
        rows, seen = [], set()
        for start, sentence in segments:
            findings = self.check(sentence)
            seen.update(f["category"] for f in findings)
            rows.append({"time": start, "text": sentence, "findings": findings})
        score = min(100, sum(CATEGORIES[name]["weight"] for name in seen))
        level = "High" if score >= 50 else "Medium" if score >= 15 else "Low"
        return {"score": score, "level": level, "rows": rows}