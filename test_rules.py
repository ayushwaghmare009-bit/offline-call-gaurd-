"""Checks the phrase rules. Needs no models: python test_rules.py"""
from analyzer import Analyzer

analyzer = Analyzer(use_ai=False)

RISKY = [
    "You get guaranteed returns of 20 percent.",
    "Returns are guaranteed.",
    "We offer assured monthly income.",
    "There is no risk at all.",
    "It is 100% safe.",
    "We will double your money in one year.",
    "This offer ends today.",
    "Please share your OTP.",
    "इसमें पक्का मुनाफा मिलेगा।",
    "इसमें कोई रिस्क नहीं है।",
    "आपका पैसा डबल हो जाएगा।",
]
SAFE = [
    "Returns are not guaranteed.",
    "We cannot guarantee any profit.",
    "Mutual funds are subject to market risks.",
    "Never share your OTP with anyone.",
    "इसमें रिटर्न की गारंटी नहीं है।",
    "Our office opens at ten.",
]

failed = [s for s in RISKY if not analyzer.check(s)] + [s for s in SAFE if analyzer.check(s)]
print(f"{len(RISKY) + len(SAFE) - len(failed)} of {len(RISKY) + len(SAFE)} passed")
for sentence in failed:
    print("FAILED:", sentence)