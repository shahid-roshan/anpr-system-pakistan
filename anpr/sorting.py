"""Plate format check, result sorting aur multi-frame voting.

Sorting ka usool: system shak wali reading ko Verified nahi kehta.
"""
from __future__ import annotations

import re
from collections import Counter

from .models import PlateReading, Status

# Pakistani aur aam international formats: 2-3 harf + 3-4 number,
# ya number + harf wale purane formats. Sakhti itni ke ghalat text
# Verified na ho, itni kam ke asal plate reject na ho.
_PLATE_PATTERNS = [
    re.compile(r"^[A-Z]{2,3}-?\d{3,4}$"),
    re.compile(r"^[A-Z]{1,3}-?\d{1,4}$"),
    re.compile(r"^\d{2,4}-?[A-Z]{2,3}$"),
]


def clean_plate_text(text: str) -> str:
    """OCR text saaf karo: sirf harf, number aur hyphen rakho."""
    text = (text or "").upper().strip()
    text = re.sub(r"[^A-Z0-9\- ]", "", text)
    text = re.sub(r"\s+", "-", text)
    return text.strip("-")


def extract_plate(text: str) -> str:
    """OCR text mein se plate number nikalo, sheher ka naam chhor do.
    Maslan 'ISLAMABAD-QN-868' -> 'QN-868'."""
    cleaned = clean_plate_text(text)
    match = re.search(r"([A-Z0-9]{2,3})-?(\d{3,4})", cleaned)
    if match:
        # OCR ki aam ghalti: harf wale hisse mein 0/O, 1/I ulajh jata hai
        letters = (match.group(1).replace("0", "O").replace("1", "I")
                   .replace("5", "S").replace("8", "B"))
        digits = match.group(2).replace("O", "0").replace("I", "1")
        if letters.isalpha():
            return f"{letters}-{digits}"
    match = re.search(r"\d{2,4}-?[A-Z]{2,3}", cleaned)
    return match.group(0) if match else cleaned


def is_valid_plate_format(text: str) -> bool:
    text = clean_plate_text(text)
    return any(p.match(text) for p in _PLATE_PATTERNS)


def classify(text: str, confidence: float,
             verified_conf: float = 0.85, review_conf: float = 0.50) -> Status:
    text = clean_plate_text(text)
    if not text or confidence < review_conf:
        return Status.NO_READ
    if confidence >= verified_conf and is_valid_plate_format(text):
        return Status.VERIFIED
    return Status.MANUAL_REVIEW


def vote(readings: list[PlateReading]) -> PlateReading:
    """Kai frames ki readings mein se best chuno.

    Jo text sab se zyada baar aaya wahi jeet-ta hai; barabari par
    zyada confidence wala. Confidence us text ki average hoti hai.
    """
    usable = [r for r in readings if clean_plate_text(r.text)]
    if not usable:
        return PlateReading("", 0.0)
    counts = Counter(clean_plate_text(r.text) for r in usable)
    best_text = max(counts, key=lambda t: (counts[t],
                     max(r.confidence for r in usable if clean_plate_text(r.text) == t)))
    same = [r.confidence for r in usable if clean_plate_text(r.text) == best_text]
    return PlateReading(best_text, sum(same) / len(same))
