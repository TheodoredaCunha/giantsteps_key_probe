"""Canonical keys and MIREX-style musical relationship scores."""
import re
import numpy as np

TONICS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
KEYS = tuple(f"{tonic} {mode}" for mode in ("major", "minor") for tonic in TONICS)
NATURALS = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}


def normalize_key(raw):
    """Return canonical key (sharps); reject ambiguous and non-major/minor keys."""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    if not isinstance(raw, str):
        return None
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if len(lines) != 1:
        return None
    text = lines[0].split("\t", 1)[0].strip().lower()
    text = text.replace("♯", "#").replace("♭", "b").replace("^", "")
    text = text.replace("_", " ").replace(":", " ")
    match = re.fullmatch(r"([a-g])([#b]?)\s*(major|minor|maj|min)", text)
    if match is None:
        return None
    note, accidental, mode = match.groups()
    tonic = (NATURALS[note] + (1 if accidental == "#" else -1 if accidental == "b" else 0)) % 12
    return f"{TONICS[tonic]} {'major' if mode in ('maj', 'major') else 'minor'}"


def relationship(reference, estimate, allow_descending_fifths=True):
    """Return relation and score using fixed numeric classes (major, then minor)."""
    ref, est = int(reference), int(estimate)
    if not (0 <= ref < 24 and 0 <= est < 24):
        raise ValueError("Key indices must be in [0, 23].")
    rt, et = ref % 12, est % 12
    rm, em = ref // 12, est // 12
    interval = (et - rt) % 12
    if ref == est:
        return "correct", 1.0
    if rm == em and (interval == 7 or (allow_descending_fifths and interval == 5)):
        return "fifth", 0.5
    if rm != em and ((rm == 0 and interval == 9) or (rm == 1 and interval == 3)):
        return "relative", 0.3
    if rm != em and interval == 0:
        return "parallel", 0.2
    return "other", 0.0


def weighted_accuracy(references, estimates, allow_descending_fifths=True):
    if len(references) != len(estimates) or not len(references):
        raise ValueError("Expected nonempty, aligned key sequences.")
    return float(np.mean([relationship(r, e, allow_descending_fifths)[1]
                          for r, e in zip(references, estimates)]))
