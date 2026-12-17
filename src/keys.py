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

def normalize_external_key(raw):
    if not isinstance(raw, str):
        return None

    key = raw.lower().strip()
    key = (
        key.replace("^", "")
           .replace(":", " ")
           .replace("_", "")
    )

    parts = key.split()

    if not parts:
        return None

    tonic = parts[0]

    if "major" in parts:
        mode = "major"
    elif "minor" in parts:
        mode = "minor"
    else:
        return None

    return normalize_key(f"{tonic} {mode}")

def relationship(reference, estimate, allow_descending_fifths=False):
    from mir_eval.key import weighted_score

    ref, est = int(reference), int(estimate)

    if not (0 <= ref < len(KEYS) and 0 <= est < len(KEYS)):
        raise ValueError("Key indices must be in [0, 23].")

    ref_key = KEYS[ref].lower()
    est_key = KEYS[est].lower()

    # Handle descending fifths explicitly for version compatibility.
    same_mode = ref // 12 == est // 12
    descending_fifth = (est - ref) % 12 == 5

    if same_mode and descending_fifth:
        score = 0.5 if allow_descending_fifths else 0.0
    else:
        score = float(weighted_score(ref_key, est_key))

    relation = {
        1.0: "correct",
        0.5: "fifth",
        0.3: "relative",
        0.2: "parallel",
        0.0: "other",
    }[score]

    return relation, score

def weighted_accuracy(references, estimates, allow_descending_fifths=False):
    if len(references) != len(estimates) or not len(references):
        raise ValueError("Expected nonempty, aligned key sequences.")
    return float(np.mean([relationship(r, e, allow_descending_fifths)[1]
                          for r, e in zip(references, estimates)]))
