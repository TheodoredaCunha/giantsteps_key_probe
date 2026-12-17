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


def relationship(reference, estimate, allow_descending_fifths=False):
    """Use the notebook's mir_eval weighted score and expose its relation."""
    from mir_eval.key import weighted_score

    ref, est = int(reference), int(estimate)
    if not (0 <= ref < len(KEYS) and 0 <= est < len(KEYS)):
        raise ValueError("Key indices must be in [0, 23].")
    # Explicit flag prevents library-version defaults changing the protocol.
    score = float(weighted_score(KEYS[ref].lower(), KEYS[est].lower(),
                                 allow_descending_fifths=allow_descending_fifths))
    relation = {1.0: "correct", 0.5: "fifth", 0.3: "relative",
                0.2: "parallel", 0.0: "other"}[score]
    return relation, score


def weighted_accuracy(references, estimates, allow_descending_fifths=False):
    if len(references) != len(estimates) or not len(references):
        raise ValueError("Expected nonempty, aligned key sequences.")
    return float(np.mean([relationship(r, e, allow_descending_fifths)[1]
                          for r, e in zip(references, estimates)]))
