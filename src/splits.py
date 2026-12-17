"""Discover MTG and optional independent GiantSteps Key tracks; split by recording."""
import csv
from dataclasses import dataclass
from pathlib import Path
from collections import Counter, defaultdict
import random
import pickle
import warnings

from sklearn.model_selection import train_test_split

from .keys import KEYS, normalize_key, normalize_external_key

SPLITS = ("train", "valid", "test")
AUDIO_EXTENSIONS = {".pt", ".wav", ".mp3", ".flac", ".ogg", ".au", ".m4a", ".aiff", ".aif"}


@dataclass(frozen=True)
class Track:
    path: Path
    track_id: str
    label: int
    recording_id: str
    source: str


def canonical_id(name):
    name = Path(str(name)).name.lower()
    while Path(name).suffix in (AUDIO_EXTENSIONS | {".key", ".lofi", ".hifi"}):
        name = Path(name).stem
    return name


def resolve_dataset_dirs(root, settings):
    """Preserve explicit paths; recognize the notebook's two folder layouts."""
    root = Path(root)
    audio = root / settings["mtg_audio"]
    keys = root / settings["mtg_keys"]
    test_audio = root / settings["external_audio"]
    test_keys = root / settings["external_keys"]
    if not audio.is_dir() and settings["mtg_audio"] == "audio_pt":
        parents = [root, root / "Giantsteps MTG", root / "GiantSteps MTG",
                   root / "giantsteps_mtg", root / "giantsteps-mtg-key-dataset"]
        candidates = [folder / name for folder in parents for name in ("audio_pt", "audio")]
        audio = next((path for path in candidates if path.is_dir()), audio)
    if not keys.is_dir() and settings["mtg_keys"] == "key":
        candidates = [audio.parent / "key", audio.parent / "annotations" / "key",
                      root / "annotations" / "key"]
        keys = next((path for path in candidates if path.is_dir()), keys)
    if not test_audio.is_dir() and settings["external_audio"] == "giantsteps_key":
        candidates = [root / "GiantstepsKey", root / "GiantStepsKey", root / "GiantSteps Key",
                      root / "giantsteps-key-dataset"]
        test_audio = next((path for path in candidates if path.is_dir()), test_audio)
    if not test_keys.is_dir() and settings["external_keys"] == "giantsteps_key/annotations/key":
        candidates = [test_audio / "annotations" / "key", test_audio / "key",
                      test_audio.parent / "annotations" / "key"]
        test_keys = next((path for path in candidates if path.is_dir()), test_keys)
    return audio, keys, test_audio, test_keys


def discover_tracks(audio_dir, key_dir, source):
    audio_dir, key_dir = Path(audio_dir), Path(key_dir) if key_dir else None
    if not audio_dir.is_dir():
        raise FileNotFoundError(f"Missing {source} audio folder: {audio_dir}. See dataset/README.md.")
    files = sorted(p for p in audio_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS)
    if not files:
        raise ValueError(f"No supported audio files in {audio_dir}")
    # The notebook loads .pt waveform files. Keep raw audio as a fallback.
    pt_files = [p for p in files if p.suffix.lower() == ".pt"]
    ignored = [p for p in files if p.suffix.lower() != ".pt"] if pt_files else []
    files = pt_files or files
    if source == "mtg" and (key_dir is None or not key_dir.is_dir()):
        raise FileNotFoundError(f"Missing MTG key annotation folder: {key_dir}")
    annotation_index = defaultdict(list)
    if key_dir and key_dir.is_dir():
        for path in sorted(key_dir.rglob("*.key")):
            annotation_index[canonical_id(path.name)].append(path)
    tracks, seen = [], set()
    excluded = [{"track": str(p.relative_to(audio_dir)), "source": source,
                 "reason": "Raw audio ignored because waveform PT files are present"}
                for p in ignored]
    for path in files:
        identity = canonical_id(path.name)
        raw_key = None
        candidates = annotation_index[identity]
        try:
            if source == "external" and path.suffix.lower() == ".pt":
                # In the notebook, the test tensor itself carries the ground truth.
                import torch
                sample = torch.load(path, map_location="cpu", weights_only=True)
                if not isinstance(sample, dict):
                    raise ValueError("External PT must contain waveform, sr, key and optional track_id")
                raw_key = sample.get("key")
                if sample.get("track_id") is not None:
                    identity = canonical_id(sample["track_id"])
                del sample
            else:
                # MTG: match <filename>.key first, then normalized ID for raw audio.
                exact = [candidate for candidate in candidates
                         if candidate.name.lower() == f"{path.stem.lower()}.key"]
                matches = exact or candidates
                if len(matches) > 1:
                    raise ValueError("Multiple matching .key annotations")
                if matches:
                    raw_key = matches[0].read_text(encoding="utf-8-sig")
                else:
                    raise ValueError("Missing corresponding .key annotation")
            if source == "external":
                key = normalize_external_key(raw_key)
            else:
                key = normalize_key(raw_key)
            if key is None:
                raise ValueError("Missing, ambiguous, or unsupported key label")
            if identity in seen:
                raise ValueError(f"Duplicate recording ID {identity}; keep only one audio format per recording")
            seen.add(identity)
            tracks.append(Track(path.resolve(), f"{source}/{identity}", KEYS.index(key), identity, source))
        except (OSError, UnicodeError, ValueError, RuntimeError, pickle.UnpicklingError) as exc:
            excluded.append({"track": str(path.relative_to(audio_dir)), "source": source,
                             "raw_key": str(raw_key), "reason": str(exc)})
    if not tracks:
        raise ValueError(f"No labeled {source} tracks. Check the audio and annotation paths.")
    return tracks, excluded


def _split_classes(tracks, valid_fraction, test_fraction, seed):
    """Class-stratified allocation, preserving at least one training song per class."""
    if not (valid_fraction > 0 and test_fraction >= 0 and valid_fraction + test_fraction < 1):
        raise ValueError("Invalid split fractions.")
    groups = defaultdict(list)
    for track in tracks:
        groups[track.label].append(track)
    rng = random.Random(seed)
    result = {split: [] for split in SPLITS}
    for label, records in sorted(groups.items()):
        records = sorted(records, key=lambda t: t.track_id)
        rng.shuffle(records)
        n = len(records)
        n_test = max(1, round(n * test_fraction)) if test_fraction > 0 and n >= 3 else 0
        n_valid = max(1, round(n * valid_fraction)) if n >= 2 else 0
        while n_valid + n_test >= n:
            if n_valid > 1:
                n_valid -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                n_test = 0
        result["test"].extend(records[:n_test])
        result["valid"].extend(records[n_test:n_test+n_valid])
        result["train"].extend(records[n_test+n_valid:])
    return result


def partition_tracks(mtg, external, settings, seed):
    mode = settings["split_mode"]
    omitted = []
    if mode == "external":
        if not external:
            raise ValueError("External split requires the independent GiantSteps Key test set.")
        # Exclude matching recording IDs from MTG, retaining the external test set.
        test_ids = {t.recording_id for t in external}
        test_paths = {t.path for t in external}
        overlapping = [t for t in mtg if t.recording_id in test_ids or t.path in test_paths]
        omitted = [{"track": t.track_id, "reason": "Recording also present in external test"}
                   for t in overlapping]
        mtg = [t for t in mtg if t not in overlapping]
        # Notebook: remove classes with fewer than two tracks, then sklearn
        # train_test_split(test_size=0.2, random_state=42, stratify=y).
        counts = Counter(t.label for t in mtg)
        rare = [t for t in mtg if counts[t.label] < 2]
        omitted.extend({"track": t.track_id, "reason": "MTG key has fewer than two tracks"}
                       for t in rare)
        mtg = sorted((t for t in mtg if counts[t.label] >= 2),
                     key=lambda t: t.track_id)
        if not mtg:
            raise ValueError("No MTG tracks remain after rare-class filtering.")
        # Stratify on normalized key strings, equivalent to the notebook's
        # alphabetical LabelEncoder, while retaining the project's fixed 24 IDs.
        train, valid = train_test_split(
            mtg, test_size=float(settings["external_valid_fraction"]),
            random_state=int(seed), stratify=[KEYS[t.label].lower() for t in mtg],
        )
        parts = {"train": train, "valid": valid, "test": external}
    elif mode == "mtg_holdout":
        fractions = [float(settings[k]) for k in ("train_fraction", "valid_fraction", "test_fraction")]
        if min(fractions) <= 0 or abs(sum(fractions)-1) > 1e-8:
            raise ValueError("MTG fractions must be positive and sum to 1.")
        parts = _split_classes(mtg, fractions[1], fractions[2], seed)
    else:
        raise ValueError(f"Unknown split: {mode}")
    for split in SPLITS:
        parts[split] = sorted(parts[split], key=lambda t: t.track_id)
        if not parts[split]:
            raise ValueError(f"Empty {split} split; check your dataset size/labels.")
    all_ids = [t.recording_id for rows in parts.values() for t in rows]
    all_paths = [t.path for rows in parts.values() for t in rows]
    if len(set(all_ids)) != len(all_ids) or len(set(all_paths)) != len(all_paths):
        raise ValueError("Duplicated recording across splits")
    missing = sorted(set(range(24)) - {t.label for t in parts["train"]})
    if missing:
        warnings.warn("Keys absent from training: " + ", ".join(KEYS[i] for i in missing))
    return parts, omitted


def save_manifest(path, partitions):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["track", "split", "key", "label", "source", "audio_path"])
        for split in SPLITS:
            for t in partitions[split]:
                writer.writerow([t.track_id, split, KEYS[t.label], t.label, t.source, str(t.path)])
