"""Load raw audio or cached waveform tensors used in the GiantSteps notebook."""
import warnings
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset
from tqdm.auto import tqdm


def load_audio(path, pt_default_sample_rate=24000, source="mtg"):
    if path.suffix.lower() == ".pt":
        # Load only tensors and safe primitive metadata; never execute arbitrary pickles.
        sample = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(sample, dict):
            wave = sample.get("waveform") if source == "external" else sample.get("audio")
            if wave is None:
                wave = sample.get("audio") if source == "external" else sample.get("waveform")
            sr = sample.get("sr")
            if sr is None:
                sr = sample.get("sample_rate")
        else:
            wave, sr = sample, None
        if sr is None:
            if source == "external":
                raise ValueError("External test PT is missing its sample rate (sr).")
            sr = pt_default_sample_rate
            warnings.warn(f"{path.name}: no sample rate; using configured {sr} Hz.")
        if not torch.is_tensor(wave):
            raise ValueError("PT file must provide a waveform tensor (audio or waveform).")
        if not wave.is_floating_point():
            if wave.dtype == torch.uint8:
                wave = (wave.float() - 128.0) / 128.0
            else:
                info = torch.iinfo(wave.dtype)
                wave = wave.float() / max(abs(info.min), info.max)
        else:
            wave = wave.float()
        if wave.ndim == 2:
            if wave.shape[0] > 8 and wave.shape[1] <= 8:
                wave = wave.t()
            if wave.shape[0] > 8:
                raise ValueError("Expected waveform shape [channels, samples].")
            wave = wave.mean(dim=0)
        elif wave.ndim != 1:
            raise ValueError("Expected 1D or 2D waveform tensor.")
    else:
        # SoundFile supports WAV/FLAC and MP3 in recent libsndfile builds.
        # TorchAudio can fall back to another decoder for formats such as M4A.
        try:
            samples, sr = sf.read(str(path), dtype="float32", always_2d=True)
            wave = torch.from_numpy(samples).mean(dim=1)
        except (OSError, RuntimeError, ValueError):
            wave, sr = torchaudio.load(str(path))
            wave = wave.float().mean(dim=0)
    sr = int(sr)
    if sr <= 0 or wave.numel() == 0 or not torch.isfinite(wave).all():
        raise ValueError("Empty, non-finite, or invalid-rate audio.")
    return wave, sr


def validate_audio(tracks, skip_unreadable=True, pt_default_sample_rate=24000,
                   segment_seconds=10.0, max_track_seconds=None):
    valid, invalid = [], []
    for track in tqdm(tracks, desc="Checking audio"):
        try:
            wave, sr = load_audio(track.path, pt_default_sample_rate, track.source)
            duration = wave.numel() / sr
            if max_track_seconds is not None:
                duration = min(duration, float(max_track_seconds))
            if duration < float(segment_seconds) / 2:
                raise ValueError("No usable clip: track shorter than half a segment")
            del wave
            valid.append(track)
        except Exception as exc:
            if not skip_unreadable:
                raise RuntimeError(f"Cannot load {track.track_id}: {exc}") from exc
            invalid.append({"track": track.track_id, "reason": str(exc)})
            warnings.warn(f"Excluding {track.track_id}: {exc}")
    return valid, invalid


def segment_audio(waveform, segment_samples):
    """Non-overlapping windows; discard any clip shorter than half a window."""
    if waveform.numel() == 0:
        raise ValueError("Empty waveform")
    frames = []
    for start in range(0, waveform.numel(), segment_samples):
        part = waveform[start:start + segment_samples]
        if part.numel() < segment_samples:
            if part.numel() < segment_samples / 2:
                break
            part = torch.nn.functional.pad(part, (0, segment_samples - part.numel()))
        frames.append(part)
    if not frames:
        raise ValueError("No usable clips extracted from track")
    return torch.stack(frames).unsqueeze(1)


class GiantStepsDataset(Dataset):
    def __init__(self, tracks, sample_rate=24000, segment_seconds=10.0,
                 max_track_seconds=None, pt_default_sample_rate=24000):
        self.tracks = list(tracks)
        self.sample_rate = int(sample_rate)
        self.segment_samples = round(self.sample_rate * float(segment_seconds))
        self.max_track_samples = (None if max_track_seconds is None else
                                  round(self.sample_rate * float(max_track_seconds)))
        self.pt_default_sample_rate = int(pt_default_sample_rate)
        if min(self.sample_rate, self.segment_samples, self.pt_default_sample_rate) <= 0:
            raise ValueError("Sample rate and segment duration must be positive.")
        if self.max_track_samples is not None and self.max_track_samples <= 0:
            raise ValueError("max_track_seconds must be positive or null.")
        self.resamplers = {}

    def __len__(self):
        return len(self.tracks)

    def __getitem__(self, index):
        item = self.tracks[index]
        wave, sr = load_audio(item.path, self.pt_default_sample_rate, item.source)
        if sr != self.sample_rate:
            if sr not in self.resamplers:
                self.resamplers[sr] = torchaudio.transforms.Resample(sr, self.sample_rate)
            wave = self.resamplers[sr](wave)
        if self.max_track_samples is not None:
            wave = wave[:self.max_track_samples]
        return {"audio": segment_audio(wave, self.segment_samples),
                "label": item.label, "track": item.track_id}


def collate_tracks(items):
    return {"audio": torch.cat([item["audio"] for item in items], dim=0),
            "lengths": [item["audio"].shape[0] for item in items],
            "labels": torch.tensor([item["label"] for item in items], dtype=torch.long),
            "tracks": [item["track"] for item in items]}
