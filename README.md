# MusicConRec — GiantSteps MTG Key Probing

A standalone companion to the NSynth pitch/instrument and GTZAN genre
evaluation projects. This version probes the information about musical
key in frozen MusicConRec embeddings.

## Project

```text
giantsteps_key_probe/
├── dataset/
├── training_results/
├── src/
│   ├── dataset.py           # Waveform tensors or raw audio, clips, resampling
│   ├── keys.py              # Key normalization, canonical IDs, musical scores
│   ├── splits.py            # MTG partitions + independent GiantSteps test
│   ├── models.py            # MusicConRec + KeyProbe
│   ├── features.py          # Segment extraction, pooling, caching
│   ├── train.py             # Validation-selected training
│   ├── reporting.py         # Key accuracy, musical scores and plots
│   └── main.py
├── tests/
├── config.yaml
├── train.py
└── requirements.txt
```

## 1. Dataset

This supports the same waveform tensor files used in
`key_probe_pipeline_fixed_2.ipynb`. Place your MTG data in:

```text
dataset/
├── audio_pt/
│   ├── <track_id>.pt
│   └── ...
└── key/
    ├── <track_id>.key
    └── ...
```

The tensor may be a tensor directly, or a dictionary containing `audio`
(or `waveform`) and `sr` (or `sample_rate`). Missing sample rates use the
explicitly configurable 24 kHz fallback, with a warning. Only trusted,
weights-only-compatible PT files are accepted. For raw audio you can
instead provide `dataset/audio/` with .key annotations in `dataset/key/`
or `dataset/annotations/key/`. File matching ignores recognized extensions
and .LOFI/.HIFI suffixes. If another wrapper directory is used, change
`dataset.root`, `mtg_audio`, and `mtg_keys` in config.yaml.
Raw WAV/FLAC/MP3 support depends on your machine's installed audio decoders;
convert unsupported encodings to WAV if necessary.

### Labels

24 fixed classes: C major through B major, followed by C minor through B
minor in chromatic order. Enharmonic spellings (e.g. Db/C#), case and explicit
major/minor abbreviations are normalized consistently across all splits.
Tab-separated annotation metadata is ignored. Ambiguous multiple keys,
unknown modes and missing labels are excluded and logged, not assigned
arbitrary labels. Duplicate recording IDs are excluded after the first
valid file; use one audio file per original track. All 24 output neurons
are retained even if a rare class is absent from training.

## 2. Setup

From the extracted folder (Vast.ai/Linux):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell: use `python -m venv .venv` and
`.venv\Scripts\Activate.ps1`. Install matching CUDA-enabled PyTorch and
TorchAudio builds if needed (https://pytorch.org/get-started/locally/).
CUDA is selected automatically when available. If accessing a private
Hugging Face repository, use `hf auth login` or set `HF_TOKEN`, never
store the token in config.yaml. Only enable `trust_remote_code` for a
repository you trust. Remote MusicConRec output names are configurable.

## 3. Run probes

```bash
# 128-D without chord-beat
python3 train.py --variant without_chord_beat --probe audio

# 128-D with chord-beat
python3 train.py --variant with_chord_beat --probe audio

# 256-D with chord-beat, audio + projected embeddings
python3 train.py --variant with_chord_beat --probe audio_projected

# Train and compare all three on exactly the same splits
python3 train.py --variant both --probe both

# Fast smoke run (still embeds the configured dataset)
python3 train.py --variant without_chord_beat --probe audio --epochs 1
```

`--variant both --probe both` intentionally trains the audio-only probe
for the reconstruction-only checkpoint, since it may not expose a
projected embedding. If your checkpoint actually returns a projected
embedding, explicitly request `--variant without_chord_beat --probe audio_projected`.

The checkpoint paths are `without_chord_beat/reconstruction_best` and
`with_chord_beat/stage2_best` in `theodoredc/MusicConRec`. The extractor
checks that `audio_embedding` and (when requested) `projected_embedding`
have shape [batch, 128]. Change the configurable projected output key if
your custom model uses a different name.

## 4. Evaluation protocols

**Default: MTG holdout.** Deterministic class-stratified track-level
70% train, 15% validation, 15% test (approximate after class-wise rounding).
Classes with only one song are retained for training; two-song classes
allocate a train and validation song. Classes with at least three
songs are represented in all three sets. Tracks, not individual clips,
are assigned to splits. This is not an artist-disjoint split.

**Independent test (notebook-compatible):** Supply GiantSteps Key separately
from MTG. It may be the notebook's `GiantstepsKey/*.pt` files, containing
`waveform`, `sr`, `key`, optionally `track_id`. Alternatively use
original audio with .key files. Default path:

```text
dataset/
├── audio_pt/           # MTG train/validation
├── key/
└── giantsteps_key/     # Independent test, PT or audio + annotations/key
```

```bash
python3 train.py --variant both --probe both --split external
```

MTG is split approximately 80/20 into train and validation. The external
dataset is used exclusively for testing; matching recording IDs or identical
file paths are excluded from MTG. This check does not detect differently
named copies or artist overlap. All compared variants use the exact same
split manifest.

**No test-set model selection.** The original notebook used its test
loader inside a learning-rate loop. This project fixes that: each probe's
best epoch is chosen by validation weighted key score, then raw validation
accuracy, then validation loss. The test split is evaluated once per selected
probe. Tune the learning rate using validation only; the default 0.001 is
the same starting value as the earlier NSynth/GTZAN projects, not a selected
test-set hyperparameter. Use a fixed split and identical probe hyperparameters
for fair comparisons.

## 5. Representation

The entire available track is resampled to mono 24 kHz and cut into
non-overlapping 10-second segments, following the notebook. Segments
are encoded with the frozen MusicConRec model. The audio embeddings
(and projected embeddings, when needed) are averaged separately across the
track. A partial tail of at least half a clip is zero-padded, shorter tails
are dropped; a very short track is padded into a single clip.

Each track gets a single 128-D or concatenated 256-D vector. The standardizer,
enabled by default, is fit **only on training vectors** per probe (zero
variance dimensions use scale 1) and applied to validation and test.
The mean and scale are saved in the classifier checkpoint. Disable
`probe.standardize` for comparison with the non-standardized NSynth/GTZAN runs.

Default MLP: Linear(128 or 256, 512) → ReLU → Dropout(0.2) → Linear(512, 24).
Adam, cross entropy, LR 0.001, weight decay 0.0001, 100 epochs. Probe
batch size 32. The clip batch size is independently configurable (16).
Reduce `dataset.batch_size`, `dataset.track_batch_size`, or
`dataset.num_workers` on CUDA/shared-memory errors.

Raw pooled embeddings are cached under training_results/feature_cache.
The cache key includes sample-rate fallback, audio file size/mtime, track
labels, clip settings, checkpoint variant/revision and embedding keys.
Use --no-cache after replacing weights or audio in place, and pin
`model.revision` for reproducibility.

## 6. Results, separated by checkpoint variant

```text
training_results/
├── feature_cache/
├── without_chord_beat/
│   └── <timestamp>/
│       ├── config.yaml
│       ├── split_manifest.csv
│       ├── excluded_tracks.json
│       ├── summary.csv
│       ├── summary.json
│       └── audio/
├── with_chord_beat/
│   └── <timestamp>/
│       ├── config.yaml
│       ├── split_manifest.csv
│       ├── excluded_tracks.json
│       ├── summary.csv
│       ├── summary.json
│       ├── audio/
│       └── audio_projected/
└── comparisons/           # Only for --variant both
    └── <timestamp>/
        ├── split_manifest.csv
        ├── config.yaml
        ├── excluded_tracks.json
        ├── summary.csv
        └── summary.json
```

Each probe folder saves training_curves.png, confusion_matrix.png (24×24
key names), confusion_matrix.csv, history.csv / history.json, metrics.txt /
metrics.json, predictions.csv, probe_best.pt. The graph shows training and
validation loss/accuracy, plus validation weighted key score. The individual
prediction CSV records reference key, predicted key, relationship and score.

### Musical evaluation

- Exact key accuracy (tonic and mode both correct), tonic accuracy,
  major/minor mode accuracy, macro and weighted F1.
- Music-theoretic weighted key score, following MIREX/mir_eval conventions:
  exact 1.0; same-mode perfect fifth 0.5; relative major/minor 0.3;
  parallel major/minor 0.2; other 0.0. The score is a mean over test tracks,
  distinct from class-frequency-weighted F1. Both ascending and descending
  fifths count by default (symmetric MIREX convention).
  Set `metrics.allow_descending_fifths: false` to reproduce the earlier
  notebook's historical ascending-only convention.
- Key-relation counts and per-key classification metrics.
- The comparison summary includes exact and weighted test key scores for
  all experiments, using the same partition and scoring convention.

### Reload a probe

```python
import torch
from src.models import KeyProbe

saved = torch.load("path/to/probe_best.pt",
                   map_location="cpu", weights_only=True)
meta = saved["metadata"]
probe = KeyProbe(meta["input_dim"], meta["hidden_dim"],
                 meta["num_classes"], meta["dropout"])
probe.load_state_dict(saved["probe_state_dict"])
probe.eval()
# x = pooled embedding using the original checkpoint and preprocessing
scaler = saved["feature_standardizer"]
if scaler is not None:
    x = (x - scaler["mean"]) / scaler["scale"]
with torch.no_grad():
    predicted_key = meta["class_names"][probe(x).argmax(dim=1).item()]
```

## Sources

- GiantSteps Key data (independent test): https://github.com/GiantSteps/giantsteps-key-dataset
- Key evaluation conventions: https://mir-eval.readthedocs.io/en/latest/api/key.html
- Local project design: your key_probe_pipeline_fixed_2.ipynb and prior
  MusicConRec GTZAN project.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

Includes key parsing, musical score, track partition and reporting tests,
plus a synthetic waveform/embedding/training smoke test that requires
PyTorch and audio dependencies. The actual MTG audio, external test set
and MusicConRec model weights are not included.
