# GiantSteps MTG Key data

Default layout, corresponding to the existing key-probing notebook:

```text
dataset/
├── audio_pt/
│   ├── <track_id>.pt
│   └── ...
└── key/
    ├── <track_id>.key
    └── ...
```

A PT file may contain a waveform tensor directly or a dictionary with an
`audio` or `waveform` tensor and `sr` (or `sample_rate`). Trusted tensors
are loaded with PyTorch's weights-only reader. The configurable fallback
sample rate is used, with a warning, if the file has no rate metadata.
The corresponding .key text file should contain a single major or minor
key, e.g. `C# minor`, optionally followed by tab-separated metadata.

Original WAV/MP3 audio is also supported in `audio/`, with .key annotations
in `key/` or `annotations/key/`. Set paths in config.yaml if needed.

For the default notebook evaluation, add the independent GiantSteps Key (not MTG) test set:
```text
dataset/
└── giantsteps_key/
    ├── <track_id>.pt       # waveform, sr, key, optional track_id fields
    └── ...
```
Alternatively, original audio can be placed in giantsteps_key/audio/ with
annotations in giantsteps_key/annotations/key/. The external audio directory
is searched recursively. The notebook layout dataset/Giantsteps MTG/
(audio_pt/ and key/) plus dataset/GiantstepsKey/ is also detected.
Use --split mtg_holdout for the optional MTG-only test instead.
External PT keys and track IDs come from embedded metadata; MTG keys
come from matching .key sidecars. Valid PT sample-rate metadata is
required for independent PT test files.

No audio, labels or checkpoints are included.
