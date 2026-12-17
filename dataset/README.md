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

For independent testing (optional), add GiantSteps Key (not MTG):
```text
dataset/
└── giantsteps_key/
    ├── <track_id>.pt       # waveform, sr, key, optional track_id fields
    └── ...
```
Alternatively, original audio can be placed in giantsteps_key/audio/ with
annotations in giantsteps_key/annotations/key/. The external audio directory
is searched recursively. Use --split external to enable this protocol.

No audio, labels or checkpoints are included.
