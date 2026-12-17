"""Synthetic CPU smoke test: no real GiantSteps or remote model needed."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

HAS_DEPS = all(importlib.util.find_spec(p) is not None
               for p in ("torch", "torchaudio", "soundfile", "tqdm", "mir_eval"))


@unittest.skipUnless(HAS_DEPS, "Install PyTorch/audio dependencies to run synthetic training.")
class PipelineTest(unittest.TestCase):
    def test_pt_audio_pooling_and_both_probes(self):
        import torch
        import yaml
        from torch.utils.data import DataLoader
        from src.dataset import GiantStepsDataset, collate_tracks, load_audio, validate_audio
        from src.splits import Track
        from src.keys import KEYS
        from src.features import extract_split, build_features
        from src.train import train_probe

        class DummyEncoder(torch.nn.Module):
            def forward(self, audio):
                value = audio.mean(dim=2)
                vector = value.repeat(1, 128)
                return {"audio_embedding": vector, "projected_embedding": vector + .2}

        config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())
        config["probe"].update(epochs=1, batch_size=4, hidden_dim=16)
        config["dataset"]["batch_size"] = 2
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            parts, test_tracks = {}, []
            for split in ("train", "valid", "test"):
                folder = root/split
                folder.mkdir()
                tracks = []
                for label in range(6):
                    path = folder/f"{label}.pt"
                    waveform = torch.cat([torch.full((1,160),label*.01),
                                          torch.full((1,160),label*.01+.1)], dim=1)
                    torch.save({"waveform": waveform,"sr":8000,"key":KEYS[label]},path)
                    tracks.append(Track(path, f"{split}/{label}", label, f"{split}-{label}", "synthetic"))
                wave, rate = load_audio(tracks[0].path)
                self.assertEqual(rate,8000)
                self.assertEqual(wave.shape,(320,))
                valid, invalid = validate_audio(tracks, segment_seconds=.02)
                self.assertEqual(len(valid),6)
                self.assertEqual(invalid,[])
                ds = GiantStepsDataset(tracks, sample_rate=8000, segment_seconds=.02)
                self.assertEqual(ds[0]["audio"].shape,(2,1,160))
                loader = DataLoader(ds,batch_size=2,collate_fn=collate_tracks)
                kwargs = dict(backbone=DummyEncoder(),loader=loader,split=split,config=config,
                              device=cpu,cache_dir=root/"cache",subfolder="dummy",revision="v1",
                              need_projected=True)
                parts[split]=extract_split(**kwargs)
                cached, labels=extract_split(**kwargs)
                self.assertTrue(torch.allclose(cached["audio"][0],torch.full((128,),.05)))
                self.assertTrue(torch.equal(labels, parts[split][1]))
                if split=="test":
                    test_tracks=[t.track_id for t in tracks]
            for mode, dim in (("audio",128),("audio_projected",256)):
                splits={s:(build_features(e,mode),labels) for s,(e,labels) in parts.items()}
                self.assertEqual(splits["train"][0].shape,(6,dim))
                output=root/mode
                meta={"class_names":list(KEYS),"test_tracks":test_tracks,"task":"key"}
                metrics=train_probe(mode,splits,config,cpu,output,meta)
                self.assertEqual(metrics["input_dim"],dim)
                self.assertTrue(0<=metrics["test_weighted_key_accuracy"]<=1)
                saved=torch.load(output/"probe_best.pt",map_location="cpu",weights_only=True)
                self.assertEqual(saved["feature_standardizer"]["mean"].shape,(dim,))
                self.assertTrue((output/"predictions.csv").is_file())
