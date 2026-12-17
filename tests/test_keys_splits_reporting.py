import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from src.keys import KEYS, normalize_key, relationship, weighted_accuracy
from src.splits import discover_tracks, partition_tracks, save_manifest, Track
from src.reporting import save_results
from src.main import prepare_run_dir, save_summary, select_modes


class KeysTest(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(len(KEYS), 24)
        self.assertEqual(normalize_key(" Db:MINOR\t0.8 "), "C# minor")
        self.assertEqual(normalize_key("Cb major"), "B major")
        self.assertEqual(normalize_key("E♯_major"), "F major")
        self.assertEqual(normalize_key("a^ minor"), "A minor")
        for value in ("-", "F minor / G# major", "C dorian", "", None, "C major\nD major"):
            self.assertIsNone(normalize_key(value))
        self.assertEqual(len(set(KEYS)), 24)

    def test_weighted_key_relationships(self):
        c = KEYS.index("C major")
        for name, relation, score in (("C major", "correct", 1.0),
                                      ("G major", "fifth", 0.5),
                                      ("F major", "fifth", 0.5),
                                      ("A minor", "relative", 0.3),
                                      ("C minor", "parallel", 0.2),
                                      ("D major", "other", 0.0)):
            self.assertEqual(relationship(c, KEYS.index(name)), (relation, score))
        self.assertEqual(relationship(c, KEYS.index("F major"), False), ("other", 0.0))
        self.assertAlmostEqual(weighted_accuracy([c,c], [c,KEYS.index("A minor")]), .65)


class SplitTest(unittest.TestCase):
    def test_discovery_and_partition(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            a, k = root / "audio", root / "key"
            a.mkdir(); k.mkdir()
            for label, key in enumerate(KEYS):
                for i in range(10):
                    name = f"{label:02d}{i:02d}"
                    (a / f"{name}.LOFI.wav").touch()
                    (k / f"{name}.key").write_text(key)
            (a / "bad.wav").touch()
            (k / "bad.key").write_text("a minor / c major")
            mtg, excluded = discover_tracks(a, k, "mtg")
            self.assertEqual(len(mtg), 240)
            self.assertEqual(len(excluded), 1)
            cfg = dict(split_mode="mtg_holdout", train_fraction=.7, valid_fraction=.15, test_fraction=.15)
            parts, omitted = partition_tracks(mtg, [], cfg, 42)
            parts2, _ = partition_tracks(mtg, [], cfg, 42)
            self.assertEqual(parts, parts2)
            self.assertEqual(sum(len(v) for v in parts.values()), 240)
            self.assertEqual(len({t.recording_id for v in parts.values() for t in v}), 240)
            # Same canonical recording must be removed from training/validation.
            external = [Track(root/"external.wav", "external/"+mtg[0].recording_id,
                              mtg[0].label, mtg[0].recording_id, "external")]
            ext_parts, omitted = partition_tracks(mtg, external,
                dict(split_mode="external", external_valid_fraction=.2), 42)
            self.assertEqual(len(omitted), 1)
            self.assertEqual(ext_parts["test"], external)
            self.assertFalse(any(t.recording_id == external[0].recording_id
                                for s in ("train","valid") for t in ext_parts[s]))
            out = root/"with_chord_beat"/"test-run"
            prepare_run_dir(out,{"model":{"experiment_variant":"with_chord_beat"}},parts,[],[])
            save_summary(out,[{"test_accuracy":.5}])
            self.assertTrue((out/"split_manifest.csv").is_file())
            self.assertEqual(select_modes("without_chord_beat","both"),["audio"])
            self.assertEqual(select_modes("with_chord_beat","both"),["audio","audio_projected"])


class ReportTest(unittest.TestCase):
    def test_24_key_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            c = KEYS.index("C major")
            test = dict(labels=np.array([c,c,c,c,c]), predictions=np.array(
                [c,KEYS.index("G major"),KEYS.index("A minor"),KEYS.index("C minor"),KEYS.index("D major")]),
                loss=1.2, accuracy=.2)
            history=[dict(epoch=1, train_loss=1.1, train_accuracy=.4,
                          valid_loss=1.2, valid_accuracy=.2, valid_weighted_key_accuracy=.4)]
            meta=dict(class_names=list(KEYS), task="key", best_epoch=1, best_valid_accuracy=.2,
                      best_valid_weighted_key_accuracy=.4, feature_mode="audio", input_dim=128,
                      allow_descending_fifths=True)
            metrics=save_results(root,history,test,meta,0,24)
            self.assertAlmostEqual(metrics["test_weighted_key_accuracy"],.4)
            self.assertEqual(metrics["key_relationship_counts"],
                             dict(correct=1,fifth=1,relative=1,parallel=1,other=1))
            self.assertEqual(len((root/"confusion_matrix.csv").read_text().splitlines()),25)
            self.assertIn("Test weighted key score", (root/"metrics.txt").read_text())
            for name in ("training_curves.png","confusion_matrix.png","metrics.json","history.csv"):
                self.assertGreater((root/name).stat().st_size,0)
