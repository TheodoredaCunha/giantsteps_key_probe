import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from src.keys import KEYS, normalize_key, relationship, weighted_accuracy
from src.splits import discover_tracks, partition_tracks, save_manifest, Track, resolve_dataset_dirs
from src.reporting import save_results
from src.main import prepare_run_dir, save_summary, select_modes


class KeysTest(unittest.TestCase):
    def test_metric_library_call_contract(self):
        import sys
        from types import ModuleType
        from unittest.mock import patch, Mock
        module = ModuleType("mir_eval.key")
        module.weighted_score = Mock(return_value=0.5)
        with patch.dict(sys.modules, {"mir_eval.key": module}):
            self.assertEqual(relationship(KEYS.index("C major"), KEYS.index("G major")),
                             ("fifth", 0.5))
            module.weighted_score.assert_called_once_with(
                "c major", "g major", allow_descending_fifths=False)

    def test_normalization(self):
        self.assertEqual(len(KEYS), 24)
        self.assertEqual(normalize_key(" Db:MINOR\t0.8 "), "C# minor")
        self.assertEqual(normalize_key("Cb major"), "B major")
        self.assertEqual(normalize_key("E♯_major"), "F major")
        self.assertEqual(normalize_key("a^ minor"), "A minor")
        for value in ("-", "F minor / G# major", "C dorian", "", None, "C major\nD major"):
            self.assertIsNone(normalize_key(value))
        self.assertEqual(len(set(KEYS)), 24)

    @unittest.skipUnless(importlib.util.find_spec("mir_eval"), "Install mir_eval to validate weighted scoring.")
    def test_weighted_key_relationships(self):
        c = KEYS.index("C major")
        for name, relation, score in (("C major", "correct", 1.0),
                                      ("G major", "fifth", 0.5),
                                      ("F major", "fifth", 0.5),
                                      ("A minor", "relative", 0.3),
                                      ("C minor", "parallel", 0.2),
                                      ("D major", "other", 0.0)):
            self.assertEqual(relationship(c, KEYS.index(name), True), (relation, score))
        self.assertEqual(relationship(c, KEYS.index("F major")), ("other", 0.0))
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


    def test_notebook_label_sources(self):
        import sys
        from types import ModuleType
        from unittest.mock import Mock, patch
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio, keys = root / "audio_pt", root / "key"
            audio.mkdir(); keys.mkdir()
            (audio / "111.pt").touch()
            (audio / "111.wav").touch()
            (keys / "111.key").write_text("D minor\t0.9")
            fake = ModuleType("torch")
            fake.load = Mock(return_value={"key":"Db major", "track_id":222})
            with patch.dict(sys.modules, {"torch":fake}):
                mtg, excluded = discover_tracks(audio,keys,"mtg")
                self.assertEqual(mtg[0].label,KEYS.index("D minor"))
                self.assertEqual(mtg[0].recording_id,"111")
                fake.load.assert_not_called()
                self.assertEqual(len(excluded),1)
                external, _ = discover_tracks(audio,keys,"external")
                self.assertEqual(external[0].label,KEYS.index("C# major"))
                self.assertEqual(external[0].recording_id,"222")
                fake.load.assert_called_once_with(audio/"111.pt",map_location="cpu",weights_only=True)

    def test_notebook_external_split(self):
        from sklearn.model_selection import train_test_split
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            mtg_audio = root / "Giantsteps MTG" / "audio_pt"
            mtg_keys = root / "Giantsteps MTG" / "key"
            ext_audio = root / "GiantstepsKey"
            for path in (mtg_audio, mtg_keys, ext_audio):
                path.mkdir(parents=True, exist_ok=True)
            settings = dict(mtg_audio="audio_pt", mtg_keys="key",
                            external_audio="giantsteps_key",
                            external_keys="giantsteps_key/annotations/key",
                            split_mode="external", external_valid_fraction=.2)
            a, k, e, _ = resolve_dataset_dirs(root, settings)
            self.assertEqual((a,k,e),(mtg_audio,mtg_keys,ext_audio))
            tracks = [Track(root/f"{i:04d}.pt", f"mtg/{i:04d}", i%3, str(i), "mtg")
                      for i in range(60)]
            # One rare key must be omitted before stratification.
            tracks.append(Track(root/"rare.pt", "mtg/rare", 4, "rare", "mtg"))
            external = [Track(root/"ext.pt", "external/ext", 1, "ext", "external")]
            with self.assertWarns(UserWarning):
                parts, omitted = partition_tracks(tracks, external, settings,42)
            candidate = sorted(tracks[:-1],key=lambda row: row.track_id)
            train, valid = train_test_split(candidate,test_size=.2,random_state=42,
                                            stratify=[KEYS[row.label].lower() for row in candidate])
            self.assertEqual(parts["train"],sorted(train,key=lambda row:row.track_id))
            self.assertEqual(parts["valid"],sorted(valid,key=lambda row:row.track_id))
            self.assertEqual(parts["test"],external)
            self.assertEqual([len(parts["train"]),len(parts["valid"])],[48,12])
            self.assertEqual(omitted,[{"track":"mtg/rare","reason":"MTG key has fewer than two tracks"}])


class ReportTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("mir_eval"), "Install mir_eval to validate weighted reporting.")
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
