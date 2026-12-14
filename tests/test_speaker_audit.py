"""Regression tests for the released 1,200-clip manifest. No audio required."""

import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from src.speaker_audit import SPLITS, audit, group_speakers, read_rows, save_holdout, speaker_id


class SpeakerAuditTest(unittest.TestCase):
    def test_published_counts(self):
        stats = audit(read_rows())
        self.assertEqual(stats["clips"], [840, 180, 180])
        self.assertEqual(stats["speakers"], [316, 139, 121])
        self.assertEqual(stats["test_speakers_seen_in_train"], 105)
        self.assertEqual(stats["test_clips_from_seen_speakers"], 161)

    def test_same_clips_and_disjoint_speakers(self):
        rows = read_rows()
        held_out = group_speakers(rows)
        self.assertEqual(group_speakers(rows[::-1])[::-1], held_out)
        self.assertEqual(audit(held_out)["clips"], [846, 178, 176])
        original = Counter((r["file_path"], r["label"]) for r in rows)
        self.assertEqual(original, Counter((r["file_path"], r["label"]) for r in held_out))
        seen = set()
        for split in SPLITS:
            speakers = {speaker_id(r) for r in held_out if r["split"] == split}
            self.assertTrue(seen.isdisjoint(speakers))
            seen.update(speakers)
        self.assertEqual(len(seen), 350)

    def test_refuses_to_replace_a_different_manifest(self):
        with TemporaryDirectory() as root:
            dest = Path(root) / "tables" / "data_split.csv"
            save_holdout(dest)
            save_holdout(dest)
            self.assertEqual(read_rows(dest), group_speakers(read_rows()))
            dest.write_text("split,file_path,label\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                save_holdout(dest)
            self.assertEqual(dest.read_text(), "split,file_path,label\n")
