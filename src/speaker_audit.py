"""Audit the released clip split and prepare an optional speaker-disjoint split."""

import csv
import hashlib
from collections import Counter
from pathlib import Path

from config import CLIP_MANIFEST, RANDOM_SEED

SPLITS = ("train", "validation", "test")


def speaker_id(row):
    filename = row["file_path"].replace("\\", "/").split("/")[-1]
    name, sep, suffix = filename.partition("_nohash_")
    if not name or not sep or not suffix.endswith(".wav"):
        raise ValueError(f"Expected a Mini Speech Commands filename, got {filename!r}")
    return name


def read_rows(path=CLIP_MANIFEST):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    if {r["split"] for r in rows} != set(SPLITS):
        raise ValueError("Expected train, validation and test rows")
    if len({r["file_path"] for r in rows}) != len(rows):
        raise ValueError("Duplicate clip path in the manifest")
    return rows


def group_speakers(rows, seed=RANDOM_SEED):
    """Use the same clips, assigning each speaker to one split by stable hash rank."""
    speakers = sorted(
        {speaker_id(r) for r in rows},
        key=lambda name: hashlib.sha256(f"{seed}:{name}".encode()).digest(),
    )
    n = round(0.15 * len(speakers))
    if n < 1:
        raise ValueError("Too few speakers for three partitions")
    test, validation = set(speakers[:n]), set(speakers[n : 2 * n])
    result = []
    for row in rows:
        speaker = speaker_id(row)
        split = "test" if speaker in test else "validation" if speaker in validation else "train"
        result.append(dict(row, split=split))
    labels = {r["label"] for r in rows}
    for split in SPLITS:
        if {r["label"] for r in result if r["split"] == split} != labels:
            raise ValueError(f"Missing command in {split} partition")
    return result


def save_holdout(path):
    """Keep the published manifest immutable. Never mix runs with different splits."""
    rows = group_speakers(read_rows())
    path = Path(path)
    if path.exists():
        if read_rows(path) != rows:
            raise ValueError(f"Existing speaker split differs from the requested one: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["split", "file_path", "label"])
        writer.writeheader()
        writer.writerows(rows)


def audit(rows):
    counts = {s: Counter(speaker_id(r) for r in rows if r["split"] == s) for s in SPLITS}
    overlap = counts["test"].keys() & counts["train"].keys()
    return {
        "clips": [sum(counts[s].values()) for s in SPLITS],
        "speakers": [len(counts[s]) for s in SPLITS],
        "test_speakers_seen_in_train": len(overlap),
        "test_clips_from_seen_speakers": sum(counts["test"][s] for s in overlap),
    }


if __name__ == "__main__":
    original = read_rows()
    for name, rows in [("Published clip split", original), ("Speaker holdout", group_speakers(original))]:
        stats = audit(rows)
        print(f"\n{name} (train / validation / test)")
        print("  Clips:", *stats["clips"])
        print("  Speakers:", *stats["speakers"])
        print(f"  Test speakers heard in training: {stats['test_speakers_seen_in_train']}/{stats['speakers'][2]}")
        print(f"  Test clips from those speakers: {stats['test_clips_from_seen_speakers']}/{stats['clips'][2]}")
