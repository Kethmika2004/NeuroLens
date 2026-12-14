"""Audit the four-class Kaggle MRI collection and write reproducible slice splits."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

LABELS = {"glioma", "meningioma", "pituitary", "notumor"}
LIMIT = 3
NOTICE = "Research and portfolio use only. Not for diagnosis or clinical decisions."


def inspect_image(path: Path) -> dict:
    """Measure image geometry, a 64-bit difference hash and border/crop proxies."""
    with Image.open(path) as raw:
        gray = ImageOps.exif_transpose(raw).convert("L")
        width, height = gray.size
        small = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
        bits = np.packbits(small[:, 1:] > small[:, :-1])
        thumb = np.asarray(gray.resize((100, 100), Image.Resampling.BOX))
    rim = np.ones(thumb.shape, dtype=bool)
    rim[5:-5, 5:-5] = False
    y, x = np.where(thumb > 20)
    box = (int(x.max()-x.min()+1)*int(y.max()-y.min()+1)/10000) if x.size else 0
    return dict(width=width, height=height, dhash=bits.tobytes().hex(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                border_mean=float(thumb[rim].mean()), border_bright=float((thumb[rim]>128).mean()),
                foreground_box_fraction=box, aspect_ratio=width/height)


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a table with all fields, including decode errors when present."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def audit(root: Path, out: Path, seed: int) -> None:
    """Group transitive hash matches, quarantine conflicts and stratify representatives."""
    rows = []
    for folder in ("Training", "Testing"):
        base = root / folder
        if {p.name for p in base.iterdir() if p.is_dir()} != LABELS:
            raise ValueError(f"Expected {sorted(LABELS)} under {base}")
        for label in sorted(LABELS):
            for path in sorted((base / label).rglob("*")):
                if not path.is_file():
                    continue
                row = dict(path=path.relative_to(root).as_posix(), source=folder, label=label)
                try:
                    row.update(inspect_image(path))
                except (OSError, ValueError) as exc:
                    row.update(status="unreadable", error=str(exc))
                rows.append(row)
    parents = list(range(len(rows)))

    def find(i: int) -> int:
        """Return the component representative with path compression."""
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    # A pair at distance <=3 shares at least one of four 16-bit blocks.
    buckets = defaultdict(list)
    hashes = {}
    groups = defaultdict(list)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "matches.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path_a", "path_b", "distance", "same_bytes", "cross_source", "cross_label"])
        for i, row in enumerate(rows):
            if "error" in row:
                continue
            h = hashes[i] = int(row["dhash"], 16)
            keys = [(k, (h >> (16*k)) & 65535) for k in range(4)]
            candidates = sorted({j for key in keys for j in buckets[key]})
            for j in candidates:
                distance = (h ^ hashes[j]).bit_count()
                if distance <= LIMIT:
                    other = rows[j]
                    parents[find(i)] = find(j)
                    writer.writerow([row["path"], other["path"], distance,
                                     row["sha256"] == other["sha256"], row["source"] != other["source"],
                                     row["label"] != other["label"]])
            for key in keys:
                buckets[key].append(i)
    for i in hashes:
        groups[find(i)].append(i)
    by_label = defaultdict(list)
    mixed_source = 0
    for members in groups.values():
        mixed_source += len({rows[i]["source"] for i in members}) > 1
        conflict = len({rows[i]["label"] for i in members}) > 1
        for i in members:
            row = rows[i]
            row.update(group=min(members), status="conflict" if conflict else "duplicate")
        if not conflict:
            keep = rows[members[0]]
            keep["status"] = "kept"
            by_label[keep["label"]].append(keep)
    rng = random.Random(seed)
    for label in sorted(LABELS):
        items = by_label[label]
        n = len(items)
        if n < 3:
            write_csv(out / "inventory.csv", rows)
            raise ValueError(f"{label}: only {n} usable groups. Inspect inventory before splitting.")
        rng.shuffle(items)
        held = max(1, round(n * 0.15))
        for index, row in enumerate(items):
            row["split"] = "val" if index < held else "test" if index < 2*held else "train"
    kept = [r for r in rows if r.get("split")]
    assert len({r["group"] for r in kept}) == len(kept)
    write_csv(out / "inventory.csv", rows)
    write_csv(out / "splits.csv", kept)
    summaries = []
    for label in sorted(LABELS):
        for source in ("Training", "Testing"):
            subset = [r for r in kept if r["source"] == source and r["label"] == label]
            if subset:
                metrics = ("width", "height", "aspect_ratio", "border_mean", "border_bright", "foreground_box_fraction")
                summary = dict(label=label, source=source, count=len(subset))
                for metric in metrics:
                    for q in (10, 50, 90):
                        summary[f"{metric}_p{q}"] = float(np.percentile([r[metric] for r in subset], q))
                summaries.append(summary)
    write_csv(out / "shortcut_summary.csv", summaries)
    report = dict(seed=seed, max_dhash_distance=LIMIT, original_cross_source_groups=mixed_source,
                  counts_by_source_class=dict(Counter(f"{r['source']}/{r['label']}" for r in rows)),
                  status=dict(Counter(r["status"] for r in rows)),
                  split_class=dict(Counter(f"{r['split']}/{r['label']}" for r in kept)),
                  disclaimer=NOTICE)
    result = json.dumps(report, indent=2, sort_keys=True)
    (out / "summary.json").write_text(result, encoding="utf-8")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path, help="A new directory for this audit run")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    audit(args.root, args.out, args.seed)
