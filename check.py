"""Check a dataset folder: python check.py FOLDER [FOLDER ...]. Reads every *.jsonl and the images it names."""
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

LICENCE = {"PenGPT": "CC0-1.0", "LvW-Handwriting": "CC-BY-4.0"}


def check(folders):
    owner, texts, count = {}, set(), 0
    for folder in map(Path, folders):
        for manifest in sorted(folder.glob("*.jsonl")):
            for line in manifest.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                name = f"{manifest}:{r['image']}"
                raw = (folder / r["image"]).read_bytes()
                assert hashlib.sha256(raw).hexdigest() == r["sha256"], f"{name}: image changed"
                assert r["text"].strip() and r["corrected"].strip(), f"{name}: empty label"
                assert LICENCE[r["source"]] == r["license"], f"{name}: licence"
                assert not re.search(r"\b(lucas|weerd)", r["text"], re.I), f"{name}: name in a label"
                for key in ("writer", "text", "sha256"):
                    assert owner.setdefault((key, r[key]), r["split"]) == r["split"], f"{name}: {key} in two splits"
                if r["source"] == "PenGPT":
                    for t in r["text"].split("\n"):
                        assert t.lower() not in texts, f"{name}: repeated text {t}"
                        texts.add(t.lower())
                im = Image.open(folder / r["image"])
                assert not im.getexif() and "exif" not in im.info, f"{name}: has metadata"
                a = np.asarray(im.convert("L")).astype(int)
                if r["source"] == "PenGPT":
                    edge = np.concatenate([a[:2].ravel(), a[-2:].ravel(), a[:, :2].ravel(), a[:, -2:].ravel()])
                    assert np.median(edge) - np.percentile(a, 0.5) > 40, f"{name}: no ink"
                    assert (edge < np.median(edge) - 90).mean() < 0.002, f"{name}: ink at the edge"
                count += 1
        for path in sorted((folder / "pages").glob("writer-*.jpg")):  # the scanned sheets: the name is covered and nothing red is left
            im = Image.open(path)
            assert not im.getexif() and not {"exif", "comment", "icc_profile", "xmp"} & im.info.keys(), f"{path}: has metadata"
            a = np.asarray(im.convert("RGB")).astype(int)
            assert (a[2116:2262, 188:1380] < 20).all(), f"{path}: the box over the name is not solid"
            assert not (a[..., 0] - a[..., 1:].max(-1) > 50).any(), f"{path}: red ink"
            count += 1
    print(f"{count} images fine")


if __name__ == "__main__":
    check(sys.argv[1:])
