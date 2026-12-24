"""The photo page -> a cleaned photo, line and word crops with labels, and hand.json (the words as pen strokes) for PenGPT.

PENGPT=~/PenGPT-local python prepare.py page.pdf --out data/real
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

from page import CORRECTED, COVERED, LINES, SIZE

PENGPT = Path(os.environ.get("PENGPT", "~/PenGPT-local")).expanduser()
SKIP = {"4:sometimes", "12:christmas", '14:"CC-BY-4.0'}  # traces I looked at and rejected, as line:word


def photo(pdf):
    """The page's only JPEG with the covered areas painted solid black. Pixels only: a fresh image carries no metadata."""
    raw = Path(pdf).read_bytes()
    im = Image.open(io.BytesIO(raw[raw.find(b"\xff\xd8\xff"):raw.rfind(b"\xff\xd9") + 2])).convert("RGB")
    if im.size != SIZE:
        raise ValueError(f"expected a {SIZE} photo, got {im.size}")
    d = ImageDraw.Draw(im)
    for x0, y0, x1, y1 in COVERED.values():
        d.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(0, 0, 0))
    return Image.fromarray(np.asarray(im).copy())


def crop(im, boxes, pad=8):
    """The boxes' union on plain paper colour, so a neighbouring line's ink stays out."""
    x0, y0 = min(b[0] for b in boxes) - pad, min(b[1] for b in boxes) - pad
    x1, y1 = max(b[2] for b in boxes) + pad, max(b[3] for b in boxes) + pad
    out = Image.new("RGB", (x1 - x0, y1 - y0), tuple(int(v) for v in np.median(np.asarray(im)[1800:2200, 200:1400], axis=(0, 1))))
    im = im.copy()
    for c in COVERED.values():
        im.paste(out.getpixel((0, 0)), c)
    for b in boxes:
        out.paste(im.crop(b), (b[0] - x0, b[1] - y0))
    return out


def trace(words):
    sys.path[:0] = [str(PENGPT / "inference"), str(PENGPT)]
    from tracing import PLAIN, TEXT, InkSight, pick, shrink, standardize, trace_round, variants
    preps = []
    for w in words:
        img, scale = shrink(w["image"])
        preps.append({"row": {"text": w["text"]}, "scale": scale, "variants": variants(img)})
    found = trace_round(InkSight(str(PENGPT / "inksight")), preps, [("clean", TEXT), ("mono", TEXT), ("raw", TEXT), ("mono", PLAIN)], 16)
    good = []
    for w, p, cands in zip(words, preps, found):
        best = pick((p["variants"]["clean"], w["text"], cands, None))
        w["passed"] = bool(best.get("key", (False,))[0]) and w["id"] not in SKIP
        w["trace"] = [np.asarray(s, float) / p["scale"] for s in best.get("strokes", [])]
        w["qc"] = best.get("qc") or best
        if w["passed"]:
            good.append(w)
    rows = standardize([dict(text=w["text"], strokes=w["trace"], frame="page", writer="lvw", style="lvw", source="photo", license="", baseline=None) for w in good])
    return [{"text": r["text"], "strokes": [np.round(s, 4).tolist() for s in r["strokes"]]} for r in rows]


def proof(words, path):
    """Every trace in red over its crop, to check by eye."""
    cells = []
    for w in words:
        im = w["image"].copy()
        im = im.resize((im.width * 2, im.height * 2))
        d = ImageDraw.Draw(im)
        for s in w["trace"]:
            xy = [tuple(2 * q) for q in s]
            d.line(xy if len(xy) > 1 else xy * 2, fill="red", width=3)
        d.text((2, 0), f"{w['id']} {'ok' if w['passed'] else 'NO'}", fill="green" if w["passed"] else "blue")
        cells.append(im)
    sheet, x, y, h = Image.new("RGB", (2000, 4000), "white"), 0, 0, 0
    for c in cells:
        if x + c.width > 2000:
            x, y, h = 0, y + h + 8, 0
        sheet.paste(c, (x, y))
        x, h = x + c.width + 12, max(h, c.height)
    sheet.crop((0, 0, 2000, y + h)).save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdf")
    p.add_argument("--out", type=Path, default=Path("data/real"))
    args = p.parse_args()
    (args.out / "lines").mkdir(parents=True, exist_ok=True)
    (args.out / "words").mkdir(exist_ok=True)
    im = photo(args.pdf)
    im.save(args.out / "page.png")
    words, rows = [], []
    for n, (line, corrected) in enumerate(zip(LINES, CORRECTED), 1):
        text = " ".join(w[0] for w in line)
        rows.append(dict(image=f"lines/{n:02}.png", kind="alphabet" if n < 4 else "line", line=n, text=text, corrected=corrected or text))
        crop(im, [w[1:] for w in line]).save(args.out / rows[-1]["image"])
        for k, (label, *box) in enumerate(line, 1):
            words.append(dict(id=f"{n}:{label}", text=label, image=crop(im, [box])))
            rows.append(dict(image=f"words/{n:02}-{k:02}.png", kind="letters" if n < 4 else "word", line=n, text=label, corrected=label, box=box))
            words[-1]["image"].save(args.out / rows[-1]["image"])
    for r in rows:
        r.update(language="und" if r["kind"] in ("alphabet", "letters") else "en", category=r["kind"], split="test", writer="lvw", page="lvw-2026-12", source="LvW-Handwriting",
                 license="CC-BY-4.0", verified=True, training_rights_verified=True, attribution="Lucas Van De Weerd", origin="https://github.com/Gitguy268/LvW-Handwriting",
                 transforms=["photo", "other lines masked"], sha256=hashlib.sha256((args.out / r["image"]).read_bytes()).hexdigest())
    for kind in ("lines", "words"):
        (args.out / f"{kind}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows if r["image"].startswith(kind)), encoding="utf-8")
    hand = trace(words)  # the alphabet rows too: each pair, like "Aa", counts as a word
    (args.out / "hand.json").write_text(json.dumps({"about": "Words from the page as pen strokes, traced by InkSight-Small-p, checked by eye. CC0-1.0.", "words": hand}))
    proof(words, args.out / "proof.png")
    print(f"{len(hand)} of {len(words)} words traced:", " ".join(w["text"] for w in hand))
    print("not used:", " ".join(w["id"] for w in words if not w["passed"]))


if __name__ == "__main__":
    main()
