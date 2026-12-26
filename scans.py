"""Photos of filled-in sheets -> straightened pages without the names, and a labelled crop of every box.

python scans.py photo.jpg ... --out data/six        (photos in writer order: the first is writer-1)

The photos themselves are not published: they show the names.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import sheet

NAME = (30, 271, 180, 292)  # millimetres. Every writer signed in red here; one size for all, so the box says nothing about the name

EDGE = (7, 7, 203, 290)  # millimetres. The part of the page that is published: up to the black squares, without the table

# Where the pen wrote something else than the printed prompt. None: crossed out, overwritten or unclear, so left out.
# A shape that is this hand's own form of a letter counts as that letter: a small L for l, a small F for f, a small B for b.
WRITTEN = [
    {"Brown,": "Brown", "what?": "What?", "over": "Over", "Paris.": "Paris", "why?": "Why?", "LUXE": "LUKE", "Yes!": "Yes", "09:30": "09.30",
     "Quiet waves rolled over Anna and Jack!": None},
    {"FJORD": "Fjord", "Brown,": None, "zoo": None, "London": None, "KG": None, "Zebra": None, "lazy": None, "NYC": None, "QUIZ": "Quiz", "Paris.": "Paris",
     "63,": "63", "2026": None, "Green": None, "USA": "USa", "Never": None, "why?": "why", "LUXE": "LUXe", "4.": "4", "WEB": "WeB", "Sunday": "sunday",
     "big": None, "Apple": None, "India": "india", "Maybe": None, "My neighbour has 3 dogs and 14 cats.": None,
     "Could you fix the big zipper by June?": None, "We left at 7:20, just before the rain.": "OK", "Quiet waves rolled over Anna and Jack!": None},
    {"FJORD": "fJORd", "Brown,": "Brown", "KG": "Kg", "NYC": "nyc", "Paris.": "Paris", "USA": "usa", "Never": "never", "kind": None, "Yes!": "yes!",
     "Frank": "frank", "MPH": "mPH", "Apple": "apple", "River": None, "Maybe": "maybe", "My neighbour has 3 dogs and 14 cats.": "my neighbour has 3 dogs and 14 cats.",
     "Could you fix the big zipper by June?": None, "We left at 7:20, just before the rain.": None,
     "Quiet waves rolled over Anna and Jack!": "Quiet waves rolled over Anna an Jack"},
    {"My neighbour has 3 dogs and 14 cats.": "My neighbour has 3 dogs and 14 cats",
     "We left at 7:20, just before the rain.": "We left at 7:20, just before the rain"},
    {"Brown,": "Brown", "Victor": "victor", "Paris.": "Paris", "63,": "63", "4.": "4", "My neighbour has 3 dogs and 14 cats.": "My neighbour has 3 dogs and 14 cats",
     "We left at 7:20, just before the rain.": "we left at 7:20 just before the rain"},
    {"Brown,": "brown,", "what?": "What", "over": "Over", "little": None, "63,": "63.", "LUXE": "Luxe", "David": None, "WEB": None, "India": None,
     "We left at 7:20, just before the rain.": None},
]


def red(im, by=25):
    a = np.asarray(im.convert("RGB")).astype(int)
    return a[..., 0] - a[..., 1:].max(-1) > by


def clean(photo):
    """The straightened page with NAME solid black. New pixels only, so nothing of the phone or the table comes along."""
    page = sheet.straighten(photo)
    ImageDraw.Draw(page).rectangle(tuple(v * sheet.PX for v in NAME), fill=(0, 0, 0))
    left = red(page, 50)
    left[:, :3 * sheet.PX] = left[:, -3 * sheet.PX:] = left[:3 * sheet.PX] = left[-3 * sheet.PX:] = False  # the table, past the paper's edge
    if left.any():
        raise SystemExit(f"red ink outside the box at {np.argwhere(left)[:3].tolist()}")
    return Image.fromarray(np.asarray(page).copy())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("photos", nargs=len(WRITTEN), type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    places, rows = {text: i for i, (_, text, _) in enumerate(sheet.boxes())}, []
    for n, (path, written) in enumerate(zip(args.photos, WRITTEN), 1):
        assert written.keys() <= places.keys(), written.keys() - places.keys()
        page, writer = clean(Image.open(path)), f"writer-{n}"
        for folder in ("pages", f"words/{writer}", f"sentences/{writer}"):
            (args.out / folder).mkdir(parents=True, exist_ok=True)
        page.crop(tuple(v * sheet.PX for v in EDGE)).save(args.out / "pages" / f"{writer}.jpg", quality=93)
        for c in sheet.crops(page):
            text = written.get(c["text"], c["text"])
            if text is None or c["kind"] == "word" and c["touches"] > 12:  # a printed letter hangs on the word
                continue
            name = f"{c['kind']}s/{writer}/{places[c["text"]] + 1:02}.png"
            c["image"].save(args.out / name, optimize=True)
            rows.append(dict(image=name, kind=c["kind"], prompt=c["text"], text=text, corrected=text, language="en", category=c["kind"], split="test", writer=writer,
                             page=writer, source="LvW-Handwriting", license="CC-BY-4.0", verified=True, training_rights_verified=True, attribution="Lucas Van De Weerd",
                             origin="https://github.com/Gitguy268/LvW-Handwriting", transforms=["photo", "straightened", "print and other boxes painted over"], touches_print=c["touches"] > 12,
                             sha256=hashlib.sha256((args.out / name).read_bytes()).hexdigest()))
        mine = [r for r in rows if r["writer"] == writer]
        print(writer, len(mine), "crops,", sum(r["touches_print"] for r in mine), "run into the print:", " ".join(r["text"] for r in mine if r["touches_print"]))
    for kind in ("words", "sentences"):
        (args.out / f"{kind}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows if r["image"].startswith(kind)), encoding="utf-8")


if __name__ == "__main__":
    main()
