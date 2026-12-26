"""The sheet to fill in: what to write, where each box is, the PDF, and the way back from a photo to labelled crops.

python sheet.py    draws sheet.pdf
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Every letter in both cases, every digit and . , ! ? : at least twice. At least five words of only small letters without
# tails or loops (zoo, over, can, some, was), because the tracer takes the height of the writing from those.
WORDS = """The quick 1950 FJORD jumps Brown, zoo London 27 Queen
what? Olivia KG over Zebra 386 lazy Happy NYC can
Victor fox 12:45 Under QUIZ little Jacob some Paris. 63,
Kevin TV boxes Water 2026 Green fifty USA Never why?
Every 718 kind Xavier LUXE Yes! was David 4. juice
Climb WEB good! Frank 09:30 equal Sunday big MPH Apple
India 584 River Maybe about""".split()
SENTENCES = ["My neighbour has 3 dogs and 14 cats.", "Could you fix the big zipper by June?", "We left at 7:20, just before the rain.",
             "Quiet waves rolled over Anna and Jack!"]

# Millimetres on A4. Only the markers fix the scale, so a print "scaled to fit" on Letter paper works too.
PAGE, MARGIN, TOP, PITCH, PROMPT, GAP, COLUMNS = (210, 297), 10, 27, 14.4, 3.4, 3, 5
MARKER = 12
BASE = 0.62  # how far down its box the writing line is
CORNERS = {"top left": (10, 10), "top right": (188, 10), "bottom right": (188, 275), "bottom left": (10, 275)}
PX = 8  # pixels a millimetre in a straightened page, about 200 dpi
PAD = 10  # pixels of paper around the ink
GUIDE = (255, 208, 208)  # the tracer looks at the red channel only, where this is white; in greyscale it is still too light for it
DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def boxes():
    """(kind, text, (x0, y0, x1, y1) in millimetres) for every box, in reading order."""
    wide = PAGE[0] - 2 * MARGIN
    cell = (wide + GAP) / COLUMNS
    for i, text in enumerate(WORDS + SENTENCES):
        k = i - len(WORDS)
        row, column = (i // COLUMNS, i % COLUMNS) if k < 0 else (len(WORDS) // COLUMNS + k, 0)
        x, y = MARGIN + column * cell, TOP + row * PITCH
        yield "word" if k < 0 else "sentence", text, (x, y + PROMPT, x + (cell - GAP if k < 0 else wide), y + PITCH - 0.6)


def draw(px=12):
    """The empty sheet."""
    im = Image.new("RGB", (PAGE[0] * px, PAGE[1] * px), "white")
    d = ImageDraw.Draw(im)
    font = lambda mm: ImageFont.load_default(mm * px)
    for i, (x, y) in enumerate(CORNERS.values()):
        im.paste(Image.fromarray(cv2.aruco.generateImageMarker(DICTIONARY, i, MARKER * px)), (x * px, y * px))
    d.text((26 * px, 10 * px), "Copy each word into the box below it, in your normal handwriting.", fill=(40, 40, 40), font=font(4))
    d.text((26 * px, 15.5 * px), "Use a black or dark blue pen. The pink line is where letters stand; tails may go under it. Leave a box empty", fill=(90, 90, 90), font=font(2.9))
    d.text((26 * px, 19 * px), "if you make a mistake. Then photograph the whole page from above, with all four black squares in view.", fill=(90, 90, 90), font=font(2.9))
    for _, text, box in boxes():
        x0, y0, x1, y1 = (v * px for v in box)
        d.text((x0, y0 - 0.9 * px), text, fill=(70, 70, 70), font=font(2.9), anchor="ls")
        d.rectangle((x0, y0, x1, y1), outline=GUIDE, width=round(0.25 * px))
        base = y0 + BASE * (y1 - y0)
        d.line((x0, base, x1, base), fill=GUIDE, width=round(0.25 * px))
    return im


def straighten(photo):
    """The page as if scanned, PX pixels a millimetre. Marker numbers say which corner is which, so any rotation works."""
    a = np.asarray(photo.convert("RGB"))
    settings = cv2.aruco.DetectorParameters()
    settings.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    found, ids, _ = cv2.aruco.ArucoDetector(DICTIONARY, settings).detectMarkers(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY))
    seen = dict(zip([] if ids is None else ids.ravel().tolist(), found))
    missing = [name for i, name in enumerate(CORNERS) if i not in seen]
    if missing:
        raise SystemExit(f"Can't find the black square at the {' and '.join(missing)} of the sheet. "
                         "Take the photo again with all four in view, flat, sharp and without glare.")
    here = np.concatenate([seen[i].reshape(4, 2) for i in range(4)])
    there = np.concatenate([[(x, y), (x + MARKER, y), (x + MARKER, y + MARKER), (x, y + MARKER)] for x, y in CORNERS.values()])
    flat = cv2.warpPerspective(a, cv2.findHomography(here, there * float(PX))[0], (PAGE[0] * PX, PAGE[1] * PX), flags=cv2.INTER_AREA,
                               borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(flat)


def settle(a):
    """Paper is never flat: find each printed word near its place. Returns the boxes in pixels, moved along with their words, the mask of
    the printed text and a map of which box (from 1) each pixel is in."""
    blank = (np.asarray(draw(PX))[..., 0] < 128).astype(np.uint8)
    dark = (a[..., 0] < 0.65 * np.median(a[..., 0])).astype(np.float32)
    found, empty, owner, far = [], np.zeros_like(blank), np.zeros_like(blank), 3 * PX
    for k, (*_, box) in enumerate(boxes(), 1):
        x0, y0, x1, y1 = (round(v * PX) for v in box)
        top = y0 - round(3.4 * PX)
        word = blank[top:y0, x0:x1]
        word = word[:, :np.flatnonzero(word.any(0))[-1] + 4]
        fit = cv2.matchTemplate(dark[top - far:y0 + far, x0 - far:x0 + word.shape[1] + far], word.astype(np.float32), cv2.TM_CCORR_NORMED)
        _, best, _, (dx, dy) = cv2.minMaxLoc(fit)
        dx, dy = (dx - far, dy - far) if best > 0.4 else (0, 0)
        found.append((x0 + dx, y0 + dy, x1 + dx, y1 + dy))
        empty[top + dy:y0 + dy, x0 + dx:x0 + dx + word.shape[1]] |= word
        owner[y0 + dy:y1 + dy, x0 + dx:x1 + dx] = k
    return found, empty, owner


def crops(page):
    """[{kind, text, image, touches}] for every box with ink in it, from a straightened page.

    Writing often runs over the edge of its box, so this follows the ink: every stroke that enters the box is kept whole, unless it is the
    printed text (known from the empty sheet) or mostly in another box. The rest is painted over with paper. touches: the ink runs into the print.
    """
    a, out, reach = np.asarray(page), [], round(4.5 * PX)
    found, empty, owner = settle(a)
    near = cv2.dilate(empty, np.ones((7, 7), np.uint8))
    for k, ((kind, text, _), (x0, y0, x1, y1)) in enumerate(zip(boxes(), found), 1):
        zone = np.s_[y0 - reach:y1 + reach, max(0, x0 - 2 * PX):x1 + 2 * PX]
        area, own = a[zone], owner[zone]
        red = area[..., 0].astype(float)
        dark = red < 0.65 * np.median(red)
        n, label = cv2.connectedComponents(dark.astype(np.uint8), connectivity=8)
        count = lambda where: np.bincount(label[where], minlength=n)
        size, here, others, print_ = count(dark), count(dark & (own == k)), count(dark & (own > 0) & (own != k)), count(dark & (near[zone] > 0))
        keep = (here > 0) & (here > others) & (print_ < 0.7 * size)
        # an i-dot that floats above the box belongs to the stroke right under it, unless the printed text is near
        for c in np.flatnonzero((here == 0) & (others == 0) & (size > 12) & (size < 250)):
            rows, columns = np.nonzero(label == c)
            m = 2 * PX
            around = np.s_[max(0, rows.min() - m):rows.max() + m, max(0, columns.min() - m):columns.max() + m]
            keep[c] = not empty[zone][around].any() and (keep & (here > 0))[np.unique(label[around])].any()
        keep[0] = False
        mine = keep[label] & dark
        if mine.sum() <= 0.003 * (own == k).sum():
            continue
        clean = area.copy()
        other = cv2.dilate((dark & ~mine).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~cv2.dilate(mine.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        clean[other] = np.median(area[~dark], axis=0)
        (t, b), (l, r) = (np.flatnonzero(mine.any(axis))[[0, -1]] for axis in (1, 0))
        image = Image.fromarray(clean[max(0, t - PAD):b + PAD, max(0, l - PAD):r + PAD])
        out.append(dict(kind=kind, text=text, image=image, touches=int((mine & (empty[zone] > 0)).sum())))
    return out


if __name__ == "__main__":
    draw().save(Path(__file__).parent / "sheet.pdf", resolution=12 * 25.4, quality=95)
