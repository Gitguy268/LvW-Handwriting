"""Write the sentences in the copied hand, read every word back, render, and save the dataset. Chunks already on disk are skipped.

PENGPT=~/PenGPT-local python generate.py --model lvw-1000.pt --text data/text --out data/pengpt --lines 8000 --pages 1000

With more than one --hand every hand writes an equal share, a page is in one hand, and --accents adds sentences with accented letters.
"""
import argparse
import collections
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import random
import re
import sys
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PENGPT = Path(os.environ.get("PENGPT", "~/PenGPT-local")).expanduser()
sys.path[:0] = [str(Path(__file__).parent), str(PENGPT / "inference"), str(PENGPT)]
import pen as mini
import texts

ATTEMPTS, CHUNK = 6, 500
XHEIGHT = 0.123  # model units


class Writer:
    """The fine-tuned model writing many single words at once, as PenGPT-Local's tools/distill.py does."""

    def __init__(self, checkpoint):
        import torch
        import pengpt
        self.torch, self.device = torch, pengpt.resolve_device("auto")
        self.model, self.data, self.cfg, ckpt = pengpt.load_for_sampling(checkpoint, self.device)
        self.hands = list(ckpt["sources"])

    def write(self, words, hand, temperature, seed, batch=512):
        """Pen points for each word, in order; empty where the pen did not finish."""
        torch, st, out = self.torch, self.data.stroke_tok, [None] * len(words)
        order = sorted(range(len(words)), key=lambda i: len(words[i]))  # words of one length finish together
        for k in range(0, len(order), batch):
            rows = order[k:k + batch]
            told = torch.from_numpy(np.stack([self.data.encode_text(words[i]) for i in rows])).to(self.device)
            begin = torch.full((len(rows), 1), st.BOS, device=self.device)
            with torch.no_grad():
                most = min(self.cfg.max_seq_length - 1, 20 + 24 * max(len(words[i]) for i in rows))  # real words take 10 tokens a letter, 18 at most
                new = self.model.generate(begin, told, most, temperature=temperature, top_k=5, end_token=st.END, pad_token=st.PAD,
                                          source=torch.full((len(rows),), self.hands.index(hand), device=self.device),
                                          generator=torch.Generator(self.device).manual_seed(seed + k))
            for i, tokens in zip(rows, new[:, 1:].cpu().numpy()):
                end = np.flatnonzero(tokens == st.END)
                whole = len(end) and not (tokens[:end[0]] == st.WORD).any()
                out[i] = tidy(words[i], st.decode_word(tokens[:end[0]])) if whole else np.zeros((0, 3))
        return out


def tidy(word, points):
    """The model likes to end "to" with a dot. If the label ends in no mark, lift the pen before a last dot."""
    cuts = list(mini.strokes(points)) if len(points) else []
    if len(cuts) > 1 and word[-1] not in ".,!?ij":
        start, end = cuts[-1]
        last, edge = points[start:end, :2], points[:start, 0].max()
        if np.ptp(last, axis=0).max() < 0.03 and last[:, 1].max() > -0.1 and last[:, 0].mean() > edge - 0.03:
            return points[:start]
    return points


def plain(word):
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c)).translate({216: "O", 248: "o"})


def seed_of(*key):
    return int.from_bytes(hashlib.sha256("|".join(map(str, key)).encode()).digest()[:4], "big")


def marked(word, points):
    """TrOCR overlooks punctuation: if the label ends in a mark, does the ink?"""
    if word[-1] not in ".,!?":
        return True
    strokes = [points[a:b, :2] for a, b in mini.strokes(points)]
    if len(strokes) < 2:
        return False
    last, edge = strokes[-1], np.concatenate(strokes[:-1])[:, 0].max()
    size, bottom = np.ptp(last, axis=0).max(), last[:, 1].max()  # y grows downwards, the baseline is 0 and an x-height is 0.123
    if word[-1] == ",":
        return bool(0.015 < size < 0.13 and bottom > 0 and last[:, 0].max() > edge)
    return bool(size < 0.05 and bottom > -0.05 and last[:, 0].mean() > edge - (0 if word[-1] == "." else 0.1))


def complete(word, points):
    """The model writes "22" as one 2 and TrOCR lets it pass: is a number wide enough for its digits? A 1 is narrow."""
    digits = [c for c in word if c.isdigit()]
    return len(digits) < 2 or np.ptp(points[:, 0]) / sum(0.4 if c == "1" else 1 for c in digits) > 0.08


def accented(word, points):
    """TrOCR cannot see an accent that is missing."""
    if word.isascii():
        return True
    from tools.accents import missing
    return not missing(word, points)


def ink(lines, first, writer, reader, hand):
    """Every line's words as pen points. A word that reads badly is written again, up to ATTEMPTS times; None marks a dropped line."""
    from tools.legible import picture
    todo = [(i, k) for i, (*_, text) in enumerate(lines) for k in range(len(text.split()))]
    done, tried = {}, collections.Counter()
    for attempt in range(ATTEMPTS):
        words = [lines[i][2].split()[k] for i, k in todo]
        drawn = writer.write(words, hand, (0.5, 0.4, 0.5, 0.3, 0.6, 0.4)[attempt], seed_of(first, attempt))
        inked = [n for n, p in enumerate(drawn) if len(p)]
        fine = dict(zip(inked, reader.readable([picture(drawn[n]) for n in inked], [plain(words[n]) for n in inked])))
        tried[attempt] += len(todo)
        done.update({todo[n]: drawn[n] for n in inked if fine[n] and marked(words[n], drawn[n]) and complete(words[n], drawn[n]) and accented(words[n], drawn[n])})
        todo = [key for key in todo if key not in done]
        if not todo:
            break
    return [[done[i, k] for k in range(len(t.split()))] if all((i, k) in done for k in range(len(t.split()))) else None
            for i, (*_, t) in enumerate(lines)], tried


def render(words_by_line, seed):
    """Pen strokes -> a photo-like page. Everything here is drawn: no pixels come from the real photo."""
    r, n = random.Random(seed), np.random.default_rng(seed)
    x = r.uniform(24, 42)  # x-height in pixels
    k, over = x / XHEIGHT, 2
    gap, wobble, step = r.uniform(0.13, 0.24), r.uniform(0.6, 2.2), r.uniform(0.42, 0.6)
    placed = []
    for i, words in enumerate(words_by_line):
        left = r.uniform(0, 0.15) if len(words_by_line) > 1 else 0
        placed += [p + [left, i * step, 0] for p in mini.layout(words, line_width=1e9, space=gap, wobble=wobble, seed=seed + i)]
    pts = np.concatenate(placed)[:, :2]
    margin = r.uniform(0.7, 1.4) * x
    lo = pts.min(0)
    w, h = (int(v) for v in np.ptp(pts, axis=0) * k + 2 * margin)
    paper = np.array(r.choice([(253, 253, 252), (250, 248, 240), (244, 245, 247), (255, 252, 240), (238, 236, 230)]))
    im = Image.new("RGB", (w * over, h * over), tuple(int(v) for v in paper))
    d, marks = ImageDraw.Draw(im), [f"xheight={x:.0f}px"]
    base = [(i * step - lo[1]) * k + margin for i in range(len(words_by_line))]
    kind = r.random()
    if kind < 0.35:
        line, every = (190, 206, 230), step * k if kind < 0.25 else 1.3 * x
        ys = np.arange(base[0] % every, h, every)
        for y in ys:
            d.line((0, y * over, w * over, y * over), fill=line, width=over)
        if kind >= 0.25:
            for u in np.arange(r.uniform(0, every), w, every):
                d.line((u * over, 0, u * over, h * over), fill=line, width=over)
        marks.append("ruled" if kind < 0.25 else "grid")
    colour = r.choice([(18, 18, 20)] * 5 + [(48, 48, 52), (24, 36, 98), (30, 52, 140)])
    width = r.uniform(0.11, 0.19) * x * over
    for p in placed:
        for a, b in mini.strokes(p):
            xy = [tuple(q) for q in ((p[a:b, :2] - lo) * k + margin) * over]
            t = width * r.uniform(0.92, 1.08)
            if len(xy) > 1:
                d.line(xy, fill=colour, width=max(1, round(t)), joint="curve")
            for u, v in (xy[0], xy[-1]):
                d.ellipse((u - t / 2, v - t / 2, u + t / 2, v + t / 2), fill=colour)
    im = im.resize((w, h), Image.LANCZOS)
    angle = r.uniform(-2, 2)
    im = im.rotate(angle, Image.BICUBIC, expand=True, fillcolor=tuple(int(v) for v in paper))
    marks.append(f"angle={angle:.2f}")
    if r.random() < 0.5:
        blur = r.uniform(0.3, 0.9)
        im = im.filter(ImageFilter.GaussianBlur(blur))
        marks.append(f"blur={blur:.2f}")
    a = np.asarray(im).astype(np.float32)
    if r.random() < 0.4:
        depth, turn = r.uniform(0.1, 0.4), r.uniform(0, 2 * np.pi)
        gy, gx = np.mgrid[0:1:a.shape[0] * 1j, 0:1:a.shape[1] * 1j]
        a *= (1 - depth * np.clip(0.5 + (gx - 0.5) * np.cos(turn) + (gy - 0.5) * np.sin(turn), 0, 1))[..., None]
        marks.append(f"shadow={depth:.2f}")
    noise = r.uniform(1, 6)
    a += n.normal(0, noise, a.shape[:2])[..., None]
    quality, buf = r.randint(50, 95), io.BytesIO()
    Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(buf, "JPEG", quality=quality)
    return buf.getvalue(), marks + [f"noise={noise:.1f}", f"jpeg={quality}"]


def row(lines, name, seed, marks, raw, model, writer):
    text, langs = "\n".join(t for *_, t in lines), {lang for lang, *_ in lines}
    return dict(image=name, text=text, corrected=text, language="nl+en" if len(langs) > 1 else langs.pop(), category=lines[0][1] if len(lines) == 1 else "page",
                split="train", writer=writer, page=Path(name).stem, source="PenGPT", license="CC0-1.0", verified=True, training_rights_verified=True,
                attribution="Lucas Van De Weerd", origin="https://github.com/Gitguy268/LvW-Handwriting", seed=seed, transforms=marks + [f"model={model}"],
                sha256=hashlib.sha256(raw).hexdigest())


def draw(job):
    return render(*job)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--text", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lines", type=int, default=8000)
    p.add_argument("--pages", type=int, default=1000)
    p.add_argument("--hand", nargs="+", default=["lvw"])
    p.add_argument("--accents", action="store_true")
    p.add_argument("--spare", type=float, default=1.6, help="line up this many times the lines needed, since some are dropped; writing stops at enough")
    args = p.parse_args()
    digest = hashlib.sha256(Path(args.model).read_bytes()).hexdigest()[:12]
    r = random.Random(7)
    sizes = [r.randint(3, 6) for _ in range(args.pages)]
    share = len(args.hand)
    if args.lines % share or args.pages % share:
        raise SystemExit("--lines and --pages must divide by the number of hands")
    need = {h: args.lines // share + sum(sizes[i::share]) for i, h in enumerate(args.hand)}
    lines = texts.choose(args.text, int(sum(need.values()) * args.spare), accents=args.accents)
    (args.out / "ink").mkdir(parents=True, exist_ok=True)
    good, tried, total = {h: [] for h in args.hand}, collections.Counter(), collections.Counter()
    from reader import Reader
    writer = None
    for first in range(0, len(lines), CHUNK):
        hand = min(args.hand, key=lambda h: len(good[h]) - need[h])  # the hand that still needs the most
        if len(good[hand]) >= need[hand]:
            break
        said = hashlib.sha256("\n".join(t for *_, t in lines[first:first + CHUNK]).encode()).hexdigest()[:8]  # another --lines or --spare picks other sentences
        path = args.out / "ink" / f"{digest}-{first:05}-{hand}-{said}.pkl"
        if not path.exists():
            if writer is None:
                said_often = collections.Counter(w for f in ("nl", "en") for w in re.findall(r"[^\W\d_]+", (args.text / f"{f}.txt").read_text(encoding="utf-8").lower()))
                writer, reader = Writer(args.model), Reader({plain(w) for w, n in said_often.items() if n > 2})
            path.with_suffix(".tmp").write_bytes(pickle.dumps(ink(lines[first:first + CHUNK], first, writer, reader, hand)))
            path.with_suffix(".tmp").replace(path)
        words, tries = pickle.loads(path.read_bytes())
        tried.update(tries)
        total.update(lang for lang, *_ in lines[first:first + CHUNK])
        good[hand] += [(line, w) for line, w in zip(lines[first:first + CHUNK], words) if w and all(map(complete, line[2].split(), w))]
        print(f"{first + len(words)}/{len(lines)} lines, kept {({h: len(g) for h, g in good.items()})}, words tried {dict(tried)}", flush=True)
    kept = collections.Counter(line[0] for g in good.values() for line, _ in g)
    print("kept by language", {k: f"{kept[k]}/{total[k]} = {kept[k] / total[k]:.0%}" for k in total})
    if any(len(good[h]) < need[h] for h in args.hand):
        raise SystemExit(f"only {({h: len(g) for h, g in good.items()})} lines kept, need {need}: raise --spare")
    rest = {h: iter(g) for h, g in good.items()}
    turn = lambda i: args.hand[i % share]
    jobs = [("lines", [next(rest[turn(i)])]) for i in range(args.lines)] + [("pages", [next(rest[turn(i)]) for _ in range(n)]) for i, n in enumerate(sizes)]
    with multiprocessing.get_context("spawn").Pool(6) as pool:
        for kind in ("lines", "pages"):
            (args.out / kind).mkdir(exist_ok=True)
            groups = [group for k, group in jobs if k == kind]
            seeds = [seed_of(kind, i) for i in range(len(groups))]
            drawn = pool.imap(draw, [([w for _, w in group], seed) for group, seed in zip(groups, seeds)], chunksize=8)
            with open(args.out / f"{kind}.jsonl", "w", encoding="utf-8") as f:
                for i, (group, seed, (raw, marks)) in enumerate(zip(groups, seeds, drawn)):
                    name = f"{kind}/{i:05}.jpg"
                    (args.out / name).write_bytes(raw)
                    print(json.dumps(row([line for line, _ in group], name, seed, marks, raw, digest, turn(i) + "-pengpt"), ensure_ascii=False), file=f)
            print(kind, len(groups), flush=True)


if __name__ == "__main__":
    main()
