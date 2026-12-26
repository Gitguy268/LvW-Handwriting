"""Teach a PenGPT hand model more hands, one hand.json each, named after its file.

Three quarters of every batch is these hands, in equal parts; the rest is words the model knows in other hands (PenGPT-Local's distilled
bank), so it keeps spelling words the pages do not have.

PENGPT=~/PenGPT-local python finetune.py --hand data/real/lvw.json --teacher hand.pt --bank distill.hand.parquet --out lvw.npz
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

PENGPT = Path(os.environ.get("PENGPT", "~/PenGPT-local")).expanduser()
sys.path[:0] = [str(PENGPT / "inference"), str(PENGPT)]
import pen as mini
import pengpt as P
from strokes import read_strokes, to_points

BANK_SCALE = 1.108  # distill.py enlarged the bank by this much over what the model itself writes


def short(X, Y, pad):
    """Cut the padding after the longest word, to a multiple of 32: few different shapes keep MPS from compiling each step anew."""
    n = -(-int((X != pad).sum(1).max()) // 32) * 32
    return X[:, :n], Y[:, :n]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hand", required=True, type=Path, nargs="+")
    p.add_argument("--teacher", required=True)
    p.add_argument("--bank", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--share", type=float, default=0.75, help="part of each batch that is these hands")
    p.add_argument("--hold", type=int, default=0, help="keep this many words of every hand out of training and report the loss on them")
    p.add_argument("--bank_scale", type=float, default=BANK_SCALE, help="1 for a model that was trained on the bank")
    args = p.parse_args()
    torch.manual_seed(0)
    device = P.resolve_device("auto")
    model, ds, cfg, ckpt = P.load_for_sampling(args.teacher, device)
    raw = torch.load(args.teacher, map_location="cpu", weights_only=True)
    old, names = len(ckpt["sources"]), [f.stem for f in args.hand]
    sources = list(ckpt["sources"]) + names
    table = model.source_emb.weight.data
    model.source_emb = torch.nn.Embedding.from_pretrained(torch.cat([table, table[1:].mean(0, keepdim=True).expand(len(names), -1)]), freeze=False)
    model.cfg.n_sources, model.cfg.source_dropout = len(sources), 0.0  # always told whose hand it is

    texts, points, ids, held, rng = [], [], [], {}, np.random.default_rng(0)
    for k, (name, file) in enumerate(zip(names, args.hand), old):
        words = json.loads(file.read_text(encoding="utf-8"))["words"]
        words = [(w["text"], to_points([np.asarray(s, float) for s in w["strokes"] if len(s)])) for w in (words[i] for i in rng.permutation(len(words)))]
        if args.hold:
            X, C, Y = (torch.stack(t).to(device) for t in list(zip(*[ds.make_item(ds.stroke_tok.encode_word(q), ds.encode_text(t)) for t, q in words[:args.hold]]))[:3])
            X, Y = short(X, Y, ds.stroke_tok.PAD)
            held[name] = X, C, Y, torch.full((len(X),), k, device=device)
        texts += [t for t, _ in words[args.hold:]]
        points += [q for _, q in words[args.hold:]]
        ids += [k] * (len(words) - args.hold)
    mine, bank = np.array(ids), read_strokes(args.bank)
    known = {s: i for i, s in enumerate(ckpt["sources"])}
    rows = [r for r in bank if r["writer"] in known]
    for i in rng.choice(len(rows), 20_000, replace=False):
        r = rows[i]
        q = to_points(r["strokes"])
        q[:, :2] /= args.bank_scale
        texts.append(r["label"]), points.append(q), ids.append(known[r["writer"]])
    each = args.share / len(names) / np.bincount(mine, minlength=len(sources)).clip(1)[mine]
    weight = np.r_[each, np.full(len(texts) - len(mine), (1 - args.share) / (len(texts) - len(mine)))]
    data = P.PenDataset(points, texts, np.arange(len(texts)), ds.stroke_tok, ds.told, cfg, source_ids=ids, weights=weight, sources=sources)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    model.train()
    t, batches = time.time(), P.infinite_batches(data, args.batch, seed=1)
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1, step / 20) * (1 - 0.9 * step / args.steps)
        x, c, y, w = next(batches)
        x, y, c, w = (v.to(device) for v in (*short(x, y, ds.stroke_tok.PAD), c, w))
        loss = model(x, c, y, w)[1]
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 50 == 0 or step == 1:
            print(f"step {step} loss {loss.item():.3f} {time.time() - t:.0f}s", flush=True)
        if held and (step % 100 == 0 or step == 1):
            model.eval()
            with torch.no_grad():
                losses = {n: model(*b)[1].item() for n, b in held.items()}
            model.train()
            print(f"held out at {step}: {np.mean(list(losses.values())):.3f} | " + " ".join(f"{v:.3f}" for v in losses.values()), flush=True)
        if step % 500 == 0 or step == args.steps:
            raw["model"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            raw["model_config"]["n_sources"], raw["sources"] = len(sources), sources
            stem = f"{Path(args.out).with_suffix('')}-{step}"
            torch.save(raw, stem + ".pt")
            mini.export(stem + ".pt", stem + ".npz", bits=None)
            print("->", stem + ".npz", flush=True)


if __name__ == "__main__":
    main()
