"""Lay out the two Hugging Face datasets and the release zip (Ultimate OCR's train.jsonl / test.jsonl layout).

python package.py --real data/real --synthetic data/pengpt --out dist
python package.py --six data/six --out dist-six        # also writes the lines of checked-six.txt as their own config
"""
import argparse
import json
from pathlib import Path
import shutil
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).parent


def rows(folder, name):
    return [json.loads(line) for line in (folder / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def parquet(folder, records, path, shard=2000):
    """Images inside Parquet, in the form Hugging Face's viewer and `datasets` read as images."""
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = [records[i:i + shard] for i in range(0, len(records), shard)]
    for k, part in enumerate(parts):
        columns = {"image": [{"bytes": (folder / r["image"]).read_bytes(), "path": Path(r["image"]).name} for r in part]}
        columns |= {key: [r[key] for r in part] for key in part[0] if key != "image"}
        table = pa.table(columns)
        features = {"image": {"_type": "Image"}}
        kinds = {"bool": "bool", "int64": "int64", "string": "string"}
        for f in table.schema:
            if f.name != "image":
                inner = {"dtype": kinds.get(str(f.type), "int64"), "_type": "Value"}
                features[f.name] = {"feature": {"dtype": kinds.get(str(f.type.value_type)), "_type": "Value"}, "_type": "List"} if pa.types.is_list(f.type) else inner
        table = table.replace_schema_metadata({"huggingface": json.dumps({"info": {"features": features}})})
        pq.write_table(table, path.parent / f"{path.name}-{k:05}-of-{len(parts):05}.parquet", row_group_size=100, compression="none")


def ocr6(path, splits):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for split, folder, records in splits:
            z.writestr(f"{split}.jsonl", "".join(json.dumps({**r, "image": f"{split}/{Path(r['image']).name}"}, ensure_ascii=False) + "\n" for r in records))
            for r in records:
                z.write(folder / r["image"], f"{split}/{Path(r['image']).name}")
        z.write(HERE / "NOTICE", "NOTICE")
    for f in sorted(path.parent.rglob("*")):
        if f.is_file():
            print(f"{f.stat().st_size / 1e6:8.1f} MB  {f.relative_to(path.parent)}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--real", type=Path)
    p.add_argument("--synthetic", type=Path)
    p.add_argument("--six", type=Path, help="only the images in the six hands")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.six:
        made = args.out / "LvW-Handwriting-Six-Hands"
        for name in ("lines", "pages"):
            parquet(args.six, rows(args.six, name), made / name / "train")
        checked = set((HERE / "checked-six.txt").read_text().split())
        parquet(args.six, [r for r in rows(args.six, "lines") if Path(r["image"]).stem in checked], made / "checked" / "train")
        shutil.copy(HERE / "samples" / "six.png", made / "sheet.png")
        shutil.copy(HERE / "cards" / "six.md", made / "README.md")
        ocr6(args.out / "LvW-Handwriting-Six-Hands-ocr6.zip", [("train", args.six, rows(args.six, "lines")), ("pages", args.six, rows(args.six, "pages"))])
        return
    real, made = args.out / "LvW-Handwriting-2026", args.out / "LvW-Handwriting-PenGPT"
    for name in ("lines", "words"):
        parquet(args.real, rows(args.real, name), real / name / "test")
    shutil.copy(args.real / "page.png", real / "page.png")
    for name in ("lines", "pages"):
        parquet(args.synthetic, rows(args.synthetic, name), made / name / "train")
    shutil.copy(args.real / "hand.json", made / "hand.json")
    shutil.copy(HERE / "samples" / "written.png", made / "sheet.png")
    for folder, card in ((real, "real.md"), (made, "pengpt.md")):
        shutil.copy(HERE / "cards" / card, folder / "README.md")
    test = [r for r in rows(args.real, "lines") if r["category"] == "line"]
    ocr6(args.out / "LvW-Handwriting-ocr6.zip", [("train", args.synthetic, rows(args.synthetic, "lines")), ("pages", args.synthetic, rows(args.synthetic, "pages")), ("test", args.real, test)])


if __name__ == "__main__":
    main()
