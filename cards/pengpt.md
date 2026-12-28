---
license: cc0-1.0
language:
- nl
- en
task_categories:
- image-to-text
tags:
- ocr
- handwriting
- htr
- synthetic
size_categories:
- 1K<n<10K
pretty_name: LvW Handwriting PenGPT
configs:
- config_name: lines
  data_files:
  - split: train
    path: lines/train-*.parquet
  default: true
- config_name: pages
  data_files:
  - split: train
    path: pages/train-*.parquet
---

# LvW Handwriting PenGPT

8,000 lines and 1,000 short pages of Dutch and English in my handwriting, written by a model. [PenGPT](https://github.com/greydanus/pengpt) learned my hand from [one photographed page](https://huggingface.co/datasets/Lucasgitguy-co/LvW-Handwriting-2026) and wrote new sentences with it, pen stroke by pen stroke. I made it to train Ultimate OCR, which reads synthetic text well and real handwriting less well.

![New sentences in Dutch and English written by the model](sheet.png)

```python
from datasets import load_dataset
lines = load_dataset("Lucasgitguy-co/LvW-Handwriting-PenGPT", "lines", split="train")
print(lines[0]["text"])
lines[0]["image"]
```

| Config | Images | What |
|---|---|---|
| `lines` | 8,000 | one sentence of 3 to 9 words |
| `pages` | 1,000 | 3 to 6 lines, Dutch and English mixed; `text` has the line breaks |

Of the lines, 3,982 are Dutch and 4,018 English. 869 of them have numbers. `hand.json` holds the page's words as pen strokes, the form PenGPT-Local reads.

There is only a train split: every image is the same hand, so a held-out part would not tell you much.

## How it was made

1. InkSight traced the page into pen strokes; 75 words and letter pairs were good enough to use.
2. Copying the hand from a few words, as PenGPT-Local does, gave tidy print that was not mine: my L-shaped l and barred f were gone. So I fine-tuned PenGPT's 6.1M hand model on those words for 1,000 steps (10 minutes on an M4). The result is [PenGPT-local-LvW-0.1](https://huggingface.co/Lucasgitguy-co/PenGPT-local-LvW-0.1).
3. The sentences come from Common Voice's CC0 collections in Dutch and English. One line in ten has numbers, dates, times or prices.
4. TrOCR scored every word against its label, and a rule checked the final punctuation mark. A bad word was written again, up to six times. If it still failed, the line was dropped: 3,383 of 16,000 (21%, the same in both languages).
5. The strokes were drawn on made-up paper, with ruled lines, grids, shadow, blur, noise and JPEG artefacts. No pixels come from the photo.

## Limits

- One hand. It will not teach a model to read other people's handwriting by itself.
- The page has no digits except 4 and 0, so the other digits are the model's guess at how I write them.
- No accents, quotes, hyphens, apostrophes, colons or semicolons at the end of a word, or € signs. PenGPT was not trained to write them.
- The labels are not perfect. In 40 random lines I looked at, about 6 had a wrong, malformed or missing character. A stricter check by Claude, an AI model, on 27 December 2026 counted every doubtful letter and puts it at about 38%, from 100 lines. The word check accepts 90% of my real words with the right label and 6% with another word's label. With one letter of the label changed it still accepts 52%, so it will miss small spelling slips.
- No OCR model has been trained on it yet, so I can't say how much it helps.

## License

[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/): use it for anything, no credit needed. Please don't use it to pass writing off as mine. Sources and tools are listed in the [NOTICE](https://github.com/Gitguy268/LvW-Handwriting/blob/main/NOTICE).
