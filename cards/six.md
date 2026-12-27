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
- 10K<n<100K
pretty_name: LvW Handwriting Six Hands
configs:
- config_name: lines
  data_files:
  - split: train
    path: lines/train-*.parquet
  default: true
- config_name: checked
  data_files:
  - split: train
    path: checked/train-*.parquet
- config_name: pages
  data_files:
  - split: train
    path: pages/train-*.parquet
---

# LvW Handwriting Six Hands

12,000 lines and 1,200 short pages of Dutch and English in six people's handwriting, written by a model. Each hand has 2,000 lines and 200 pages. I made it to train OCR on more than one hand.

![Two new sentences in each of the six hands](sheet.png)

```python
from datasets import load_dataset
lines = load_dataset("Lucasgitguy-co/LvW-Handwriting-Six-Hands", "lines", split="train")
print(lines[0]["writer"], lines[0]["text"])
lines[0]["image"]
```

| Config | Images | What |
|---|---|---|
| `lines` | 12,000 | one sentence of 3 to 9 words |
| `checked` | 3,661 | the lines whose label two more OCR models agree with; about half as many mistakes |
| `pages` | 1,200 | 3 to 6 lines by one writer, Dutch and English mixed; `text` has the line breaks |

`writer` is `writer-1-pengpt` to `writer-6-pengpt`. The same numbers are used for the [real sheets](https://huggingface.co/datasets/Lucasgitguy-co/LvW-Handwriting-2026) the hands come from. Of the lines, 5,171 are Dutch and 6,829 English, 1,220 have numbers and 256 have a letter with an accent.

`checked` was added on 27 December 2026. It has fewer Dutch lines (1,004 of 3,661) and is uneven: 1,188 lines by writer 5, 676 by writer 1, 652 by writer 6, 546 by writer 4, 361 by writer 3 and 238 by writer 2.

There is only a train split. To test on a hand the training set does not have, leave one writer out.

## How it was made

1. Six people, me included, copied 65 words and 4 sentences onto a printed sheet. All six agreed to a public model of their hand and to this dataset.
2. InkSight traced the words into pen strokes. 315 of 368 were good enough, 42 to 61 for each hand.
3. [PenGPT-local-LvW-0.2](https://huggingface.co/Lucasgitguy-co/PenGPT-local-LvW-0.2) learned the six hands from those strokes and wrote new sentences with them.
4. The sentences come from Common Voice's CC0 collections in Dutch and English. One line in ten has numbers, dates, times or prices. No sentence is in twice.
5. TrOCR scored every word against its label, and rules checked the final punctuation mark, accents and the width of numbers. A bad word was written again, up to six times. If it still failed, the line was dropped: of 32,500 lines written, 57% stayed, 49% of the Dutch ones and 64% of the English ones.
6. The strokes were drawn on made-up paper, with ruled lines, grids, shadow, blur, noise and JPEG artefacts. No pixels come from the scans.

## Limits

- Six hands from one sheet each. The model fills in letters, capitals and digits that a sheet does not show, so those are its guess.
- It has letters, digits, `. , : ! ?` and Dutch and French accents such as é, ë and ï. There are no quotes, hyphens, apostrophes or € signs.
- TrOCR reads English, so it dropped more Dutch lines. Words that are hard to read were dropped too, so these images are easier than real handwriting.
- The labels are not perfect. Claude, an AI model, compared 100 random lines with their labels without knowing which ones were in `checked`, and counted every doubtful letter as a mistake. 8 of 50 lines from `checked` had one, and 20 of 50 other lines. That puts `lines` at about 33% and `checked` at about 16%, with a wide margin because the sample is small. An earlier and milder look at 240 random lines found 31 (13%).
- `checked` needs two fine-tuned OCR models, one based on Xiaomi-OCR-0 and one on LightOnOCR-3-0.8B, to read the label exactly and to prefer it to spellings one letter off. It also drops many good lines, mostly the harder ones to read. Only the lines were checked this way; the pages have the old check.
- No OCR model has been trained on it yet, so I can't say how much it helps.

## License

[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/): use it for anything, no credit needed. Please don't use it to pass writing off as anyone's. Sources and tools are listed in the [NOTICE](https://github.com/Gitguy268/LvW-Handwriting/blob/main/NOTICE).
