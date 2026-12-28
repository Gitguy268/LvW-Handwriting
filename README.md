<div align="center">

# LvW Handwriting

Real handwriting by six writers, and 22,200 new images that models wrote in their hands, for training OCR.

[Six hands (CC0)](https://huggingface.co/datasets/Lucasgitguy-co/LvW-Handwriting-Six-Hands) · [My hand (CC0)](https://huggingface.co/datasets/Lucasgitguy-co/LvW-Handwriting-PenGPT) · [Real page (CC BY 4.0)](https://huggingface.co/datasets/Lucasgitguy-co/LvW-Handwriting-2026) · [Use it](#use-it) · [How it was made](#how-it-was-made) · [Limits](#limits)

[![CI](https://github.com/Gitguy268/LvW-Handwriting/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/LvW-Handwriting/actions/workflows/ci.yml)
![Languages](https://img.shields.io/badge/languages-Dutch_and_English-informational)
![Data](https://img.shields.io/badge/data-CC0_and_CC_BY_4.0-blue)

![Top: three lines of the photographed page. Below: new sentences written by the model](samples/sheet.png)

</div>

| Dataset | Images | License |
|---|---|---|
| [LvW-Handwriting-Six-Hands](https://huggingface.co/datasets/Lucasgitguy-co/LvW-Handwriting-Six-Hands) | 12,000 lines and 1,200 pages, written by PenGPT in six hands; 3,661 lines are also in a stricter `checked` part | CC0 1.0 |
| [LvW-Handwriting-PenGPT](https://huggingface.co/datasets/Lucasgitguy-co/LvW-Handwriting-PenGPT) | 8,000 lines and 1,000 pages, written by PenGPT in my hand | CC0 1.0 |
| [LvW-Handwriting-2026](https://huggingface.co/datasets/Lucasgitguy-co/LvW-Handwriting-2026) | the photographed page, 14 lines, 84 words and letter pairs | CC BY 4.0 |
| [scans/](scans), also in LvW-Handwriting-2026 | six sheets by six writers, 368 words and 17 sentences | CC BY 4.0 |

Two models wrote them, both Apache 2.0: [PenGPT-local-LvW-0.2](https://huggingface.co/Lucasgitguy-co/PenGPT-local-LvW-0.2) the six hands, [PenGPT-local-LvW-0.1](https://huggingface.co/Lucasgitguy-co/PenGPT-local-LvW-0.1) mine alone.

## Use it

```python
from datasets import load_dataset
six = load_dataset("Lucasgitguy-co/LvW-Handwriting-Six-Hands", "lines", split="train")
train = load_dataset("Lucasgitguy-co/LvW-Handwriting-PenGPT", "lines", split="train")
test = load_dataset("Lucasgitguy-co/LvW-Handwriting-2026", "lines", split="test")
```

[LvW-Handwriting-ocr6.zip](https://github.com/Gitguy268/LvW-Handwriting/releases/latest) has the same images in the folder layout [Ultimate OCR 6](https://github.com/Gitguy268/Ultimate-OCR-6) trains on: `train.jsonl`, `pages.jsonl` and `test.jsonl`, each next to its images. It has no validation split; take that from another writer. LvW-Handwriting-Six-Hands-ocr6.zip in the same release is the six-hands set in that layout, with train.jsonl and pages.jsonl.

A few images are in [samples/](samples).

## The six sheets

![Six filled-in sheets, each with a black box over the name](samples/scans.jpg)

Six people, me included, copied the same 65 words and 4 sentences onto a printed sheet. All six agreed to publish it. They are called `writer-1` to `writer-6`, in random order, and a black box covers the name each of them wrote at the bottom.

| In `scans/` | |
|---|---|
| `pages/` | the six sheets, straightened |
| `words/`, `words.jsonl` | 368 words, each with the printed `prompt` and the `text` the pen wrote |
| `sentences/`, `sentences.jsonl` | 17 sentences |

`text` differs from `prompt` where someone left out a comma, wrote "LUKE" for "LUXE" or answered "OK" instead of copying the sentence. A shape that is a hand's own form of a letter counts as that letter, such as a small L for l. I left out 29 boxes: empty, crossed out, written over, hard to read, or with a printed letter touching the word. Two sentences where that happens are in, marked `touches_print`.

[scans.py](scans.py) made the folder from the photos, and [sheet.py](sheet.py) finds the boxes. The photos are not published, because they show the names.

## The six written hands

![Two new sentences in each of the six hands](samples/six.png)

A 2M-parameter model learned the six hands from 315 traced words, 42 to 61 for each hand, and wrote new sentences. I tested it on ten words of each person that it had not seen. Its writing came closest to the right person's own writing of that word 64% of the time, against 17% to 25% for guessing. The [model card](https://huggingface.co/Lucasgitguy-co/PenGPT-local-LvW-0.2) has the whole test.

Of 32,500 lines written, 57% passed the check below. The set has 2,000 lines and 200 pages for each hand; 5,171 lines are Dutch and 6,829 English, and 256 have an accent.

## How it was made

This is how the images in my own hand were made. The six hands went the same way, from step 2 on, starting from [PenGPT-Local](https://github.com/Gitguy268/PenGPT-Local) 2.1 instead of the 6.1M model.


1. [prepare.py](prepare.py) takes the photo out of the PDF, covers three areas, cuts out the lines and words listed in [page.py](page.py), and traces the words into pen strokes with InkSight. 75 of 84 traces were good enough.
2. [finetune.py](finetune.py) teaches PenGPT's 6.1M hand model this hand. PenGPT-Local can copy a hand without training, and I tried that first. It wrote tidy print that was not mine: my L-shaped l and barred f were gone. After 1,000 steps on an M4 they were there, also in words that are not on the page.
3. [texts.py](texts.py) picks the sentences: 45% Dutch, 45% English, 10% with numbers.
4. [generate.py](generate.py) writes them, checks each word with [reader.py](reader.py), and draws the images. Of 16,000 lines, 21% had a word that stayed unreadable after six tries, and were dropped.
5. [package.py](package.py) builds the two datasets and the zip.

<details>
<summary>Commands</summary>

You need [PenGPT-Local](https://github.com/Gitguy268/PenGPT-Local) with its photo tools installed, `hand.pt` from [PenGPT's release](https://github.com/greydanus/pengpt/releases/tag/models-2026-11-16), and the word bank that PenGPT-Local's `tools/distill.py` makes.

```sh
export PENGPT=~/PenGPT-local
python prepare.py page.pdf --out data/real
python finetune.py --hand data/real/hand.json --teacher hand.pt --bank distill.hand.parquet --out data/lvw.npz
python generate.py --model data/lvw-1000.pt --text data/text --out data/pengpt
python check.py data/real data/pengpt
python package.py --real data/real --synthetic data/pengpt --out dist
```

For the six hands, with `writer-1.json` to `writer-6.json` as the traced words:

```sh
python finetune.py --hand writer-?.json --teacher clone.pt --bank all.hand.parquet --bank_scale 1 --lr 1e-3 --out data/six.npz
python generate.py --model data/six-1500.pt --text data/text --out data/six --hand writer-1 writer-2 writer-3 writer-4 writer-5 writer-6 \
  --accents --lines 12000 --pages 1200 --spare 2.2
python check.py data/six
python package.py --six data/six --out dist-six
```

`data/text` holds `nl.txt` and `en.txt`, the Common Voice files linked in [texts.py](texts.py). The page's PDF is not published, because it shows what the black boxes cover. finetune.py runs 1,500 steps and saves at 500, 1,000 and 1,500; I used 1,000, which is `lvw.pt` in the published model.

</details>

<details>
<summary>How words are checked</summary>

TrOCR-small reads English, so asking it to transcribe each word exactly rejected two thirds of the Dutch ones. reader.py asks a different question: how much likelier does the ink make the label, compared with the same label and an empty page? Measured on 49 of my real words, for the images in my hand:

| Label given | Accepted |
|---|---|
| the right one | 90% |
| the right one with one letter changed | 52% |
| another word from the page | 6% |

So it catches wrong and unreadable words, and misses about half of the one-letter slips. For the six hands I made it stricter: TrOCR gets a smaller image, and the label must also read at least as well as the same word with a letter doubled or left out. Slips that are words themselves don't count, because TrOCR prefers "en" to "een" and would have thrown out most sentences with "een". On 295 real words by the six writers:

| Label given | Before | Now |
|---|---|---|
| the right one | 93% | 85% |
| one letter changed | 42% | 16% |
| one letter doubled | 34% | 11% |
| one letter left out | 33% | 16% |

 TrOCR also overlooks full stops, so generate.py checks the last mark of a word by its place and size. It also checks that a number is wide enough for its digits, because the model tends to write 22 as a single 2.

</details>

## Limits

- Six writers with one sheet each, and one page of mine. More real pages would help more than more copies.
- In the images in my hand alone, every digit but 4 and 0 is PenGPT's guess.
- No quotes, hyphens, apostrophes or € signs in the written images. Accents are only in the six-hands set.
- The real page is also the example the model learned from, so it is not an independent test for an OCR model trained on the written images.
- The labels of the written images are not perfect. In 40 random lines in my hand, about 6 had a wrong, malformed or missing character. For the six hands it was about 31 of 240, most of them in the hands of writer 1 and 2. On 27 December 2026 Claude, an AI model, judged 100 lines of each set more strictly, counting every doubtful letter: about 38% in my hand and 33% in the six hands, and 16% in `checked`. Those 3,661 lines are the ones two more OCR models agreed with ([checked-six.txt](checked-six.txt)). The same filter in my hand left 20%, too many to publish as a better set.
- No OCR model has been trained on this yet.

## License

The written images, their labels and `hand.json` are [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The photo, the six sheets and their crops are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), credit Lucas Van De Weerd. The code is [Apache 2.0](LICENSE). [NOTICE](NOTICE) lists every source. Please don't use any of it to pass writing off as mine.
