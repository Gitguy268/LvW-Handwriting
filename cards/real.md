---
license: cc-by-4.0
language:
- en
task_categories:
- image-to-text
tags:
- ocr
- handwriting
- htr
size_categories:
- n<1K
pretty_name: LvW Handwriting 2026
configs:
- config_name: lines
  data_files:
  - split: test
    path: lines/test-*.parquet
  default: true
- config_name: words
  data_files:
  - split: test
    path: words/test-*.parquet
- config_name: six_words
  data_files:
  - split: test
    path: six_words/test-*.parquet
- config_name: six_sentences
  data_files:
  - split: test
    path: six_sentences/test-*.parquet
---

# LvW Handwriting 2026

One page of my own handwriting, photographed in December 2026: the alphabet and a few English sentences. I cut it into 14 lines and 84 words and letter pairs, each with its text. It is small on purpose: a real page to test OCR on, and the source for the 9,000 images in [LvW-Handwriting-PenGPT](https://huggingface.co/datasets/Lucasgitguy-co/LvW-Handwriting-PenGPT).

![The page](page.png)

```python
from datasets import load_dataset
lines = load_dataset("Lucasgitguy-co/LvW-Handwriting-2026", "lines", split="test")
print(lines[3]["text"])       # I love labradors; sometimes They stink real
print(lines[3]["corrected"])  # I love Labradors; sometimes they stink real
```

| Config | Images | What |
|---|---|---|
| `lines` | 14 | 3 alphabet rows and 11 lines of text; ink from other lines is masked out |
| `words` | 84 | 26 letter pairs and 58 words, with their `box` on the page |
| `six_words` | 368 | words from six sheets by six writers |
| `six_sentences` | 17 | sentences from the same sheets |

`text` is what the pen wrote, capitals included. `corrected` has normal capitals. My lowercase l is a small L and my lowercase f a small F, as the alphabet rows show, so those are labelled l and f. A T with its bar on top is labelled T, a crossed one t.

Three areas of the page are solid black: two I had crossed out before taking the photo, and my handwritten name.

## Six writers

![One of the sheets](six_pages/writer-5.jpg)

Six people, me included, copied the same 65 words and 4 sentences onto a printed sheet, and all six agreed to publish it. They are called `writer-1` to `writer-6`, in random order. A black box covers the name each of them wrote at the bottom. The straightened sheets are in [six_pages/](https://huggingface.co/datasets/Lucasgitguy-co/LvW-Handwriting-2026/tree/main/six_pages).

`prompt` is the printed word and `text` is what the pen wrote. They differ where someone left out a comma, wrote "LUKE" for "LUXE" or answered "OK" instead of copying the sentence. A shape that is a hand's own form of a letter counts as that letter. 29 boxes are left out: empty, crossed out, written over, hard to read, or with a printed letter touching the word. Two sentences where that happens are in, marked `touches_print`.

## Limits

- `lines` and `words` are one writer, one page, one pen and one photo. The six sheets are one page a writer.
- The only digits are 4 and 0.
- I labelled it with help from Claude and checked it by eye. Whether a letter is a capital is sometimes a judgement call.
- These words were the example for LvW-Handwriting-PenGPT. For a model trained on that set, this page is not an independent test.

## License

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit: Lucas Van De Weerd, https://github.com/Gitguy268/LvW-Handwriting. The code that made it is in that repository. Please don't use it to pass writing off as mine.
