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

`text` is what the pen wrote, capitals included. `corrected` has normal capitals. My lowercase l is a small L and my lowercase f a small F, as the alphabet rows show, so those are labelled l and f. A T with its bar on top is labelled T, a crossed one t.

Three areas of the page are solid black: two I had crossed out before taking the photo, and my handwritten name.

## Limits

- One writer, one page, one pen, one photo.
- The only digits are 4 and 0.
- I labelled it with help from Claude and checked it by eye. Whether a letter is a capital is sometimes a judgement call.
- These words were the example for LvW-Handwriting-PenGPT. For a model trained on that set, this page is not an independent test.

## License

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit: Lucas Van De Weerd, https://github.com/Gitguy268/LvW-Handwriting. The code that made it is in that repository. Please don't use it to pass writing off as mine.
