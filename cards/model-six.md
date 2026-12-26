---
license: apache-2.0
library_name: pengpt
language:
- nl
- en
base_model: Lucasgitguy-co/PenGPT-Local
datasets:
- Lucasgitguy-co/LvW-Handwriting-2026
tags:
- handwriting
- handwriting-generation
- pen-strokes
- vector-graphics
- numpy
- onnx
- openvino
- mlx
- gguf
- offline
---

# PenGPT Local LvW 0.2

A 2M-parameter model that writes Dutch and English in six people's handwriting, as pen strokes. It is [PenGPT-Local 2.1](https://huggingface.co/Lucasgitguy-co/PenGPT-Local), trained further on six [filled-in sheets](https://huggingface.co/datasets/Lucasgitguy-co/LvW-Handwriting-2026). One of the six is mine. The other five agreed to the scans, this model and the [dataset](https://huggingface.co/datasets/Lucasgitguy-co/LvW-Handwriting-Six-Hands) it wrote.

![The same two sentences in each of the six hands](./sample.png)

[Version 0.1](https://huggingface.co/Lucasgitguy-co/PenGPT-local-LvW-0.1) is a larger model that only writes in my hand, trained on another page.

## Use it

```sh
pip install numpy
curl -fLO https://huggingface.co/Lucasgitguy-co/PenGPT-local-LvW-0.2/resolve/main/six.npz
curl -fLO https://huggingface.co/Lucasgitguy-co/PenGPT-local-LvW-0.2/resolve/main/pen.py
python pen.py write "Morgen gaan we fietsen, als het niet regent!" --model six.npz --writer writer-3 --temperature 0.4 --top_k 5 --out note.svg
```

The hands are `writer-1` to `writer-6`, in random order. A new `--seed` writes the text again a little differently. `--page` adds ruled paper and `--gcode` saves a file for a pen plotter.

| Format | Files | Runs with |
|---|---|---|
| numpy | `six.npz` | `pen.py` |
| safetensors | `model.safetensors`, `config.json`, `tokenizer.json` | `pen.py --model config.json` |
| GGUF | `gguf/six-f32.gguf` | `pen.py` with `pip install gguf`; llama.cpp and Ollama can't run it |
| PyTorch | `six.pt` | `pengpt.py` in [PenGPT-Local](https://github.com/Gitguy268/PenGPT-Local) |
| ONNX, OpenVINO, MLX | `onnx/`, `openvino/`, `mlx/` | `backends.py --runtime onnx`, `openvino` or `mlx` |

## Tested

All six people wrote the same words. So I kept ten words of each person out of the training, let the model write them in that person's hand three times, and checked whose real writing of that word came closest.

| Trained how | Closest to the right person | Readable by TrOCR |
|---|---|---|
| PenGPT-Local 2.1, learning only a style | 47% | 72% |
| this model's recipe, 500 steps | 51% | 76% |
| 1,000 steps | 59% | 77% |
| 1,500 steps, the one I used | 64% | 72% |
| PenGPT's 6.1M model, 1,500 steps | 16% | 78% |

135 tries for each row, among four to six people, so guessing gives 17% to 25% and a few percent of difference is noise. I picked the row after seeing these numbers. The published model was then trained on all words, so it has no held-out score of its own.

Accents: 368 of 426 words (86%) have the right mark in the right place, checked by a script. The sheets have no accents, so these come from PenGPT-Local.

Formats: safetensors, npz, GGUF, ONNX, OpenVINO and MLX make the same pen moves as PyTorch, 30 of 30 texts in the six hands. 8-bit copies wrote differently, so they are not here.

Not tested: how well people can tell it from real writing, and whether it helps to train OCR.

## Training

1,500 steps of 48 words at a learning rate of 1e-3 on an Apple M4. Three quarters of each batch were words from the six sheets, 315 in total and 42 to 61 for each hand. The rest came from PenGPT-Local's own training words, so that it would not forget how to spell. The script is [finetune.py](https://github.com/Gitguy268/LvW-Handwriting/blob/main/finetune.py).

## Limits

- Each hand comes from one sheet. Letters, capitals and digits that are not on it are the model's guess.
- It learned about 50 words for each hand, so some words come out misspelled or with a sloppy letter. Try another seed.
- About one accented word in seven has a mark that is missing or misplaced. The ring on å often looks like a tick.
- It sometimes leaves out the last mark of a sentence, mostly an exclamation mark.
- The 1,900 hands of PenGPT-Local are still in the file. I only checked these six.

## License

[Apache 2.0](./LICENSE), like PenGPT by Sam Greydanus, which it is built on. [NOTICE](./NOTICE) lists the sources. The sheets are CC BY 4.0. Please don't use this to pass writing off as anyone's.
