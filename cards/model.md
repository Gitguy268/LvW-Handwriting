---
license: apache-2.0
library_name: pengpt
language:
- nl
- en
datasets:
- Lucasgitguy-co/LvW-Handwriting-PenGPT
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

# PenGPT Local LvW 0.1

A 6.1M-parameter model that writes Dutch and English in my handwriting, as pen strokes. It is the hand model of [PenGPT](https://github.com/greydanus/pengpt), fine-tuned on 75 words and letter pairs traced from [one photographed page](https://huggingface.co/datasets/Lucasgitguy-co/LvW-Handwriting-2026).

![Words from my page, the same hand copied without training, and this model](./sample.png)

[PenGPT-Local](https://huggingface.co/Lucasgitguy-co/PenGPT-Local) copies a hand from a few words without training. With mine it wrote an ordinary l and f. My l is a small L and my f a small F with a bar, and this model writes them that way, also in words that are not on the page.

## Use it

```sh
pip install numpy
curl -fLO https://huggingface.co/Lucasgitguy-co/PenGPT-local-LvW-0.1/resolve/main/lvw.npz
curl -fLO https://huggingface.co/Lucasgitguy-co/PenGPT-local-LvW-0.1/resolve/main/pen.py
python pen.py write "Morgen gaan we fietsen, als het niet regent!" --model lvw.npz --writer lvw --temperature 0.4 --top_k 5 --out note.svg
```

`--writer lvw` picks my hand. A new `--seed` writes the text again a little differently. `--page` adds ruled paper and `--gcode` saves a file for a pen plotter.

| Format | Files | Runs with |
|---|---|---|
| numpy | `lvw.npz` | `pen.py` |
| safetensors | `model.safetensors`, `config.json`, `tokenizer.json` | `pen.py --model config.json` with `pip install safetensors` |
| GGUF | `gguf/lvw-f32.gguf` | `pen.py` with `pip install gguf`; llama.cpp and Ollama can't run it |
| PyTorch | `lvw.pt` | `pengpt.py` in [PenGPT-Local](https://github.com/Gitguy268/PenGPT-Local) |
| ONNX, OpenVINO, MLX | `onnx/`, `openvino/`, `mlx/` | `backends.py --runtime onnx`, `openvino` or `mlx` |

## Tested

| Test | Result |
|---|---|
| Words readable at the first try, by the check below | 85.5% of 106,994 |
| npz, safetensors and MLX against PyTorch, 10 texts in my hand | the same pen moves in all 10 |
| safetensors, GGUF, ONNX and OpenVINO against PyTorch, 20 texts in other hands | the same pen moves in all 20 |
| 8-bit copies | they wrote differently from the original, so they are not here |

The check asks TrOCR how well the ink fits the word, and looks at the last punctuation mark. It accepts 90% of my real words. It also accepts 52% of my real words when one letter of the label is changed, so it misses some spelling slips.

Not tested: how well people can tell it from my own writing, and whether it helps to train OCR.

## Training

1,000 steps of 48 words at a learning rate of 5e-4, about 10 minutes on an Apple M4. Three quarters of each batch were my words. The rest were words the original model had written in its own hands, so that it would not forget how to spell. The script is [finetune.py](https://github.com/Gitguy268/LvW-Handwriting/blob/main/finetune.py).

## Limits

- The page has no digits except 4 and 0. The other digits are the model's guess.
- It writes letters, digits and `. , : ; ? !`. It was not trained on accents, quotes, hyphens or €. Final colons and semicolons often come out wrong.
- It was trained on words of up to 12 characters. Longer ones may go wrong.
- It sometimes makes a sloppy letter or leaves out a full stop. Try another seed.
- The original PenGPT hands are still in the file. I only checked mine.

## License

[Apache 2.0](./LICENSE), like PenGPT by Sam Greydanus, which it is built on. [NOTICE](./NOTICE) lists the sources. The page is my own handwriting and I chose to publish this. Please don't use it to pass writing off as mine.
