"""Can the ink be read as its label? TrOCR's likelihood of the label given the ink, against the same label given empty paper.

TrOCR reads English, so "does it transcribe the word exactly" rejects two thirds of good Dutch words. Subtracting the empty-paper
likelihood takes most of that preference out. A common word leaves little to gain, so reading it nearly outright counts too.
Both limits are in nats a character.

A label must also be at least as likely as itself with one letter doubled or left out, as long as that is not a word: TrOCR prefers "en" to
"een", and counting those would take common words out of the dataset.
"""
import numpy as np
from PIL import Image
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

NAME = "microsoft/trocr-small-handwritten"
GAIN, OUTRIGHT = 2.4, -1.0
SIZE = 384, 256  # TrOCR's own size is 384 x 384. This is faster and tells wrong labels from right ones as well


def spellings(word):
    """Many of this hand's small letters look like capitals (l is a small L, f a small F), so case is not judged."""
    return list(dict.fromkeys([word, word.lower(), word.upper(), word[0].upper() + word[1:], word.replace("l", "L"), word.replace("f", "F")]))


def slips(word, known=()):
    """The word with one letter doubled or left out, except where that is a known word."""
    out = {word[:i] + letter + word[i + 1:] for i, c in enumerate(word) for letter in (c + c, "")} - {word, ""}
    out = {s for s in out if "".join(filter(str.isalpha, s)).lower() not in known}
    return sorted(out | {s.lower() for s in out})


class Reader:
    def __init__(self, known=(), device="mps" if torch.backends.mps.is_available() else "cpu"):
        self.known = known
        self.device, self.processor = device, TrOCRProcessor.from_pretrained(NAME)
        self.model = VisionEncoderDecoderModel.from_pretrained(NAME).to(device).eval().half()
        self.blank, self.unseen = self.encode([Image.new("RGB", (384, 128), "white")]), {}

    @torch.inference_mode()
    def encode(self, images):
        a = np.stack([np.asarray(im.convert("RGB").resize(SIZE, Image.BICUBIC)) for im in images])
        pixels = torch.from_numpy(a).to(self.device).permute(0, 3, 1, 2).to(torch.float16) / 127.5 - 1
        return self.model.encoder(pixels, interpolate_pos_encoding=True).last_hidden_state

    @torch.inference_mode()
    def likelihood(self, hidden, words):
        ids = self.processor.tokenizer(words, return_tensors="pt", padding=True).input_ids[:, 1:].to(self.device)  # TrOCR writes no <s>
        start = torch.full((len(ids), 1), self.model.generation_config.decoder_start_token_id, device=self.device)
        pad = self.processor.tokenizer.pad_token_id
        if hasattr(self.model, "enc_to_dec_proj"):
            hidden = self.model.enc_to_dec_proj(hidden)
        logits = self.model.decoder(input_ids=torch.cat([start, ids[:, :-1]], 1), encoder_hidden_states=hidden).logits.float()
        logp = logits.gather(2, ids[..., None])[..., 0] - logits.logsumexp(-1)
        return (logp * (ids != pad)).sum(1)

    def readable(self, images, words, batch=64):
        out = []
        for i in range(0, len(words), batch):
            hidden, chunk = self.encode(images[i:i + batch]), words[i:i + batch]
            owner = [k for k, w in enumerate(chunk) for _ in spellings(w)]
            said = [s for w in chunk for s in spellings(w)]
            size = torch.tensor([len(s) for s in said], device=self.device)
            seen = self.likelihood(hidden[owner], said) / size
            new = [s for s in dict.fromkeys(said) if s not in self.unseen]
            if new:
                self.unseen.update(zip(new, self.likelihood(self.blank.expand(len(new), -1, -1), new).tolist()))
            gain = seen - torch.tensor([self.unseen[s] for s in said], device=self.device) / size
            fine = [False] * len(chunk)
            for k, ok in zip(owner, ((gain >= GAIN) | (seen >= OUTRIGHT)).tolist()):
                fine[k] |= ok
            total, best = (seen * size).tolist(), {}
            for k, v in zip(owner, total):
                best[k] = max(v, best.get(k, v))
            rival = [(k, s) for k, w in enumerate(chunk) if fine[k] and len(w) > 1 for s in slips(w, self.known)]
            rival.sort(key=lambda x: len(x[1]))  # one length at a time: less padding
            for j in range(0, len(rival), 96):  # each scores 64,000 tokens a step, so more at once fills 16 GB
                part = rival[j:j + 96]
                for (k, _), v in zip(part, self.likelihood(hidden[[k for k, _ in part]], [s for _, s in part]).tolist()):
                    fine[k] &= v <= best[k]
            out += fine
            if self.device == "mps":
                torch.mps.empty_cache()
        return out
