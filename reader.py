"""Can the ink be read as its label? TrOCR's likelihood of the label given the ink, against the same label given empty paper.

TrOCR reads English, so "does it transcribe the word exactly" rejects two thirds of good Dutch words. Subtracting the empty-paper
likelihood takes most of that preference out. A common word leaves little to gain, so reading it nearly outright counts too.
Both limits are in nats a character.

Those two let a third of the words with a doubled or dropped letter through. So the label must also be at least as likely as each of those slips.
"""
from PIL import Image
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

NAME = "microsoft/trocr-small-handwritten"
GAIN, OUTRIGHT = 2.4, -1.0


def spellings(word):
    """Many of this hand's small letters look like capitals (l is a small L, f a small F), so case is not judged."""
    return list(dict.fromkeys([word, word.lower(), word.upper(), word[0].upper() + word[1:], word.replace("l", "L"), word.replace("f", "F")]))


def slips(word):
    """The word with one letter doubled or left out."""
    out = {word[:i] + letter + word[i + 1:] for i, c in enumerate(word) for letter in (c + c, "")} - {word, ""}
    return sorted(out | {s.lower() for s in out})


class Reader:
    def __init__(self, device="mps" if torch.backends.mps.is_available() else "cpu"):
        self.device, self.processor = device, TrOCRProcessor.from_pretrained(NAME)
        self.model = VisionEncoderDecoderModel.from_pretrained(NAME).to(device).eval().half()
        self.blank = None

    @torch.inference_mode()
    def encode(self, images):
        pixels = self.processor(images=images, return_tensors="pt").pixel_values.to(self.device, torch.float16)
        return self.model.encoder(pixels).last_hidden_state

    @torch.inference_mode()
    def likelihood(self, hidden, words):
        ids = self.processor.tokenizer(words, return_tensors="pt", padding=True).input_ids[:, 1:].to(self.device)  # TrOCR writes no <s>
        start = torch.full((len(ids), 1), self.model.generation_config.decoder_start_token_id, device=self.device)
        pad = self.processor.tokenizer.pad_token_id
        if hasattr(self.model, "enc_to_dec_proj"):
            hidden = self.model.enc_to_dec_proj(hidden)
        logits = self.model.decoder(input_ids=torch.cat([start, ids[:, :-1]], 1), encoder_hidden_states=hidden).logits.float()
        logp = torch.log_softmax(logits, -1).gather(2, ids[..., None])[..., 0]
        return (logp * (ids != pad)).sum(1)

    def readable(self, images, words, batch=64):
        if self.blank is None:
            self.blank = self.encode([Image.new("RGB", (384, 128), "white")])
        out = []
        for i in range(0, len(words), batch):
            hidden, chunk = self.encode(images[i:i + batch]), words[i:i + batch]
            owner = [k for k, w in enumerate(chunk) for _ in spellings(w)]
            said = [s for w in chunk for s in spellings(w)]
            size = torch.tensor([len(s) for s in said], device=self.device)
            seen = self.likelihood(hidden[owner], said) / size
            gain = seen - self.likelihood(self.blank.expand(len(said), -1, -1), said) / size
            fine = [False] * len(chunk)
            for k, ok in zip(owner, ((gain >= GAIN) | (seen >= OUTRIGHT)).tolist()):
                fine[k] |= ok
            total, best = (seen * size).tolist(), {}
            for k, v in zip(owner, total):
                best[k] = max(v, best.get(k, v))
            rival = [(k, s) for k, w in enumerate(chunk) if fine[k] and len(w) > 1 for s in slips(w)]
            for j in range(0, len(rival), 512):
                part = rival[j:j + 512]
                for (k, _), v in zip(part, self.likelihood(hidden[[k for k, _ in part]], [s for _, s in part]).tolist()):
                    fine[k] &= v <= best[k]
            out += fine
        return out
