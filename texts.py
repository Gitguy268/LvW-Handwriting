"""The sentences to write: CC0 Common Voice sentences in Dutch and English, and number phrases made here."""
import random
import re

COMMIT = "913cb7a6eedc177d07eeef9b3ea3191072d5baaf"
SOURCE = "https://github.com/common-voice/common-voice/blob/" + COMMIT + "/server/data/{}/sentence-collector.txt"
WORD = re.compile(r"[A-Za-z]{1,12}[.,!?]?|\d{1,4}[.,!?]?|\d{1,2}[:.]\d\d[.,!?]?")  # what PenGPT was trained to write and generate.py can check
ACCENTS = "àâäáåãçèêëéìîïíñòôöóõøùûüú"
ACCENTED = re.compile(WORD.pattern.replace("A-Za-z", "A-Za-z" + ACCENTS + ACCENTS.upper()))
PRIVATE = re.compile(r"\b(lucas|weerd)", re.I)
MONTHS = {"nl": "januari februari maart april mei juni juli augustus september oktober november december".split(),
          "en": "January February March April May June July August September October November December".split()}


def writable(text, word=WORD):
    words = text.split()
    return 3 <= len(words) <= 9 and all(word.fullmatch(w) and len(w) <= 12 for w in words) and not PRIVATE.search(text)


def numbers(r, lang):
    n, m, year = r.randint(2, 999), r.randint(10, 59), r.randint(1950, 2035)
    day, month, hour, price = r.randint(1, 28), r.choice(MONTHS[lang]), r.randint(1, 23), f"{r.randint(1, 99)}.{r.randint(0, 99):02}"
    if lang == "nl":
        thing = r.choice("boeken fietsen appels stoelen lampen kaarten bomen ramen foto brieven".replace("foto", "honden").split())
        return r.choice([f"Op {day} {month} {year} om {hour}:{m}", f"Wij kopen {n} {thing} voor {price} euro.", f"Het kost {price} per stuk.",
                         f"De trein van {hour}:{m} heeft {r.randint(2, 40)} minuten vertraging.", f"Kamer {n}, om {hour}:{m} uur", f"Er zijn nog {n} {thing} over."])
    thing = r.choice("books bikes apples chairs lamps cards trees windows dogs letters".split())
    return r.choice([f"On {day} {month} {year} at {hour}:{m}", f"We bought {n} {thing} for {price} each.", f"The total is {price} today.",
                     f"The train of {hour}:{m} is {r.randint(2, 40)} minutes late.", f"Room {n}, at {hour}:{m} sharp", f"There are {n} {thing} left."])


def choose(folder, count, seed=2026, accents=False):
    """count unique lines as (language, category, text): 45% Dutch, 45% English, 10% with numbers. accents: every accented sentence is in, spread evenly."""
    r, seen, pools, word = random.Random(seed), set(), {}, ACCENTED if accents else WORD
    for lang in ("nl", "en"):
        lines = sorted({" ".join(s.split()) for s in (folder / f"{lang}.txt").read_text(encoding="utf-8").splitlines()})
        pools[lang] = [s for s in lines if writable(s, word)]
        r.shuffle(pools[lang])
        pools[lang].sort(key=str.isascii, reverse=True)  # pop() takes from the end
    out = []
    while len(out) < count:
        k = len(out) % 20
        lang = "nl" if k % 2 else "en"
        text = numbers(r, lang) if k < 2 else pools[lang].pop()
        if text.lower() not in seen and writable(text, word):
            seen.add(text.lower())
            out.append((lang, "numbers" if k < 2 else "sentence", text))
    if accents:
        r.shuffle(out)
    return out
