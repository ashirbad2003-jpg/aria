"""Text normaliser shared by WER scoring, Tier A parsing and label comparison.

Gold text and recogniser output are normalised by the SAME function, so the
two can be compared as equals. Rules, in order (brief section 3):

  lowercase; currency and percent symbols to words; thousands separators
  removed; hyphens split; number words to digits ("twenty five" -> 25,
  "one hundred and five" -> 105); ordinals to digits ("fifth", "5th" -> 5);
  common time forms to 24 h ("five pm", "5 p.m.", "5:30pm", "seven thirty am"
  -> 17:00 / 17:30 / 07:30, "five o'clock" -> 5:00); remaining punctuation
  stripped (apostrophes dropped: "what's" -> "whats"); whitespace collapsed.

A clock time with no am/pm stays as written ("7:30"): there is no safe way
to pick 24 h without the marker.
"""
import re

UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * (i + 2) for i, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split())}
SCALES = {"hundred": 100, "thousand": 1000, "million": 10**6, "billion": 10**9}
ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
    "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12,
    "thirteenth": 13, "fourteenth": 14, "fifteenth": 15, "sixteenth": 16,
    "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20,
    "thirtieth": 30, "fortieth": 40, "fiftieth": 50, "sixtieth": 60,
    "seventieth": 70, "eightieth": 80, "ninetieth": 90, "hundredth": 100,
}
CURRENCY = {"£": "pounds", "$": "dollars", "€": "euros", "₹": "rupees", "¥": "yen"}

# Fractions become decimals rounded to 2 places (Timers and Such writes 1.33).
_FRAC_DIGITS = {("1", "2"): "0.5", ("1", "3"): "0.33", ("2", "3"): "0.67",
                ("1", "4"): "0.25", ("3", "4"): "0.75"}
_NOT_CLOCK = r"(?! (?:past|to|of an?|an?)\b)"   # keep "half past five", "half an hour"
_FRAC_WORDS = [
    (rf"\b(?:one|a) half\b{_NOT_CLOCK}", "0.5"),
    (rf"\b(?:one|a) third\b{_NOT_CLOCK}", "0.33"),
    (r"\btwo thirds\b", "0.67"),
    (rf"\b(?:one|a) quarter\b{_NOT_CLOCK}", "0.25"),
    (r"\bthree quarters\b", "0.75"),
]


def _fmt(x):
    x = round(x, 2)
    return str(int(x)) if float(x).is_integer() else str(x)


def _words_to_numbers(tokens):
    """Greedy left-to-right conversion of number-word runs to digit strings.
    'twenty five' -> '25'; 'five twenty' -> '5 20'; 'second' in 'twenty second'
    -> '22'. A run may contain 'and' only between a scale and what follows
    ('one hundred and five'). A lone 'a' before 'hundred'/'thousand' counts as 1."""
    out, from_words, i, n = [], [], 0, len(tokens)
    while i < n:
        t = tokens[i]
        starts = t in UNITS or t in TENS or t in ORDINALS or (
            t == "a" and i + 1 < n and tokens[i + 1] in ("hundred", "thousand"))
        if not starts:
            out.append(t)
            from_words.append(False)
            i += 1
            continue
        total, current, j, last = 0, 0, i, None  # last: kind of previous token
        while j < n:
            w = tokens[j]
            if w == "a" and last is None and j + 1 < n and tokens[j + 1] in ("hundred", "thousand"):
                current, last = 1, "unit"
            elif w in UNITS and last in (None, "tens", "scale"):
                if last == "tens" and UNITS[w] >= 10:
                    break
                if last == "scale" and current % 100 != 0 and current != 0:
                    break
                current += UNITS[w]
                last = "unit"
            elif w in TENS and last in (None, "scale"):
                if last == "scale" and current % 100 != 0 and current != 0:
                    break
                current += TENS[w]
                last = "tens"
            elif w in ORDINALS and last in (None, "tens", "scale") and not (
                    last == "tens" and ORDINALS[w] >= 10):
                current += ORDINALS[w]
                j += 1
                last = "ord"
                break
            elif w in SCALES and last in ("unit", "tens"):
                if SCALES[w] == 100:
                    current *= 100
                else:
                    total += current * SCALES[w]
                    current = 0
                last = "scale"
            elif w == "and" and last == "scale" and j + 1 < n and (
                    tokens[j + 1] in UNITS or tokens[j + 1] in TENS):
                pass
            else:
                break
            j += 1
        if j == i:  # nothing consumed (defensive)
            out.append(t)
            from_words.append(False)
            i += 1
            continue
        out.append(str(total + current))
        from_words.append(last != "ord")
        i = j
    # Spoken years: "nineteen ninety" -> 1990, "twenty twenty five" -> 2025.
    # Only when both halves were spoken as words and the first is 13-20, so
    # clock times ("twelve thirty", "ten fifteen") are never merged.
    merged, k = [], 0
    while k < len(out):
        if (k + 1 < len(out) and from_words[k] and from_words[k + 1]
                and out[k].isdigit() and out[k + 1].isdigit()
                and 13 <= int(out[k]) <= 20 and 10 <= int(out[k + 1]) <= 99):
            merged.append(str(int(out[k]) * 100 + int(out[k + 1])))
            k += 2
        else:
            merged.append(out[k])
            k += 1
    return merged


def _to24(h, m, ampm):
    h = int(h)
    m = int(m) if m is not None else 0
    if not (1 <= h <= 12 and 0 <= m <= 59):
        return None
    if ampm == "am":
        h = 0 if h == 12 else h
    else:
        h = 12 if h == 12 else h + 12
    return f"{h:02d}:{m:02d}"


def normalise(text):
    if text is None:
        return ""
    s = str(text).lower()
    s = s.replace("’", "'").replace("‘", "'")
    # currency: "£5" / "5£" -> "5 pounds"; percent -> "percent"
    for sym, word in CURRENCY.items():
        s = re.sub(rf"{re.escape(sym)}\s*([\d.,]+)", rf"\1 {word}", s)
        s = s.replace(sym, f" {word} ")
    s = s.replace("%", " percent ")
    s = s.replace("&", " and ")
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)             # 1,000 -> 1000
    s = re.sub(r"\b(a)\.\s?m\.?|\ba\s?m\b\.?", " am ", s)  # a.m. / a m / am
    s = re.sub(r"\b(p)\.\s?m\.?|\bp\s?m\b\.?", " pm ", s)
    s = re.sub(r"(\d)(am|pm)\b", r"\1 \2", s)              # 5pm -> 5 pm
    s = s.replace("o'clock", " oclock ").replace("o clock", " oclock ")
    s = re.sub(r"(^|\s)-(?=\d)", r"\1minus ", s)          # -148 -> minus 148
    for (a, b), dec in _FRAC_DIGITS.items():               # 1/3 -> 0.33
        s = re.sub(rf"(?<![\d.]){a}/{b}(?![\d/])", f" {dec} ", s)
    s = s.replace("½", " 0.5 ").replace("¼", " 0.25 ").replace("¾", " 0.75 ")
    s = re.sub(r"[-_/]", " ", s)
    # spoken fractions, before number words become digits (so "third" is not
    # read as the ordinal 3): "one third" -> 0.33, "a half" -> 0.5 ...
    for pat, dec in _FRAC_WORDS:
        s = re.sub(pat, f" {dec} ", s)
    s = re.sub(r"(\d)\.(\d{2})\s+(am|pm)\b", r"\1:\2 \3", s)  # 7.30 pm -> 7:30 pm
    s = re.sub(r"\bat\s+(\d{1,2})\.(\d{2})\b", r"at \1:\2", s)  # at 7.30 -> at 7:30
    s = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", s)          # 5th -> 5
    # tokens; keep ':' and '.' inside numbers for now
    toks = re.findall(r"\d+(?:[:.]\d+)*|[a-z]+(?:'[a-z]+)?", s)
    toks = [t.replace("'", "") for t in toks]
    toks = _words_to_numbers(toks)
    s = " ".join(toks)
    # decimals and simple fractions, once number words are digits:
    # "39 point 5" -> 39.5, "0 point 2 5" -> 0.25, "3 and a half" -> 3.5,
    # "a half" / "1 half" -> 0.5, "3 quarters" -> 0.75, "negative 5" -> minus 5
    s = re.sub(r"\b(\d+) point ((?:\d+ )*\d+)\b",
               lambda m: m.group(1) + "." + m.group(2).replace(" ", ""), s)
    s = re.sub(r"\bpoint (\d+)\b", r"0.\1", s)
    s = re.sub(r"\b(\d+) and (0\.\d+)\b",                 # 3 and 0.5 -> 3.5
               lambda m: _fmt(int(m.group(1)) + float(m.group(2))), s)
    s = re.sub(r"\b(\d+) (0\.(?:5|33|67|25|75))\b",       # 2 1/2 -> 2 0.5 -> 2.5
               lambda m: _fmt(int(m.group(1)) + float(m.group(2))), s)
    s = re.sub(r"\bnegative (?=\d)", "minus ", s)
    # spoken clock times: "7 30 am" -> "7:30 am", "at 7 30" -> "at 7:30"
    s = re.sub(r"\b(\d{1,2}) ([0-5]\d)\b(?= (am|pm)\b)", r"\1:\2", s)
    s = re.sub(r"\bat (\d{1,2}) ([0-5]\d)\b", r"at \1:\2", s)
    s = re.sub(r"\b(\d{1,2}) oclock\b", r"\1:00", s)
    s = re.sub(r"\boclock\b", "", s)

    def _ampm(m):
        t = _to24(m.group(1), m.group(2), m.group(3))
        return t if t else m.group(0)
    s = re.sub(r"\b(\d{1,2})(?::(\d{2}))? (am|pm)\b", _ampm, s)
    s = re.sub(r"(?<=\d)\.(?!\d)", "", s)                  # stray trailing dots
    return re.sub(r"\s+", " ", s).strip()


def normalise_value(v):
    """Slot values: numbers compare as digit strings, strings as normalised text."""
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (int, float)):
        return _fmt(float(v))          # numbers compare at 2 decimals (1/3 -> 0.33)
    return normalise(v)


if __name__ == "__main__":
    import sys
    for line in sys.argv[1:] or [
            "Wake me up at 5 a.m. this week.", "wake me up at five am this week",
            "set an alarm for seven thirty pm", "Set an alarm for 7.30pm",
            "remind me on march fifth", "Remind me on March 5th",
            "what's the weather in london", "It costs £5 or 10%",
            "one hundred and twenty five", "twenty twenty", "five twenty",
            "the twenty second of may", "a hundred people", "call me at five o'clock",
            "set the alarm for 9:45AM", "convert 1,500 yards"]:
        print(f"{line!r:45} -> {normalise(line)!r}")
