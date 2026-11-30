"""Number extraction / matching: the key signal for numerical fact-checking."""
import re

SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9,
         "bn": 1e9, "trillion": 1e12}
NUM_RE = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*"
    r"(thousand|million|billion|trillion|bn|k|m|%|percent|per cent)?(?!\w)", re.I)


def extract_numbers(text):
    """Set of normalised values: '40,000' -> 40000.0, '10 million' -> 1e7, '2019' -> 2019.0."""
    out = set()
    for m in NUM_RE.finditer(text):
        v = float(m.group(1).replace(",", "") + (m.group(2) or ""))
        u = (m.group(3) or "").lower()
        if u in SCALE:
            v *= SCALE[u]
        out.add(round(v, 4))
    return out


def numeric_overlap(claim_nums, snippet_nums):
    """Fraction of the claim's numbers that also appear in the snippet (0 if claim has none)."""
    return len(claim_nums & snippet_nums) / len(claim_nums) if claim_nums else 0.0