"""Structured numerical reasoning for numerical fact-checking (Member 5).

Written from scratch; it does NOT reuse src/numeric.py, which stays untouched because the
v2l4 retrieval outputs depend on it.

Three public layers:

  parse_quantities(text, is_snippet=False) -> list[Quantity]
      Typed quantities with Decimal values or intervals, unit type, currency, measure unit, scale,
      comparator, approximation flag, change direction, context words, time period and the exact
      character span in the ORIGINAL text.

  align(claim_q, passage_q) -> Alignment(label in {MATCH, CONFLICT, UNKNOWN}, reason, ...)
      Conservative pairwise alignment.  CONFLICT requires matching property context, unit type,
      currency/measure, change status and time period.  A false conflict costs more than a missed
      match, so anything uncertain is UNKNOWN.

  canonical_numeric_tokens(text) -> list[str]
      BM25-friendly typed tokens (num_40000, pct_5, cur_usd_1000, year_2019, ...) for Member 2's R2.

Design rules:
  * The parser is case-insensitive.  97% of test claims and all corpus passages are lowercase,
    while train and dev claims are cased, so case is never used as a cue.
  * Offsets always refer to the original string.  Lowercasing and character mapping keep the
    text length unchanged.
  * Snippet date prefixes ("21 feb 2023  ...", "2021-03-08  ...", "dec 9, 2021  ...") are
    metadata, not quantities: see extract_snippet_date().
  * Dates, times, ordinals, identifiers (covid-19, g20, 5g, 9/11, 24/7) and vague plurals
    ("thousands of") are not quantities.
  * Bare "m", "b" and "cr" are read as a scale only next to a currency (e.g. "$360m").
    Otherwise "5m" stays an unscaled value with the measure "m?".
  * Percent and percentage points are distinct unit types.

Only the standard library is used.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Iterable, List, Optional, Sequence, Tuple

__version__ = "1.1.0"

D = Decimal
INF = Decimal("Infinity")
NINF = Decimal("-Infinity")

MATCH, CONFLICT, UNKNOWN = "MATCH", "CONFLICT", "UNKNOWN"

# ------------------------------------------------------------------ tolerances ----
# Relative tolerance for "same value".  approximate = about/nearly/~ ; round = <= 2 significant digits.
TOL_APPROX = D("0.10")
TOL_ROUND = D("0.02")
TOL_EXACT = D("0.005")
# A CONFLICT needs the values to differ by more than the tolerance PLUS this margin, relative to the larger value.
# Differences between the two bands are a gray zone and stay UNKNOWN.
CONFLICT_MARGIN = D("0.15")
# Values more than this factor apart are more likely different properties than one property misreported.
# Above this ratio a would-be CONFLICT becomes UNKNOWN.
# A factor of 10 (the Task-7 perturbation) is still allowed.
MAX_CONFLICT_RATIO = D("20")

# ------------------------------------------------------------------ vocabulary ----
UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
         "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
         "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
        "eighty": 80, "ninety": 90}
BIG = {"thousand": D(10) ** 3, "lakh": D(10) ** 5, "lakhs": D(10) ** 5, "lac": D(10) ** 5, "lacs": D(10) ** 5,
       "million": D(10) ** 6, "crore": D(10) ** 7, "crores": D(10) ** 7, "billion": D(10) ** 9,
       "trillion": D(10) ** 12}
NUM_WORDS = set(UNITS) | set(TENS) | set(BIG) | {"hundred", "dozen", "half"}

# digit suffix scales; AMBIGUOUS ones are applied only when a currency is present
SCALE_SUFFIX = dict(BIG, hundred=D(100), k=D(10) ** 3, mn=D(10) ** 6, mln=D(10) ** 6, bn=D(10) ** 9,
                    tn=D(10) ** 12, m=D(10) ** 6, b=D(10) ** 9, cr=D(10) ** 7)
AMBIGUOUS_SCALES = {"m", "b", "cr"}

# "$" and "dollars" are generic DOLLAR, compatible with any *D code (USD, AUD, ...); see _currency_compatible
CUR_PREFIX = {"us$": "USD", "a$": "AUD", "au$": "AUD", "c$": "CAD", "ca$": "CAD", "nz$": "NZD", "hk$": "HKD",
              "s$": "SGD", "r$": "BRL", "$": "DOLLAR", "£": "GBP", "€": "EUR", "₹": "INR", "₦": "NGN", "¥": "JPY",
              "rs.": "INR", "rs": "INR", "inr": "INR", "usd": "USD", "eur": "EUR", "gbp": "GBP", "ngn": "NGN",
              "n": "NGN", "ksh": "KES", "kes": "KES", "php": "PHP", "zar": "ZAR", "aud": "AUD", "cad": "CAD"}
CUR_WORDS = {"dollar": "DOLLAR", "dollars": "DOLLAR", "usd": "USD", "rupee": "INR", "rupees": "INR", "inr": "INR",
             "euro": "EUR", "euros": "EUR", "naira": "NGN", "yuan": "CNY", "renminbi": "CNY", "yen": "JPY",
             "peso": "PESO", "pesos": "PESO", "rand": "ZAR", "riyal": "SAR", "riyals": "SAR", "dirham": "AED",
             "dirhams": "AED", "taka": "BDT", "ringgit": "MYR", "shilling": "SHILLING", "shillings": "SHILLING",
             "cedi": "GHS", "cedis": "GHS", "won": "KRW", "kwacha": "KWACHA", "rubles": "RUB", "roubles": "RUB",
             "pounds sterling": "GBP", "sterling": "GBP"}

# measure units: canonical name.  Different canonical units are never compared (no conversion).
MEASURES = {}
for _canon, _forms in {
    "second": "second seconds sec secs", "minute": "minute minutes mins", "hour": "hour hours hr hrs",
    "day": "day days", "week": "week weeks", "month": "month months", "year": "year years yr yrs",
    "decade": "decade decades", "century": "century centuries",
    "km": "km kms kilometer kilometers kilometre kilometres", "mile": "mile miles", "meter": "meter meters metre metres",
    "foot": "foot feet ft", "inch": "inch inches", "cm": "cm centimeter centimeters centimetre centimetres", "mm": "mm",
    "kg": "kg kgs kilogram kilograms kilo kilos", "gram": "gram grams", "tonne": "ton tons tonne tonnes",
    "pound": "pound pounds lb lbs", "degree": "degree degrees celsius fahrenheit", "mph": "mph", "kmph": "kmph kph",
    "acre": "acre acres", "hectare": "hectare hectares ha", "litre": "litre litres liter liters", "gallon": "gallon gallons",
    "barrel": "barrel barrels", "mw": "mw megawatt megawatts", "gw": "gw gigawatt gigawatts", "kwh": "kwh",
    "sqft": "sqft", "calorie": "calorie calories kcal", "mg": "mg milligram milligrams", "ml": "ml millilitre millilitres",
    "gb": "gb gigabyte gigabytes", "mb": "mb megabyte megabytes", "tb": "tb terabyte terabytes", "mbps": "mbps",
    "kw": "kw kilowatt kilowatts", "watt": "watt watts", "cent": "cents", "storey": "storey storeys floors",
}.items():
    for _f in _forms.split():
        MEASURES[_f] = _canon

MONTHS_EN = {"jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4, "april": 4, "may": 5,
             "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
             "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12}
# month tokens seen in snippet date prefixes (en/it/es/pt/fr/de/ca/nl ...)
MONTHS_MULTI = dict(MONTHS_EN, **{
    "gen": 1, "ene": 1, "janv": 1, "jän": 1, "janeiro": 1, "gener": 1, "fév": 2, "févr": 2, "fev": 2, "febr": 2,
    "mär": 3, "märz": 3, "mrz": 3, "mars": 3, "març": 3, "mrt": 3, "abr": 4, "avr": 4, "mag": 5, "mai": 5, "mei": 5,
    "maig": 5, "giu": 6, "juin": 6, "juny": 6, "lug": 7, "juil": 7, "jui": 7, "ago": 8, "août": 8, "aou": 8, "ag": 8,
    "agt": 8, "set": 9, "ott": 10, "okt": 10, "out": 10, "dic": 12, "dez": 12, "déc": 12, "des": 12, "dc": 12})

STOP = set("""a an the of in on at to for and or but nor by with from as is are was were be been being that this these
those it its their his her he she they them we our you your i me my which who whom whose what when where why how than
then there here into onto over under about after before during since until while also just only very more most less
least such same so not no yes all any some each every both either neither other another own up down out off again
further once can could should would will shall may might must do does did done have has had having said says say
according per cent percent percentage points point says reportedly reported report claims claim claimed just even
still yet ever now new like via amid among within without across around near nearly almost approximately roughly
above below between""".split())
GENERIC = set("""people person persons number numbers total time times year years day days month months week weeks
amount figure figures rate rates percent share video photo image post posts viral claim claims news report reports
data government official officials country countries state states world today last first""".split())
COMPARATOR_PATTERNS = [  # (regex matched against the text just BEFORE the number, comparator, approximate)
    (r"(?:no|not) (?:less|fewer) than", "ge", False), (r"at least|a minimum of|minimum of|upwards of|in excess of", "ge", False),
    (r"(?:no|not) more than|at most|a maximum of|maximum of|up to|upto", "le", False),
    (r"just over|just above|slightly more than|a little over", "gt", True),
    (r"just under|just below|slightly less than|a little under|almost|nearly|close to|just shy of", "approx", True),
    (r"more than|greater than|over|above|exceeding|exceeds|beyond", "gt", False),
    (r"less than|fewer than|under|below|lower than", "lt", False),
    (r"about|around|approximately|approx\.?|roughly|some|an estimated|estimated|circa|ca\.|~|nearly|almost|est\.", "approx", True),
]
_COMP_RES = [(re.compile(r"(?:^|[^a-z])(?:" + p + r")\s*$"), c, a) for p, c, a in COMPARATOR_PATTERNS]
UP_WORDS = set("increase increased increases increasing rise rose risen rises rising raise raised raises raising grew grow grows growing growth up jump "
               "jumped jumps surge surged soar soared climb climbed gain gained gains hike hiked spike spiked boost boosted".split())
DOWN_WORDS = set("decrease decreased decreases decreasing fell fall falls falling fallen drop dropped drops dropping decline "
                 "declined declines declining down cut cuts slashed reduce reduced reduces reduction lower lowered "
                 "plunge plunged plummeted slump slumped dip dipped shrank shrink".split())
DEBUNK_WORDS = set("false fake misleading hoax untrue incorrect wrong debunk debunked myth baseless fabricated doctored "
                   "misattributed rumor rumour rumours rumors unfounded bogus inaccurate".split())
NEGATIONS = {"not", "no", "never", "isn't", "wasn't", "aren't", "weren't", "didn't", "doesn't", "don't", "nor"}
TEMPORAL_PREP = set("in since by from until till during before after of year years fy season circa early late mid "
                    "between through to and around about".split()) | set(MONTHS_EN)
# Year vs count for an uncommaed 4-digit number (1800-2035).  Rule source: news style guides (AP, Chicago,
# Indian press) write counts of 1,000+ WITH a separator and years WITHOUT one, so such a number is read as a year
# unless it is quantified ('over 2000'), carries a unit ('2000 km') or modifies an irregular plural person noun
# ('2000 people').  Regular -s plurals are morphology-checked only for pre-1800 numbers (see _is_year).
IRREGULAR_PLURALS = set("""people men women children persons police cattle feet teeth mice geese staff personnel
crew livestock clergy""".split())
S_FINAL_NON_PLURALS = set("news series species means headquarters crossroads physics economics politics "
                          "olympics games".split())      # end in -s but name one thing / an event ('the 2020 games')
DETERMINERS = set("the a an this that these those its their his her our your my whose which every each".split())
STRONG_TEMPORAL_PREP = set("in since during until till before after by from circa".split())
YEAR_MAX = 2035          # newest plausible year in a 2010s-2020s news claim, incl. targets ('by 2030')
# Label nouns: a number right after one of these is an identifier ('Article 370', 'Category 4', 'Flight 370'),
# not an amount, and gets measure 'id:<noun>' so it is only compared with the same kind of label.
# The list is the closed set of English nouns that take a numeric label, grouped by domain (no brand names):
ID_NOUNS = set(
    # legal / document structure
    "act article section chapter clause paragraph schedule amendment proposition prop rule bill form page ordinance "
    "volume appendix annex exhibit item resolution "
    # sequence / ranking / classification
    "category phase tier level stage grade class type version round wave season episode part step term "
    "number "
    # places and transport
    "route highway road interstate flight platform gate room ward sector district zone block lane terminal "
    "station unit floor "
    # products / models / issues of publications
    "model series edition issue".split())
ABBREV = {"rs", "no", "mr", "mrs", "ms", "dr", "st", "vs", "jr", "sr", "gov", "sen", "rep", "approx", "inc", "ltd",
          "co", "fig", "vol", "est", "u.s", "u.k", "a.m", "p.m", "e.g", "i.e", "etc", "govt", "jan", "feb", "mar",
          "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "ca", "nos", "dept", "corp", "lt", "col", "gen"}

# ------------------------------------------------------------------ data types ----
@dataclass(frozen=True)
class Quantity:
    text: str                      # original span text
    start: int                     # offsets into the ORIGINAL string
    end: int
    value: Optional[Decimal]       # stated (scaled) value; None for ranges
    low: Decimal                   # interval bounds (may be -Infinity / Infinity for bounds)
    high: Decimal
    unit: str                      # count | percent | pp | currency | year | ratio | multiplier
    currency: Optional[str] = None
    measure: Optional[str] = None  # canonical measure unit (day, km, kg, ...), "m?" for an ambiguous bare m
    scale: Decimal = D(1)
    scale_word: Optional[str] = None
    comparator: str = "eq"         # eq | gt | ge | lt | le | approx | range
    approximate: bool = False
    round_number: bool = False
    precision: Decimal = D("0.5")  # half a unit of the last stated digit, already scaled
    change: Optional[str] = None   # up | down | None   (increased by / fell by / doubled ...)
    context: Tuple[str, ...] = ()  # stemmed content words near the quantity (same sentence)
    head: Tuple[str, ...] = ()     # first <= 3 stemmed content words right after the quantity (what is counted)
    left_head: Tuple[str, ...] = ()  # nearest <= 2 stemmed content words before it ('unemployment rate of 5%')
    period: Optional[Tuple[int, int]] = None   # nearest year / year range in the same sentence
    negated: bool = False          # negation within 3 tokens before the quantity
    debunk_cue: bool = False       # sentence contains debunk vocabulary (false, hoax, ...)
    source: str = "digit"          # digit | word | date | fraction
    malformed: bool = False        # irregular digit grouping such as "1,50,00"

    @property
    def is_interval(self) -> bool:
        return self.value is None or self.comparator in ("range", "gt", "ge", "lt", "le")


@dataclass(frozen=True)
class SnippetDate:
    text: str
    end: int                        # offset where the passage body starts
    year: int
    month: Optional[int] = None
    day: Optional[int] = None


@dataclass(frozen=True)
class Alignment:
    label: str                      # MATCH | CONFLICT | UNKNOWN
    reason: str
    shared_context: Tuple[str, ...] = ()
    rel_diff: Optional[float] = None


# ------------------------------------------------------------------ text prep -----
_CHARMAP = {" ": " ", " ": " ", " ": " ", " ": " ", "–": "-", "—": "-", "−": "-",
            "‐": "-", "‑": "-", "‘": "'", "’": "'", "“": '"', "”": '"', "％": "%"}


def _prep(text: str) -> str:
    """Lowercase and map some characters without changing the length, so offsets stay valid."""
    out = []
    for ch in text:
        ch = _CHARMAP.get(ch, ch)
        lo = ch.lower()
        out.append(lo if len(lo) == 1 else ch)
    return "".join(out)


def _stem(w: str) -> str:
    w = w.strip("'")
    if w.endswith("'s"):
        w = w[:-2]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("ses", "xes", "ches", "shes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    return w


def _dec(s: str) -> Decimal:
    return D(s.replace(",", "").replace(" ", ""))


def _fmt(d: Decimal) -> str:
    """Plain, exponent-free, minimal string for a Decimal (1.50E+6 -> '1500000')."""
    if d.is_infinite():
        return "inf" if d > 0 else "-inf"
    s = format(d.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


# ------------------------------------------------------------------ snippet dates -
_SNIP_DATE = re.compile(
    r"^\s*(?:"
    r"(?P<y1>(?:19|20)\d\d)-(?P<m1>\d{1,2})-(?P<d1>\d{1,2})"
    r"|(?P<d2>\d{1,2})\s+(?P<mon2>[^\W\d_]{2,9})\.?\s+(?P<y2>(?:19|20)\d\d)"
    r"|(?P<mon3>[^\W\d_]{3,9})\.?\s+(?P<d3>\d{1,2}),?\s+(?P<y3>(?:19|20)\d\d)"
    r")(?=\s|$|[^\w])")


def extract_snippet_date(text: str) -> Optional[SnippetDate]:
    """Scrape-date prefix at the very start of a corpus snippet, e.g. '21 feb 2023  ...', '2021-03-08  ...',
    'dec 9, 2021  ...', '27 lug 2023  ...', '20 juil. 2023  ...'.  Returns None if there is no such prefix."""
    t = _prep(text)
    m = _SNIP_DATE.match(t)
    if not m:
        return None
    if m.group("y1"):
        y, mo, d = int(m.group("y1")), int(m.group("m1")), int(m.group("d1"))
        if not (1 <= mo <= 12 and 1 <= d <= 31):
            return None
    else:
        mon = (m.group("mon2") or m.group("mon3")).rstrip(".")
        if mon not in MONTHS_MULTI:
            return None
        mo = MONTHS_MULTI[mon]
        d = int(m.group("d2") or m.group("d3"))
        y = int(m.group("y2") or m.group("y3"))
        if not 1 <= d <= 31:
            return None
    end = m.end()
    if end < len(t) and t[end] == ".":
        end += 1
    return SnippetDate(text=text[m.start():end].strip(), end=end, year=y, month=mo, day=d)


# ------------------------------------------------------------------ sentences -----
_BOUND = re.compile(r"[.!?;]+(?=\s|$)|\n+|\s\.\.\.\s|\s{2,}|…")


def _sentences(t: str) -> List[Tuple[int, int]]:
    cuts = [0]
    for m in _BOUND.finditer(t):
        if m.group().startswith("."):
            prev = re.search(r"([a-z.]+)$", t[:m.start()])
            if prev and (prev.group(1).strip(".") in ABBREV or len(prev.group(1)) == 1):
                continue
        cuts.append(m.end())
    cuts.append(len(t))
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]


def _sentence_of(sents, pos):
    for a, b in sents:
        if a <= pos < b:
            return a, b
    return sents[-1] if sents else (0, 0)


_WORD = re.compile(r"[a-z][a-z'\-]*[a-z]|[a-z]")


# ------------------------------------------------------------------ candidates ----
@dataclass
class _Cand:
    start: int
    end: int
    mantissa: Decimal
    scale: Decimal = D(1)
    scale_word: Optional[str] = None
    currency: Optional[str] = None
    pct: Optional[str] = None           # percent | pp | bp
    source: str = "digit"
    weak: bool = False                  # standalone 'one' / 'half': only kept inside ratios / ranges
    malformed: bool = False
    negative: bool = False
    is_year: bool = False
    period: Optional[Tuple[int, int]] = None
    unit: Optional[str] = None          # set for ratio / multiplier / year
    low: Optional[Decimal] = None
    high: Optional[Decimal] = None
    comparator: str = "eq"
    approximate: bool = False
    change: Optional[str] = None
    measure: Optional[str] = None
    precision: Decimal = D("0.5")
    sig_digits: int = 1
    decade: bool = False

    @property
    def value(self) -> Decimal:
        v = self.mantissa * self.scale
        return -v if self.negative else v


_CUR_RE = r"us\$|a\$|au\$|c\$|ca\$|nz\$|hk\$|s\$|r\$|\$|£|€|₹|₦|¥|rs\.?|inr|usd|eur|gbp|ngn|ksh|kes|php|zar|aud|cad|n(?=\d)"
_SCALE_RE = r"lakhs|lakh|lacs|lac|crores|crore|cr|thousand|hundred|million|mln|mn|billion|bn|trillion|tn|k|m|b"
_PCT_RE = r"percentage points?|percentage pts?|percent|per cent|pct|pc|pp|%|basis points?|bps|prozent|por ciento|pour cent"
_ATOM = re.compile(
    r"(?:(?P<cur>" + _CUR_RE + r")\s?)?"
    r"(?P<num>[0-9]{1,3}(?: [0-9]{3}(?![0-9]))+(?![0-9,.\-])|[0-9]+(?:,[0-9]{2,3}(?![0-9]))*(?:\.[0-9]+)?|\.[0-9]+)"
    r"(?P<scales>(?:\s?(?:" + _SCALE_RE + r")(?![a-z0-9]))*)"
    r"(?:\s?(?P<pct>" + _PCT_RE + r")(?![a-z]))?")
_PCT_AFTER = re.compile(r"\s?(?P<pct>" + _PCT_RE + r")(?![a-z])")
_YEAR_RANGE = re.compile(r"(?<![\w.,$£€₹])((?:18|19|20)\d\d)\s?[-/]\s?((?:18|19|20)\d\d|\d\d)(?![\w%])")
_DECADE = re.compile(r"(?<![\w.,])((?:18|19|20)\d)0s\b")
_MON = "|".join(sorted(MONTHS_EN, key=len, reverse=True))
_DATE_PATTERNS = [
    re.compile(r"(?<![\w])(?P<y>(?:19|20)\d\d)-\d{1,2}-\d{1,2}(?![\w])"),
    re.compile(r"(?<![\w.,])\d{1,2}[/.-]\d{1,2}[/.-](?P<y>(?:19|20)\d\d|\d\d)(?![\w])"),
    re.compile(r"(?<![\w])(?:" + _MON + r")\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+(?P<y>(?:19|20)\d\d)(?![\w])"),
    re.compile(r"(?<![\w])\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:" + _MON + r")\.?,?\s+(?P<y>(?:19|20)\d\d)(?![\w])"),
    re.compile(r"(?<![\w])(?:" + _MON + r")\.?,?\s+(?P<y>(?:19|20)\d\d)(?![\w])"),
    # day without year ('may' excluded: modal verb)
    re.compile(r"(?<![\w])(?:" + _MON.replace("|may", "") + r")\.?\s+\d{1,2}(?:st|nd|rd|th)?(?![\w])"),
    re.compile(r"(?<![\w])\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:" + _MON + r")(?![a-z])"),
]
_TIME = re.compile(r"(?<![\w])\d{1,2}(?::\d{2})?\s?(?:a\.m\.|p\.m\.|am|pm)(?![a-z])|(?<![\w])\d{1,2}:\d{2}(?::\d{2})?(?![\w])")


def _blocked(spans, s, e):
    return any(a < e and s < b for a, b in spans)


def _digits_info(num: str):
    """(precision of last stated digit, significant digits, malformed grouping)"""
    raw = num.replace(",", "").replace(" ", "")
    groups = num.split(".")[0].replace(" ", ",").split(",")
    malformed = False
    if len(groups) > 1:
        western = all(len(g) == 3 for g in groups[1:]) and 1 <= len(groups[0]) <= 3
        indian = len(groups[-1]) == 3 and all(len(g) == 2 for g in groups[1:-1]) and 1 <= len(groups[0]) <= 2
        malformed = not (western or indian)
    if "." in raw:
        dec = raw.split(".")[1]
        prec = D(1).scaleb(-len(dec)) / 2
        sig = len(raw.replace(".", "").lstrip("0"))
    else:
        prec = D("0.5")
        sig = len(raw.lstrip("0").rstrip("0")) or 1
    return prec, sig, malformed


def _digit_candidates(t: str, blocked) -> List[_Cand]:
    out = []
    for m in _ATOM.finditer(t):
        s, e = m.start(), m.end()
        ns = m.start("num")
        # ---- left boundary -------------------------------------------------------------
        cur = m.group("cur")
        left_ok, negative = True, False
        lpos = s - 1
        if lpos >= 0:
            c = t[lpos]
            if c.isalnum() or c == "_":
                left_ok = False
            elif c in ".,":
                left_ok = not (lpos >= 1 and t[lpos - 1].isdigit())
            elif c in "/:#@":
                left_ok = False
            elif c == "-":
                before = t[lpos - 1] if lpos >= 1 else " "
                if before.isalpha():
                    left_ok = False                      # covid-19, mig-21, f-16
                elif before.isdigit() or (before == " " and re.search(r"[0-9%]\s?$", t[:lpos])):
                    pass                                 # range continuation, merged later
                elif not cur:
                    negative = True
        if not left_ok:
            continue
        # ---- right boundary ------------------------------------------------------------
        if e < len(t):
            c = t[e]
            nxt = t[e + 1] if e + 1 < len(t) else ""
            if c.isalnum() and not c.isspace():
                continue                                 # 5g, 1st, 2nd, mp4, 3d, 1980s (decades handled elsewhere)
            if c in "/:" and nxt.isdigit():
                continue                                 # 24/7, 9/11, 10:30, 5:1
        if _blocked(blocked, ns, m.end("num")):
            continue
        num = m.group("num")
        if re.fullmatch(r"0[0-9]+", num):
            continue                                     # '000', '007': not a quantity
        if " " in num and _blocked(blocked, ns, m.end("num")):
            continue
        prec, sig, malformed = _digits_info(num)
        cand = _Cand(start=s - 1 if negative else s, end=m.end("num"), mantissa=_dec(num), precision=prec,
                     sig_digits=sig, malformed=malformed, negative=negative)
        if cur:
            cand.currency = CUR_PREFIX.get(cur) or CUR_PREFIX.get(cur.rstrip("."))
        sc_str, sc_off = m.group("scales") or "", m.start("scales")
        all_scales = list(re.finditer(r"[a-z]+", sc_str))
        applied = []
        for wm in all_scales:
            w = wm.group()
            if w in AMBIGUOUS_SCALES and not cand.currency:
                # bare m / b / cr without a currency: not a scale; remember an ambiguous bare 'm'
                if w == "m":
                    cand.measure = "m?"
                break
            applied.append(w)
            cand.scale *= SCALE_SUFFIX[w]
            cand.end = sc_off + wm.end()
        if applied:
            cand.scale_word = " ".join(applied)
        pct = m.group("pct")
        if pct and len(applied) == len(all_scales):
            cand.pct = "pp" if pct.startswith(("percentage p", "pp")) else "bp" if pct.startswith(("basis", "bps")) else "percent"
            cand.end = e
        out.append(cand)
    return out


_MULT_WORDS = {"twice": (D(2), None), "doubled": (D(2), "up"), "doubling": (D(2), "up"), "tripled": (D(3), "up"),
               "trebled": (D(3), "up"), "quadrupled": (D(4), "up"), "halved": (D("0.5"), "down")}


def _multiplier_word_candidates(t: str, blocked) -> List[_Cand]:
    out = []
    for m in re.finditer(r"(?<![a-z])(" + "|".join(_MULT_WORDS) + r")(?![a-z])", t):
        if not _blocked(blocked, m.start(), m.end()):
            v, ch = _MULT_WORDS[m.group(1)]
            out.append(_Cand(start=m.start(), end=m.end(), mantissa=v, unit="multiplier", source="word", change=ch,
                             precision=D("0.05")))
    return out


def _word_candidates(t: str, blocked) -> List[_Cand]:
    toks = [(m.start(), m.end(), m.group()) for m in re.finditer(r"[a-z]+", t)]
    out, i, n = [], 0, len(toks)

    def gap_ok(a, b):
        return re.fullmatch(r"[ \-]{1,2}", t[toks[a][1]:toks[b][0]]) is not None

    while i < n:
        w = toks[i][2]
        starts = w in NUM_WORDS or (w in ("a", "an") and i + 1 < n and toks[i + 1][2] in (set(BIG) | {"hundred", "dozen"})
                                    and gap_ok(i, i + 1))
        if not starts or (toks[i][0] > 0 and t[toks[i][0] - 1].isdigit()):
            i += 1
            continue
        j, seq = i, []
        while j < n:
            wj = toks[j][2]
            if seq and not gap_ok(j - 1, j):
                break
            prev = toks[seq[-1]][2] if seq else None
            nxt = toks[j + 1][2] if j + 1 < n else None
            if wj in NUM_WORDS:
                seq.append(j)
            elif wj in ("a", "an") and (not seq and nxt in (set(BIG) | {"hundred", "dozen"}) or prev in ("half", "and")
                                        and nxt in (set(BIG) | {"half"})):
                seq.append(j)
            elif wj == "and" and prev in ({"hundred"} | set(BIG)) and nxt in (set(UNITS) | set(TENS)) or \
                    wj == "and" and prev in UNITS and nxt == "a":
                seq.append(j)
            else:
                break
            j += 1
        while seq and toks[seq[-1]][2] in ("and", "a", "an"):
            seq.pop()
        if not seq:
            i += 1
            continue
        words = [toks[k][2] for k in seq]
        s, e = toks[seq[0]][0], toks[seq[-1]][1]
        if _blocked(blocked, s, e):
            i = seq[-1] + 1
            continue
        total, cur, last_big = D(0), D(0), False
        for wk in words:
            if wk in UNITS:
                cur += UNITS[wk]; last_big = False
            elif wk in TENS:
                cur += TENS[wk]; last_big = False
            elif wk == "hundred":
                cur = (cur or 1) * 100; last_big = False
            elif wk == "dozen":
                cur = (cur or 1) * 12; last_big = False
            elif wk == "half":
                cur += D("0.5"); last_big = False
            elif wk in BIG:
                if last_big and cur == 0:
                    total *= BIG[wk]
                else:
                    total += (cur or 1) * BIG[wk]
                cur = D(0); last_big = True
        val = total + cur
        content = [x for x in words if x not in ("a", "an", "and")]
        weak = content in (["one"], ["half"], ["zero"])
        # scale = product of the trailing run of BIG words ('two lakh crore' -> 1e12, mantissa 2)
        trail = []
        for x in reversed(words):
            if x in BIG:
                trail.append(x)
            else:
                break
        sc = D(1)
        for x in trail:
            sc *= BIG[x]
        mant = val / sc
        cand = _Cand(start=s, end=e, mantissa=mant, scale=sc, scale_word=" ".join(reversed(trail)) or None,
                     source="word", weak=weak, precision=(sc / 2) if trail else D("0.5"),
                     sig_digits=len(_fmt(mant).replace(".", "").strip("0")) or 1)
        out.append(cand)
        i = seq[-1] + 1
    return out


def _fraction_candidates(t: str, blocked) -> List[_Cand]:
    out = []
    den = {"half": 2, "halves": 2, "third": 3, "thirds": 3, "quarter": 4, "quarters": 4, "fourth": 4, "fourths": 4,
           "fifth": 5, "fifths": 5, "tenth": 10, "tenths": 10}
    num = dict(UNITS, a=1, an=1)
    for m in re.finditer(r"(?<![a-z])(a|an|one|two|three|four|five|six|seven|eight|nine)[ \-]"
                         r"(halves|thirds|third|quarters|quarter|fourths|fourth|fifths|fifth|tenths|tenth)(?![a-z])"
                         r"(?=\s+of\b)", t):
        if _blocked(blocked, m.start(), m.end()):
            continue
        v = D(num[m.group(1)]) / D(den[m.group(2)])
        out.append(_Cand(start=m.start(), end=m.end(), mantissa=v.quantize(D("0.0001")), unit="ratio", source="fraction",
                         approximate=True, precision=D("0.005")))
    for m in re.finditer(r"(?<![a-z])half(?= of\b)", t):
        if not _blocked(blocked, m.start(), m.end()):
            out.append(_Cand(start=m.start(), end=m.end(), mantissa=D("0.5"), unit="ratio", source="fraction",
                             approximate=True, precision=D("0.005")))
    return out


def _date_spans(t: str, sd: Optional[SnippetDate]):
    """Blocked spans (dates / times / snippet prefix) and the year candidates they contain."""
    blocked, years = [], []
    if sd:
        blocked.append((0, sd.end))
    for rx in _DATE_PATTERNS:
        for m in rx.finditer(t):
            if _blocked(blocked, m.start(), m.end()):
                continue
            blocked.append((m.start(), m.end()))
            if "y" in rx.groupindex and m.group("y"):
                y = int(m.group("y"))
                if y < 100:
                    y += 2000 if y < 50 else 1900
                ys = m.start("y")
                years.append(_Cand(start=ys, end=m.end("y"), mantissa=D(y), is_year=True, unit="year",
                                   period=(y, y), source="date"))
    for m in _TIME.finditer(t):
        if not _blocked(blocked, m.start(), m.end()):
            blocked.append((m.start(), m.end()))
    for m in _YEAR_RANGE.finditer(t):
        if _blocked(blocked, m.start(), m.end()):
            continue
        y1 = int(m.group(1)); y2s = m.group(2)
        y2 = int(y2s) if len(y2s) == 4 else (y1 // 100) * 100 + int(y2s)
        if len(y2s) == 2 and y2 <= y1:
            y2 += 100
        if not (y1 < y2 <= y1 + 15):
            continue
        blocked.append((m.start(), m.end()))
        years.append(_Cand(start=m.start(), end=m.end(), mantissa=D(y1), is_year=True, unit="year", period=(y1, y2),
                           low=D(y1), high=D(y2), comparator="range", source="date"))
    for m in _DECADE.finditer(t):
        if _blocked(blocked, m.start(), m.end()):
            continue
        y = int(m.group(1)) * 10
        blocked.append((m.start(), m.end()))
        years.append(_Cand(start=m.start(), end=m.end(), mantissa=D(y), is_year=True, unit="year", period=(y, y + 9),
                           low=D(y), high=D(y + 9), comparator="range", approximate=True, source="date"))
    return blocked, years


def _words_before(t, pos, k):
    return re.findall(r"[a-z$%']+", t[max(0, pos - 60):pos])[-k:]


def _words_after(t, pos, k):
    return re.findall(r"[a-z$%']+", t[pos:pos + 60])[:k]


def _is_year(t: str, c: _Cand) -> bool:
    if c.source != "digit" or c.currency or c.pct or c.scale != 1 or c.negative or c.malformed:
        return False
    span = t[c.start:c.end]
    if not re.fullmatch(r"[0-9]{4}", span):
        return False
    v = int(span)
    if not 1500 <= v <= 2099:
        return False
    after = _words_after(t, c.end, 2)
    before = _words_before(t, c.start, 1)
    gap = re.match(r"[ \-]*", t[c.end:]).end()          # the next word counts only if nothing but space intervenes
    a0 = after[0] if after and t[c.end + gap:].startswith(after[0]) else None
    b0 = before[-1] if before else None
    # a unit word right after it makes it an amount ('2000 km', '2000 rupees', '1500 crore')
    if a0 and (a0 in MEASURES or a0 in CUR_WORDS or a0 in BIG or a0 == "hundred"):
        return False
    if v < 1800:          # historical years only with an explicit temporal preposition ('in 1790')
        return b0 in TEMPORAL_PREP and not (a0 and _is_plural_noun(a0))
    # amount quantifiers ('over 2000', 'nearly 2000'); 'to' / 'around' / 'about' are also used with years
    if b0 in ("over", "than", "about", "around", "nearly", "almost", "least", "some", "only", "just",
              "approximately", "roughly", "to", "upto", "estimated"):
        return b0 in ("to", "around", "about") and v <= YEAR_MAX
    # Style-guide default: an uncommaed 1800-2035 number is a year.  The only noun evidence strong enough to
    # override it is an irregular plural person noun right after it ('2000 people', '1500 children'):
    # a regular -s word is too ambiguous (verbs: '1952 bans', '2023 shows'; attributive years: '2020 results').
    if a0 in IRREGULAR_PLURALS and b0 not in DETERMINERS and b0 not in STRONG_TEMPORAL_PREP:
        return False
    if b0 in TEMPORAL_PREP:
        return True
    return v <= YEAR_MAX


def _is_plural_noun(w: str) -> bool:
    """English plural by morphology: irregular plurals, or -s but not -ss/-us/-is/-ous ('census', 'crisis')."""
    if w in IRREGULAR_PLURALS:
        return True
    if w in STOP or w in S_FINAL_NON_PLURALS or w in TEMPORAL_PREP:
        return False
    return len(w) >= 4 and w.endswith("s") and not w.endswith(("ss", "us", "is", "ous", "'s"))


# ------------------------------------------------------------------ main parser ---
def parse_quantities(text: str, is_snippet: bool = False) -> List[Quantity]:
    """Extract typed quantities from `text`.  `is_snippet=True` strips a corpus scrape-date prefix first."""
    if not text:
        return []
    t = _prep(text)
    sd = extract_snippet_date(text) if is_snippet else None
    blocked, year_cands = _date_spans(t, sd)
    cands = (_digit_candidates(t, blocked) + _word_candidates(t, blocked) + _fraction_candidates(t, blocked)
             + _multiplier_word_candidates(t, blocked))
    # drop word candidates overlapping digit candidates (e.g. '5 million' digit atom already covers 'million')
    cands.sort(key=lambda c: (c.start, -(c.end - c.start), c.weak))
    kept = []
    for c in cands:
        if kept and c.start < kept[-1].end:
            continue
        kept.append(c)
    cands = kept
    # year classification
    for c in cands:
        if _is_year(t, c):
            y = int(c.mantissa)
            c.is_year, c.unit, c.period = True, "year", (y, y)
    cands = sorted(cands + year_cands, key=lambda c: c.start)
    cands = _apply_suffixes(t, cands)
    cands = _merge(t, cands)
    cands = [c for c in cands if not c.weak]
    sents = _sentences(t)
    years = [c for c in cands if c.unit == "year"]
    out = []
    non_year = [c for c in cands if c.unit != "year"]
    for c in cands:
        # context is split only between non-year quantities (a year must not take context words from them)
        prev_end = max((o.end for o in non_year if o is not c and o.end <= c.start), default=None)
        next_start = min((o.start for o in non_year if o is not c and o.start >= c.end), default=None)
        out.append(_finalize(text, t, c, sents, years, cands, prev_end, next_start))
    return out


def _apply_suffixes(t: str, cands: List[_Cand]) -> List[_Cand]:
    for c in cands:
        if c.unit == "year":
            continue
        rest = t[c.end:c.end + 40]
        # percent after word numbers ('five percent')
        if c.source == "word" and not c.pct:
            m = _PCT_AFTER.match(rest)
            if m:
                p = m.group("pct")
                c.pct = "pp" if p.startswith(("percentage p", "pp")) else "bp" if p.startswith(("basis", "bps")) else "percent"
                c.end += m.end(); rest = t[c.end:c.end + 40]
        # currency words after ('35,000 crore rupees', '$5 million dollars', '10 dollars')
        m = re.match(r"\s(?:of\s)?(pounds sterling|[a-z]+)\b", rest)
        if m and m.group(1) in CUR_WORDS and not c.pct:
            code = CUR_WORDS[m.group(1)]
            if not c.currency or _currency_compatible(c.currency, code):
                c.currency = c.currency if c.currency and c.currency != "DOLLAR" else code
                c.end += m.end(); rest = t[c.end:c.end + 40]
                if c.source == "digit" and c.measure == "m?":
                    pass
        # ambiguous bare m/b scale became valid with a trailing currency word ('5m dollars')? keep unscaled: rare
        # multipliers
        m = re.match(r"(?:\s?-?\s?)(times|fold)(?![a-z])", rest)
        if m and not c.pct and not c.currency:
            c.unit = "multiplier"; c.end += m.end(); rest = t[c.end:c.end + 40]
        # '+' / 'or more' / 'and above' / 'or less'
        m = re.match(r"\s?\+|\s(?:or more|or over|and above|and over|plus|or higher|and up)\b", rest)
        if m:
            c.comparator = "ge"; c.end += m.end(); rest = t[c.end:c.end + 40]
        else:
            m = re.match(r"\s(?:or less|or fewer|and below|and under|or lower)\b", rest)
            if m:
                c.comparator = "le"; c.end += m.end(); rest = t[c.end:c.end + 40]
        # measure unit (next token)
        if c.unit is None and not c.pct and c.measure is None:
            m = re.match(r"[\s\-]?(sq\.? ?ft|km/h|°c|°f|°|[a-z]+)(?![a-z])", rest)
            if m:
                w = m.group(1)
                if w in MEASURES:
                    c.measure = MEASURES[w]
                elif w in ("°", "°c", "°f"):
                    c.measure = "degree"
                elif w == "km/h":
                    c.measure = "kmph"
                elif w.startswith("sq"):
                    c.measure = "sqft"
    # standalone multiplier words
    return cands


def _merge(t: str, cands: List[_Cand]) -> List[_Cand]:
    """Ranges ('6-9 months', 'between 5 and 10', '60-70%'), year spans ('from 1994 to 2012' stays two years),
    ratios ('1 in 7', 'one in five')."""
    out: List[_Cand] = []
    i = 0
    while i < len(cands):
        a = cands[i]
        b = cands[i + 1] if i + 1 < len(cands) else None
        if b is not None:
            between = t[a.end:b.start]
            # ---- ratio ------------------------------------------------------------------
            if a.unit is None and b.unit is None and not a.pct and not b.pct and not a.currency and not b.currency \
                    and re.fullmatch(r"\s+(?:in|out of|in every)\s+", between) and b.value > 0 and a.value <= b.value \
                    and a.scale == 1 and b.scale == 1:
                r = (a.value / b.value)
                out.append(_Cand(start=a.start, end=b.end, mantissa=r, unit="ratio", source=a.source,
                                 precision=D("0.0005"), sig_digits=2))
                i += 2
                continue
            # ---- range -------------------------------------------------------------------
            m = re.fullmatch(r"\s*(?:-|to|and)\s*", between)
            pre = _words_before(t, a.start, 3)
            is_between = between.strip() == "and" and pre and pre[-1] == "between"
            if m and (between.strip() != "and" or is_between) and a.unit == b.unit and not (pre and pre[-1] == "from"):
                if a.unit == "year":
                    if a.period and b.period and a.period[0] < b.period[0] <= a.period[0] + 200:
                        y1, y2 = a.period[0], b.period[1]
                        out.append(_Cand(start=a.start, end=b.end, mantissa=D(y1), is_year=True, unit="year",
                                         period=(y1, y2), low=D(y1), high=D(y2), comparator="range", source=a.source))
                        i += 2
                        continue
                elif a.unit in (None, "multiplier") and not a.weak or a.weak and b.source == a.source:
                    # inherit unit/scale/currency from the right endpoint ('6-9 million', '60-70%', '$5-10 bn')
                    a_scale = a.scale if a.scale != 1 or b.scale == 1 else b.scale
                    a_pct = a.pct or b.pct
                    a_cur = a.currency or b.currency
                    if (a.pct is None or a.pct == b.pct) and (a.currency is None or _currency_compatible(a.currency, b.currency or a.currency)):
                        lo = a.mantissa * a_scale * (-1 if a.negative else 1)
                        hi = b.value
                        if lo < hi and (b.pct == a_pct) and (b.currency is None or a_cur):
                            out.append(_Cand(start=a.start, end=b.end, mantissa=hi, scale=D(1), scale_word=b.scale_word or a.scale_word,
                                             currency=a_cur, pct=a_pct, source=a.source, unit=a.unit, low=lo, high=hi,
                                             comparator="range", measure=b.measure or a.measure,
                                             precision=max(a.precision * a_scale, b.precision * b.scale),
                                             sig_digits=max(a.sig_digits, b.sig_digits)))
                            i += 2
                            continue
        out.append(a)
        i += 1
    return out


RELATIVE_PERIOD = (-1, -1)     # 'last year', 'ago', ...: a period exists but is not a calendar year
_REL_TIME = re.compile(r"^[^.;]{0,12}?\b(?:last|this|next|previous|past|coming) (?:year|month|week|decade|quarter)\b|"
                       r"^[^.;]{0,15}?\bago\b|^[^.;]{0,12}?\b(?:a|one) year (?:earlier|later|before)\b")
_REL_TIME_BEFORE = re.compile(r"\b(?:last|this|next|previous|past) (?:year|month|week|decade|quarter),?\s*[^.;]{0,6}$")


def _finalize(orig: str, t: str, c: _Cand, sents, years, neighbours=(), prev_end=None, next_start=None) -> Quantity:
    # ---- comparator / approximation (text before) -------------------------------------
    before = t[max(0, c.start - 40):c.start]
    comparator, approx = c.comparator, c.approximate
    if comparator == "eq" and c.unit != "year":
        for rx, comp, ap in _COMP_RES:
            if rx.search(before):
                comparator, approx = comp, ap or approx
                break
    if comparator == "approx":
        approx = True
    # ---- change direction ----------------------------------------------------------------
    change = c.change
    bw = _words_before(t, c.start, 7)
    aw = _words_after(t, c.end, 2)
    # 'by X' after a change verb anywhere in the preceding clause: 'cut income taxes by 30 percent'
    by_clause = bw[:-1] if bw and bw[-1] == "by" else []
    if by_clause and re.search(r"[,;:]", t[max(0, c.start - 60):c.start]):
        tail = t[max(0, c.start - 60):c.start]
        by_clause = re.findall(r"[a-z$%']+", re.split(r"[,;:]", tail)[-1])[:-1]
    if c.unit not in ("year",) and change is None:
        if bw and (bw[-1] in UP_WORDS or any(w in UP_WORDS for w in by_clause)):
            change = "up"
        elif bw and (bw[-1] in DOWN_WORDS or any(w in DOWN_WORDS for w in by_clause)):
            change = "down"
        elif aw and aw[0] in ("increase", "rise", "growth", "jump", "hike", "surge", "gain", "spike"):
            change = "up"
        elif aw and aw[0] in ("decrease", "drop", "decline", "fall", "cut", "reduction", "dip", "plunge"):
            change = "down"
    # ---- unit type -----------------------------------------------------------------------
    if c.unit in ("year", "ratio", "multiplier"):
        unit = c.unit
    elif c.pct == "pp":
        unit = "pp"
    elif c.pct == "bp":
        unit = "pp"
    elif c.pct == "percent":
        unit = "percent"
    elif c.currency:
        unit = "currency"
    else:
        unit = "count"
    # ---- value / interval ----------------------------------------------------------------
    if c.comparator == "range" and c.low is not None:
        value, low, high = None, c.low, c.high
        comparator = "range"
    else:
        value = c.value
        if c.pct == "bp":
            value = value / 100
        low = high = value
        if comparator in ("gt", "ge"):
            high = INF
        elif comparator in ("lt", "le"):
            low = NINF
    if unit == "pp" and c.pct == "bp" and c.comparator == "range" and c.low is not None:
        low, high = low / 100, high / 100
    precision = c.precision * (c.scale if c.source == "digit" and c.comparator != "range" else 1)
    if c.pct == "bp":
        precision = precision / 100
    round_number = c.sig_digits <= 2 and c.unit != "year"
    # ---- sentence-level context --------------------------------------------------------
    sa, sb = _sentence_of(sents, c.start)
    # a word belongs to its NEAREST quantity: the window stops at the midpoint to a neighbouring quantity
    lo_lim = max(sa, (prev_end + c.start) // 2) if prev_end is not None and prev_end <= c.start else sa
    hi_lim = min(sb, (c.end + next_start) // 2) if next_start is not None and next_start >= c.end else sb
    left_words = [(m.start(), m.group()) for m in _WORD.finditer(t, lo_lim, c.start)]
    right_words = [(m.start(), m.group()) for m in _WORD.finditer(t, c.end, hi_lim)]
    sent_left = [(m.start(), m.group()) for m in _WORD.finditer(t, sa, c.start)]
    sent_right = [(m.start(), m.group()) for m in _WORD.finditer(t, c.end, sb)]
    skip = STOP | NUM_WORDS | set(MONTHS_EN) | set(CUR_WORDS) | set(MEASURES) | {"lakh", "crore", "rs", "percent", "per",
                                                                                 "cent", "times", "fold", "approx"}

    def content(ws):
        res = []
        for _, w in ws:
            w = w.strip("'-")
            if len(w) < 3 or w in skip:
                continue
            res.append(_stem(w))
        return res

    lc, rc = content(left_words)[-5:], content(right_words)[:5]
    context = tuple(dict.fromkeys(lc + rc))
    head = tuple(rc[:3])
    left_head = tuple(lc[-2:])
    measure = c.measure
    prev_w = _words_before(t, c.start, 1)
    if measure is None and unit in ("count",) and c.comparator != "range":
        if prev_w and prev_w[-1] in ID_NOUNS and re.search(r"[a-z]\s?$", t[max(0, c.start - 2):c.start]):
            measure = "id:" + prev_w[-1]           # 'article 370' (directly adjacent, no punctuation between)
        elif re.search(r"(?:^|[^a-z])(?:no\.|nos\.|#)\s?$", t[max(0, c.start - 5):c.start]):
            measure = "id:number"                  # 'no. 8617', '#5'; a bare 'no' is negation ('no, 6 lakh')
    sent_words = {w.strip("'-") for _, w in sent_left + sent_right}
    debunk = bool(sent_words & DEBUNK_WORDS) or "not true" in t[sa:sb]
    neg_window = [w for _, w in sent_left[-3:]]
    negated = any(w in NEGATIONS or w.endswith("n't") for w in neg_window)
    # ---- time period ---------------------------------------------------------------------
    # relative expressions right next to the quantity ('last year', '2 years ago') -> RELATIVE (unknown);
    # otherwise the nearest year in the same sentence that is not separated from it by another quantity
    if unit == "year":
        period = c.period
    elif _REL_TIME.search(t[c.end:c.end + 30]) or _REL_TIME_BEFORE.search(t[max(0, c.start - 25):c.start]):
        period = RELATIVE_PERIOD
    else:
        best, bd = None, None
        for y in years:
            if y is c or not (sa <= y.start < sb):
                continue
            a, b = (y.end, c.start) if y.end <= c.start else (c.end, y.start)
            if any(o is not c and o is not y and o.unit != "year" and a <= o.start < b for o in neighbours):
                continue
            dist = b - a
            if bd is None or dist < bd:
                best, bd = y, dist
        period = best.period if best else None
    return Quantity(text=orig[c.start:c.end], start=c.start, end=c.end, value=value, low=low, high=high, unit=unit,
                    currency=c.currency if unit == "currency" else None, measure=measure, scale=c.scale,
                    scale_word=c.scale_word, comparator=comparator, approximate=approx, round_number=round_number,
                    precision=precision, change=change, context=context, period=period, negated=negated,
                    debunk_cue=debunk, source=c.source, malformed=c.malformed, head=head,
                    left_head=left_head)


def quantity_at(quantities: Sequence[Quantity], offset: int, slack: int = 3) -> Optional[Quantity]:
    """The quantity whose span covers `offset` (or starts within `slack` chars of it)."""
    best = None
    for q in quantities:
        if q.start - slack <= offset < q.end:
            if best is None or abs(q.start - offset) < abs(best.start - offset):
                best = q
    return best


# ------------------------------------------------------------------ alignment -----
def _currency_compatible(a: Optional[str], b: Optional[str]) -> bool:
    if a == b:
        return True
    if a is None or b is None:
        return False
    if "DOLLAR" in (a, b):
        other = b if a == "DOLLAR" else a
        return other.endswith("D") and other not in ("NGN",)   # USD, AUD, CAD, NZD, HKD, SGD
    return False


def _norm_unit(q: Quantity):
    """(unit family, low, high, value, precision) with ratios and percents on one scale (fraction)."""
    if q.unit == "percent":
        f = D(100)
        return "fraction", q.low / f, q.high / f, (q.value / f if q.value is not None else None), q.precision / f
    if q.unit == "ratio":
        return "fraction", q.low, q.high, q.value, q.precision
    return q.unit, q.low, q.high, q.value, q.precision


def _rel_tol(q: Quantity) -> Decimal:
    if q.unit == "year":
        return D(0)                     # years are compared exactly (precision 0.5 still applies)
    if q.approximate:
        return TOL_APPROX
    if q.round_number:
        return TOL_ROUND
    return TOL_EXACT


def shared_context(cq: Quantity, pq: Quantity) -> Tuple[str, ...]:
    return tuple(sorted((set(cq.context) & set(pq.context)) - GENERIC))


def property_overlap(cq: Quantity, pq: Quantity) -> bool:
    """CONFLICT needs evidence that both numbers measure the same thing, from English noun-phrase structure:
    the measured noun sits in the same position relative to the number in both statements: after it
    ('39 states', '5% of voters', '$5bn in aid') or before it ('unemployment rate of 5%', 'the death toll was 40,000').
    So the words after the claim number must overlap the words after the passage number, or the words before
    must overlap the words before.  Mixing sides ('$1.3 trillion deficit' vs '...office: $9.1 trillion') is not
    evidence.  If neither side has any property word the check cannot be made and does not block."""
    ch, ph = set(cq.head) - GENERIC, set(pq.head) - GENERIC
    cl, pl = set(cq.left_head) - GENERIC, set(pq.left_head) - GENERIC
    if not (ch or cl) or not (ph or pl):
        return True
    if cq.unit == "count" and ch and ph:
        return bool(ch & ph)        # a numeral modifies the noun AFTER it: '900 lighthouses' vs '9,000 harbours'
    return bool(ch & ph) or bool(cl & pl)


def _periods_aligned(a, b, strict=True) -> Optional[bool]:
    """True = aligned, False = clearly different, None = unknown (exactly one side has a period)."""
    if a == RELATIVE_PERIOD or b == RELATIVE_PERIOD:
        return None                     # 'last year' cannot be placed on the calendar
    if a is None and b is None:
        return True
    if a is None or b is None:
        return None if strict else True
    return a[0] <= b[1] and b[0] <= a[1]


def value_relation(cq: Quantity, pq: Quantity) -> Tuple[str, Optional[float]]:
    """'equal' | 'different' | 'gray' | 'consistent' plus the relative difference (point values only).
    Units must already be compatible."""
    _, cl, ch, cv, cp = _norm_unit(cq)
    _, pl, ph, pv, pp = _norm_unit(pq)
    mags = [abs(x) for x in (cl, ch, pl, ph) if x.is_finite()]
    mag = max(mags) if mags else D(0)
    c_ref = abs(cv) if cv is not None and cv.is_finite() else mag
    p_ref = abs(pv) if pv is not None and pv.is_finite() else mag
    tol = max(_rel_tol(cq) * c_ref, _rel_tol(pq) * p_ref, cp, pp)
    margin = CONFLICT_MARGIN * mag
    rel = None
    if cv is not None and pv is not None and cq.comparator in ("eq", "approx") and pq.comparator in ("eq", "approx"):
        denom = max(abs(cv), abs(pv))
        rel = float(abs(cv - pv) / denom) if denom else 0.0
    # gap between intervals (0 when they overlap)
    if pl > ch:
        gap = pl - ch
    elif cl > ph:
        gap = cl - ph
    else:
        gap = D(0)
    if gap > tol + margin:
        return "different", rel
    c_bound = cq.comparator in ("gt", "ge", "lt", "le")
    p_bound = pq.comparator in ("gt", "ge", "lt", "le")
    if c_bound and not p_bound:
        # claim 'more than 100' vs passage '150': satisfied with room beyond the tolerance -> equal
        if pq.comparator == "range":
            inside = pl > cl + tol if cq.comparator in ("gt", "ge") else ph < ch - tol
        else:
            inside = (pv > cv + tol) if cq.comparator in ("gt", "ge") else (pv < cv - tol)
            if cq.comparator in ("ge",) and abs(pv - cv) <= tol or cq.comparator in ("le",) and abs(pv - cv) <= tol:
                inside = True
        return ("equal" if inside else "gray"), rel
    if p_bound:
        return ("consistent" if gap == 0 else "gray"), rel
    # both points / ranges
    if cq.comparator != "range" and pq.comparator != "range":
        return ("equal" if abs(cv - pv) <= tol else "gray"), rel
    if cq.comparator != "range":
        return ("equal" if pl - tol <= cv <= ph + tol else "gray"), rel
    if pq.comparator != "range":
        return ("equal" if cl - tol <= pv <= ch + tol else "gray"), rel
    same = abs(cl - pl) <= tol and abs(ch - ph) <= tol
    return ("equal" if same else "consistent" if gap == 0 else "gray"), rel


def align(cq: Quantity, pq: Quantity, *, min_shared: int = 1, min_shared_conflict: int = 2,
          strict_period: bool = True) -> Alignment:
    """MATCH / CONFLICT / UNKNOWN for one claim quantity vs one passage quantity (conservative).
    MATCH needs >= min_shared shared (non-generic, stemmed) context words; CONFLICT needs >= min_shared_conflict,
    the same unit type / currency / measure / change status, and an aligned time period."""
    cu, pu = _norm_unit(cq)[0], _norm_unit(pq)[0]
    if cu != pu:
        return Alignment(UNKNOWN, f"unit_mismatch:{cq.unit}/{pq.unit}")
    if cq.unit == "currency" and not _currency_compatible(cq.currency, pq.currency):
        return Alignment(UNKNOWN, f"currency_mismatch:{cq.currency}/{pq.currency}")
    if (cq.measure or pq.measure) and cq.measure != pq.measure:
        return Alignment(UNKNOWN, f"measure_mismatch:{cq.measure}/{pq.measure}")
    shared = shared_context(cq, pq)
    if cq.unit == "year":
        rel, _ = value_relation(cq, pq)
        if rel == "equal" and len(shared) >= min_shared:
            return Alignment(MATCH, "same_year", shared)
        return Alignment(UNKNOWN, "year_not_compared_for_conflict" if rel == "different" else "year_other", shared)
    if (cq.measure or "").startswith("id:"):
        # identifiers are on a nominal scale: equal labels can MATCH, different labels say nothing
        rel, _ = value_relation(cq, pq)
        if rel == "equal" and len(shared) >= min_shared:
            return Alignment(MATCH, "same_label", shared)
        return Alignment(UNKNOWN, "label_not_compared_for_conflict", shared)
    if cq.change != pq.change:
        return Alignment(UNKNOWN, f"change_mismatch:{cq.change}/{pq.change}", shared)
    if len(shared) < min_shared:
        return Alignment(UNKNOWN, "no_shared_context", shared)
    pa = _periods_aligned(cq.period, pq.period, strict_period)
    if pa is False:
        return Alignment(UNKNOWN, "period_mismatch", shared)
    rel, rd = value_relation(cq, pq)
    if rel == "equal":
        return Alignment(MATCH, "value_equal", shared, rd)
    if rel == "different":
        if len(shared) < min_shared_conflict:
            return Alignment(UNKNOWN, "weak_context_for_conflict", shared, rd)
        if pa is None:
            return Alignment(UNKNOWN, "period_unknown_for_conflict", shared, rd)
        if not property_overlap(cq, pq):
            return Alignment(UNKNOWN, "head_mismatch", shared, rd)
        if cq.malformed or pq.malformed:
            return Alignment(UNKNOWN, "malformed_number", shared, rd)
        _, cl, ch, cv, _ = _norm_unit(cq)
        _, pl, ph, pv, _ = _norm_unit(pq)
        if cv is not None and pv is not None and cv.is_finite() and pv.is_finite() and min(abs(cv), abs(pv)) > 0:
            ratio = max(abs(cv), abs(pv)) / min(abs(cv), abs(pv))
            if ratio > MAX_CONFLICT_RATIO:
                return Alignment(UNKNOWN, "implausible_ratio", shared, rd)
        return Alignment(CONFLICT, "value_different", shared, rd)
    return Alignment(UNKNOWN, f"value_{rel}", shared, rd)


def align_texts(claim: str, passage: str, *, is_snippet: bool = True, **kw):
    """All (claim quantity, passage quantity, Alignment) triples for one claim-passage pair."""
    cqs = parse_quantities(claim)
    pqs = parse_quantities(passage, is_snippet=is_snippet)
    return [(c, p, align(c, p, **kw)) for c in cqs for p in pqs]


def claim_quantity_verdicts(claim_qs: Sequence[Quantity], passage_qs: Sequence[Quantity], **kw):
    """Per claim quantity, the passage-level verdict:
      MATCH    if any passage quantity matches (a match overrides conflicts: passages often list several figures),
      CONFLICT if some passage quantity conflicts AND no passage quantity with the same strong context is
               compatible with the claim (value 'consistent' or in the gray zone): such a passage is ambiguous,
      UNKNOWN  otherwise.
    Returns list of (claim quantity, label, passage quantity or None, Alignment or None)."""
    min_c = kw.get("min_shared_conflict", 2)
    res = []
    for c in claim_qs:
        match = conflict = None
        compatible = False
        for p in passage_qs:
            a = align(c, p, **kw)
            if a.label == MATCH:
                match = (p, a)
                break
            if a.label == CONFLICT and conflict is None:
                conflict = (p, a)
            elif a.reason in ("value_gray", "value_consistent") and len(a.shared_context) >= min_c:
                compatible = True
        if match:
            res.append((c, MATCH, *match))
        elif conflict and not compatible:
            res.append((c, CONFLICT, *conflict))
        else:
            res.append((c, UNKNOWN, None, None))
    return res


# ------------------------------------------------------------------ canonical tokens
def _tok_num(d: Decimal) -> str:
    s = _fmt(d)
    return s.replace("-", "neg").replace(".", "p")


def canonical_tokens_for(q: Quantity) -> List[str]:
    """Typed tokens for one quantity.  '.' becomes 'p' and '-' becomes 'neg' so BM25 word tokenisers
    (\\w\\w+) keep each token whole."""
    if q.unit == "year":
        y0, y1 = q.period
        return [f"year_{y}" for y in dict.fromkeys((y0, y1))]
    prefix = {"count": "num", "percent": "pct", "pp": "pp", "ratio": "ratio", "multiplier": "mult"}.get(q.unit)
    if q.unit == "currency":
        prefix = f"cur_{(q.currency or 'unk').lower()}"
    vals = [q.value] if q.value is not None and q.comparator != "range" else [q.low, q.high]
    return [f"{prefix}_{_tok_num(v)}" for v in vals if v is not None and v.is_finite()]


def canonical_numeric_tokens(text: str, is_snippet: bool = False) -> List[str]:
    """Canonical numeric tokens for BM25 (Member 2, R2): '40,000' -> num_40000, '5%' -> pct_5,
    '$1.2bn' -> cur_dollar_1200000000, '1,00,000' -> num_100000, 'five million' -> num_5000000,
    'in 2019' -> year_2019, '2017-18' -> year_2017 year_2018, '1 in 5' -> ratio_0p2.
    Snippet date prefixes, dates' day/month parts, times and identifiers produce no tokens."""
    out = []
    for q in parse_quantities(text, is_snippet=is_snippet):
        out.extend(canonical_tokens_for(q))
    return out


__all__ = ["Quantity", "SnippetDate", "Alignment", "MATCH", "CONFLICT", "UNKNOWN", "parse_quantities",
           "extract_snippet_date", "quantity_at", "align", "align_texts", "claim_quantity_verdicts",
           "value_relation", "shared_context", "canonical_numeric_tokens", "canonical_tokens_for", "__version__"]
