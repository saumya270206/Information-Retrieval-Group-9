"""Unit tests for src/numeric_reasoning.py (Member 5).  Run from the repo root:  python -m pytest tests -q"""
from decimal import Decimal as D

import pytest

from src.numeric_reasoning import (CONFLICT, MATCH, UNKNOWN, align, canonical_numeric_tokens, claim_quantity_verdicts,
                                   extract_snippet_date, parse_quantities, quantity_at)


def one(text, **kw):
    qs = parse_quantities(text, **kw)
    assert len(qs) == 1, f"expected 1 quantity in {text!r}, got {[(q.text, q.unit) for q in qs]}"
    return qs[0]


def main_q(text, **kw):
    """the single non-year quantity of `text` (or its single year if it only has a year)"""
    qs = parse_quantities(text, **kw)
    non_year = [q for q in qs if q.unit != "year"]
    pick = non_year if non_year else qs
    assert len(pick) == 1, f"expected 1 main quantity in {text!r}, got {[(q.text, q.unit) for q in qs]}"
    return pick[0]


def pa(claim, passage, **kw):
    """align the main quantity of `claim` with the main quantity of `passage`"""
    return align(main_q(claim), main_q(passage, is_snippet=True), **kw)


# --------------------------------------------------------------- known failures of src/numeric.py ----
@pytest.mark.parametrize("text,value", [
    ("Rs 1,44,000 annually", D(144000)),          # Indian grouping
    ("income upto Rs. 5,00,000.", D(500000)),
    ("1,12,000 people", D(112000)),
    ("40,000 children", D(40000)),                # western grouping
    ("1,234,567 votes", D(1234567)),
])
def test_comma_grouping(text, value):
    assert one(text).value == value


@pytest.mark.parametrize("text,value", [
    ("28 lakh infected", D(2_800_000)),
    ("Rs 35,000 crore", D(350_000_000_000)),
    ("Rs 2.8 lakh crores", D("2.8e12")),
    ("₹2 lakh crore loan", D("2e12")),
    ("six lakh workers", D(600_000)),
    ("1 cr", None),                                # bare 'cr' without currency is not a scale
])
def test_lakh_crore(text, value):
    q = one(text)
    if value is None:
        assert q.value == 1 and q.scale == 1
    else:
        assert q.value == value


def test_bare_m_is_not_million_without_currency():
    q = one("a 5m tall statue")
    assert q.value == 5 and q.measure == "m?"
    assert one("$360m of taxpayer money").value == D(360_000_000)
    assert one("£900M").value == D(900_000_000)
    assert one("N6.8m at Kano zoo").currency == "NGN"


def test_percent_vs_percentage_points_are_distinct_units():
    assert one("unemployment 5%").unit == "percent"
    assert one("5 percent").unit == "percent"
    assert one("5 per cent").unit == "percent"
    assert one("within 2 percentage points").unit == "pp"
    assert one("rose 0.3 percentage point").unit == "pp"
    q = one("cut by 25 basis points")
    assert q.unit == "pp" and q.value == D("0.25")


@pytest.mark.parametrize("text,value", [
    ("five million people", D(5_000_000)),
    ("two hundred and fifty thousand", D(250_000)),
    ("one and a half million jobs", D(1_500_000)),
    ("half a million", D(500_000)),
    ("a dozen eggs", D(12)),
    ("twenty-five years", D(25)),
    ("a million dollars", D(1_000_000)),
    ("two lakh crore rupees", D("2e12")),
])
def test_word_numbers(text, value):
    assert one(text).value == value


def test_word_number_with_percent_and_currency():
    assert one("five percent of voters").unit == "percent"
    q = one("a million dollars")
    assert q.unit == "currency" and q.currency == "DOLLAR"


@pytest.mark.parametrize("text", ["no one knows", "one of the best", "a one-term proposition", "thousands of people",
                                  "hundreds of homes", "dozens of rockets", "for the first time",
                                  "the first half"])
def test_not_quantities_words(text):
    assert parse_quantities(text) == []


@pytest.mark.parametrize("text", ["covid-19 vaccines", "COVID-19", "the G20 summit", "5G towers", "9/11 attacks",
                                  "open 24/7", "at 10:30 pm", "the 1st time", "an mp4 file", "a MiG-21 jet",
                                  "f-16 fighters", "h1n1 flu", "at 5 pm"])
def test_identifiers_times_ordinals_are_not_quantities(text):
    assert parse_quantities(text) == []


# --------------------------------------------------------------- dates ----------------------------------
@pytest.mark.parametrize("text,year,month,day", [
    ("21 feb 2023  a winter storm warning", 2023, 2, 21),
    ("2021-03-08  tier 3 and 4 restrictions", 2021, 3, 8),
    ("dec 9, 2021  the farmers were protesting", 2021, 12, 9),
    ("27 lug 2023  in london today", 2023, 7, 27),
    ("20 juil. 2023  former vice president", 2023, 7, 20),
    ("18 set 2017  passing the dream act", 2017, 9, 18),
    ("27 nov. 2016  when gov. scott walker", 2016, 11, 27),
    ("99 sept. 2019  text", None, None, None),   # day 99 invalid
])
def test_snippet_date_prefix(text, year, month, day):
    sd = extract_snippet_date(text)
    if year is None:
        assert sd is None
    else:
        assert (sd.year, sd.month, sd.day) == (year, month, day)


@pytest.mark.parametrize("text", ["277 share 34k views 1 year ago", "the 2019 budget", "5 days later"])
def test_no_snippet_date(text):
    assert extract_snippet_date(text) is None


def test_snippet_date_prefix_is_not_a_quantity():
    qs = parse_quantities("21 feb 2023  a storm hit 40 towns", is_snippet=True)
    assert [q.value for q in qs] == [D(40)]
    qs = parse_quantities("2017-12-12  1313 would weaken the law", is_snippet=True)
    assert all(q.text != "2017" and q.text != "12" for q in qs)


def test_dates_in_body_give_only_a_year():
    qs = parse_quantities("in an announcement on july 24, 2012, nasa said that 97 percent melted")
    assert [(q.unit, q.text) for q in qs] == [("year", "2012"), ("percent", "97 percent")]
    assert qs[1].period == (2012, 2012)
    assert [q.unit for q in parse_quantities("on 12/03/2021 the rally")] == ["year"]
    assert parse_quantities("on march 15 they met") == []


def test_years_vs_counts():
    assert one("in 2019").unit == "year"
    assert one("since 1994").unit == "year"
    assert one("2,000 new mosques").unit == "count"
    assert one("2000 people").unit == "count"
    # style-guide convention: without a separator, a regular -s word is not enough evidence for a count
    # (verbs and attributive years look the same: '1952 bans', '2020 results'), so it stays a year
    assert one("the act of 1952 bans muslims").unit == "year"
    assert one("over 2000 people").unit == "count"
    assert one("Rs 2000 note").unit == "currency"
    assert one("the 2019 elections").unit == "year"


def test_year_ranges_and_decades():
    q = one("in the 2017-18 budget")
    assert q.unit == "year" and q.period == (2017, 2018)
    assert one("for 2021-2022").period == (2021, 2022)
    assert one("the 2011-13 state budget").period == (2011, 2013)
    assert one("in the 1980s").period == (1980, 1989)
    assert one("between 2015 and 2020").period == (2015, 2020)
    qs = parse_quantities("grown from 1994 to 2012")       # 'from X to Y' stays two years
    assert [q.period for q in qs] == [(1994, 1994), (2012, 2012)]


# --------------------------------------------------------------- comparators / ranges / ratios ----------
@pytest.mark.parametrize("text,comp,approx", [
    ("more than 100,000 people", "gt", False), ("over 500 deaths", "gt", False), ("at least 500", "ge", False),
    ("less than 10 percent", "lt", False), ("up to 30%", "le", False), ("nearly 40 people", "approx", True),
    ("about $5 million", "approx", True), ("some 300 workers", "approx", True), ("500+ deaths", "ge", False),
    ("500 or more", "ge", False), ("40 people", "eq", False),
])
def test_comparators(text, comp, approx):
    q = one(text)
    assert (q.comparator, q.approximate) == (comp, approx)


def test_bounds_intervals():
    q = one("more than 100 cases")
    assert q.low == 100 and q.high == D("Infinity")
    q = one("less than 10 cases")
    assert q.high == 10 and q.low == D("-Infinity")


@pytest.mark.parametrize("text,low,high,unit", [
    ("6-9 months", 6, 9, "count"), ("60-70% of deaths", 60, 70, "percent"), ("between 5 and 10 percent", 5, 10, "percent"),
    ("three to eight percentage points", 3, 8, "pp"), ("6-9 million doses", 6_000_000, 9_000_000, "count"),
    ("$5-10 billion", 5_000_000_000, 10_000_000_000, "currency"), ("12 to 17 year-olds", 12, 17, "count"),
])
def test_ranges(text, low, high, unit):
    q = one(text)
    assert (q.comparator, q.low, q.high, q.unit) == ("range", D(low), D(high), unit)


def test_from_to_is_not_a_range():
    qs = parse_quantities("rose from 5 to 8 percent")
    assert len(qs) == 2


@pytest.mark.parametrize("text,value", [("1 in 7 chance", D(1) / D(7)), ("one in five children", D("0.2")),
                                        ("1 out of 3 people", D(1) / D(3)), ("two-thirds of voters", D("0.6667")),
                                        ("half of all adults", D("0.5"))])
def test_ratios(text, value):
    q = one(text)
    assert q.unit == "ratio" and q.value == value


@pytest.mark.parametrize("text,value,change", [("10 times higher", 10, None), ("a 10-fold rise", 10, "up"),
                                               ("doubled the budget", 2, "up"), ("halved the deficit", D("0.5"), "down"),
                                               ("twice as many", 2, None)])
def test_multipliers(text, value, change):
    q = one(text)
    assert (q.unit, q.value, q.change) == ("multiplier", D(value), change)


def test_change_direction():
    assert one("unemployment rose by 5%").change == "up"
    assert one("prices fell 3 percent").change == "down"
    assert one("a 5% increase").change == "up"
    assert one("unemployment is 5%").change is None
    assert one("grew to 5 million").change is None


def test_negative_and_measures():
    q = one("stored at -80 degrees")
    assert q.value == -80 and q.measure == "degree" and q.text == "-80"
    assert one("5 days").measure == "day"
    assert one("a five-year-old girl").measure == "year"
    assert one("300 km").measure == "km"


def test_malformed_grouping_flagged():
    assert one("a fine of Rs 1,50,00").malformed


def test_decimal_and_precision():
    q = one("an efficacy of 50.4%")
    assert isinstance(q.value, D) and q.value == D("50.4") and q.precision == D("0.05")
    assert one("3.8 million").precision == D("50000")


def test_offsets_refer_to_original_text():
    text = "İstanbul – “Unemployment” hit 5 % in 2019; ₹2 lakh crore was spent — about 40,000 jobs"
    for q in parse_quantities(text):
        assert text[q.start:q.end] == q.text


def test_case_insensitive():
    a = [(q.value, q.unit) for q in parse_quantities("FIVE MILLION people, $7B, 40 PERCENT")]
    b = [(q.value, q.unit) for q in parse_quantities("five million people, $7b, 40 percent")]
    assert a == b


def test_context_and_period():
    q = one("Unemployment rate hit 5% last month")
    assert "unemployment" in q.context and "rate" in q.context
    qs = parse_quantities("In 2019, the unemployment rate was 5%. In 2021 inflation was 8%.")
    pct = [q for q in qs if q.unit == "percent"]
    assert pct[0].period == (2019, 2019) and pct[1].period == (2021, 2021)


def test_debunk_and_negation_cues():
    q = one("The claim that 40,000 children disappear is false", )
    assert q.debunk_cue
    assert one("it is not 5 percent").negated


def test_quantity_at():
    text = "In 2019, $1,000 was paid"
    qs = parse_quantities(text)
    assert quantity_at(qs, text.index("$")).text == "$1,000"
    assert quantity_at(qs, text.index("2019")).unit == "year"
    assert quantity_at(qs, text.index("paid")) is None


# --------------------------------------------------------------- alignment ------------------------------
def test_plan_examples():
    assert pa("unemployment was 5%", "unemployment was 5%").label == MATCH
    assert pa("unemployment was 5%", "inflation was 5%").label == UNKNOWN
    # the plan's "potential CONFLICT": with one shared word it is only reported when min_shared_conflict=1;
    # the default needs two shared property words (single-word overlaps were mostly false conflicts on train)
    a = pa("unemployment was 5%", "unemployment was 8%")
    assert a.label == UNKNOWN and a.reason == "weak_context_for_conflict"
    assert pa("unemployment was 5%", "unemployment was 8%", min_shared_conflict=1).label == CONFLICT
    assert pa("Texas unemployment was 5%", "Texas unemployment was 8%").label == CONFLICT
    assert pa("unemployment increased by 5%", "unemployment increased by 5 percentage points").label != MATCH


def test_unit_currency_measure_mismatch_unknown():
    assert pa("salaries of $5 million", "salaries of £5 million").label == UNKNOWN
    assert pa("salaries of $5 million", "salaries of 5 million dollars").label == MATCH
    assert pa("the strike lasted 5 days", "the strike lasted 5 years").label == UNKNOWN
    assert pa("5% of voters", "5 voters").label == UNKNOWN


def test_conflict_needs_period_alignment():
    assert pa("Texas unemployment was 5% in 2019", "Texas unemployment was 8% in 2020").label == UNKNOWN
    assert pa("Texas unemployment was 5% in 2019", "in 2019 Texas unemployment was 8%").label == CONFLICT
    a = pa("Texas unemployment was 5%", "in 2019 Texas unemployment was 8%")
    assert a.label == UNKNOWN and a.reason == "period_unknown_for_conflict"
    assert pa("Texas unemployment was 5%", "in 2019 Texas unemployment was 8%", strict_period=False).label == CONFLICT
    # relative time ('last year') cannot be aligned with a calendar year -> no conflict
    a = pa("Texas unemployment was 5% last year", "in 2019 Texas unemployment was 8%", strict_period=False)
    assert a.label == UNKNOWN


def test_years_never_conflict():
    assert pa("bushfires in 2019 burned", "bushfires in 2017 burned").label == UNKNOWN
    assert pa("bushfires in 2019 burned", "bushfires in 2019 burned").label == MATCH


def test_tolerances_and_gray_zone():
    assert pa("40,000 children disappear", "40,000 children disappear").label == MATCH
    assert pa("40,000 children disappear", "42,000 children disappear").label == UNKNOWN      # gray zone
    assert pa("40,000 children disappear", "400,000 children disappear").label == CONFLICT    # x10 (Task 7)
    assert pa("40,000 children disappear", "4 children disappear").label == UNKNOWN           # implausible ratio
    assert pa("efficacy of 50%", "efficacy of 50.4%").label == MATCH
    assert pa("nearly 40 people killed", "41 people killed").label == MATCH
    assert pa("5 million vaccinated", "5.3 million vaccinated").label == MATCH


def test_comparators_and_ranges_align():
    assert pa("more than 100,000 protesters marched", "150,000 protesters marched").label == MATCH
    assert pa("more than 100,000 protesters marched", "50,000 protesters marched").label == CONFLICT
    assert pa("more than 100,000 protesters marched", "100,000 protesters marched").label == UNKNOWN
    assert pa("60-70% of deaths", "65% of deaths").label == MATCH
    assert pa("65% of deaths", "60-70% of deaths").label == MATCH
    assert pa("200 children vaccinated", "less than 100 children vaccinated").label == CONFLICT
    assert pa("50 children vaccinated", "less than 100 children vaccinated").label == UNKNOWN    # consistent, not confirmed


def test_ratio_vs_percent():
    assert pa("1 in 5 children are obese", "20% of children are obese").label == MATCH
    assert pa("1 in 5 children are obese", "60% of children are obese").label == CONFLICT


def test_change_vs_level_unknown():
    assert pa("unemployment rose by 5%", "unemployment was 5%").label == UNKNOWN


def test_match_overrides_conflict_in_passage():
    c = parse_quantities("unemployment was 5%")
    p = parse_quantities("unemployment was 8% before falling; unemployment was 5% after", is_snippet=True)
    res = claim_quantity_verdicts(c, p)
    assert res[0][1] == MATCH


# --------------------------------------------------------------- canonical tokens -----------------------
def test_canonical_tokens():
    toks = canonical_numeric_tokens("The 40,000 children, 5% and $1.2bn in 2019; 1 in 5; 2017-18; 3.5 percent")
    assert toks == ["num_40000", "pct_5", "cur_dollar_1200000000", "year_2019", "ratio_0p2", "year_2017", "year_2018",
                    "pct_3p5"]
    assert canonical_numeric_tokens("1,00,000") == canonical_numeric_tokens("100,000") == ["num_100000"]
    assert canonical_numeric_tokens("five million") == canonical_numeric_tokens("5 million") == ["num_5000000"]
    assert canonical_numeric_tokens("21 feb 2023  covid-19 cases", is_snippet=True) == []
    assert all(t.replace("_", "a").isalnum() for t in toks)     # survives \w\w+ tokenisers


# --------------------------------------------------------------- regressions from the train-sample review -----
def test_space_thousands_and_leading_zeros():
    qs = [q for q in parse_quantities("since 1994, 5 000 farms were transferred") if q.unit != "year"]
    assert [q.value for q in qs] == [D(5000)]
    assert parse_quantities("code 000 and 007") == []
    assert [q.value for q in parse_quantities("the 3 100-metre races")] == [D(3), D(100)]


def test_historical_years():
    qs = parse_quantities("In 1790, the first Congress; in 1798, Congress also required it")
    assert [q.unit for q in qs] == ["year", "year"]
    assert one("1750 soldiers").unit == "count"


def test_more_measures():
    assert one("aspirin 100 mg daily").measure == "mg"
    assert one("79 cents for every dollar").measure == "cent"


def test_context_belongs_to_nearest_quantity():
    qs = parse_quantities("Zelenskyy makes $11 million a month and has a net worth of $596 million.")
    assert "worth" not in qs[0].context and "worth" in qs[1].context


def test_change_verb_earlier_in_clause():
    assert one("a flat tax that cut income taxes by 30 percent").change == "down"
    assert one("the state raised spending on schools by 12 percent").change == "up"
    assert one("prices were increased for consumers by 4 percent").change == "up"


def test_relative_period():
    q = [q for q in parse_quantities("from 60.6 percent in 2009 to 75.1 percent last year") if q.unit == "percent"]
    assert q[0].period == (2009, 2009) and q[1].period == (-1, -1)


def test_compatible_figure_suppresses_conflict():
    c = parse_quantities("Lagos state has 5,000 registered private schools")
    p = parse_quantities("there are 20,000 private schools in lagos state but less than 5000 registered private schools")
    assert claim_quantity_verdicts(c, p)[0][1] == UNKNOWN
    p2 = parse_quantities("there are 20,000 private schools in lagos state")
    assert claim_quantity_verdicts(c, p2, strict_period=False)[0][1] == CONFLICT


def test_identifier_numbers_are_labels():
    assert one("the reforms in state Issue 2").measure == "id:issue"
    assert pa("reforms in state issue 2 will save taxes", "walker says act 10 reforms will save taxes").label == UNKNOWN
    assert one("a category 6 hurricane").measure == "id:category"


def test_head_noun_mismatch_blocks_conflict():
    c, c39 = parse_quantities("about 25 Texas cities and 39 states have banned texting while driving")
    p = main_q("25 cities in texas already have banned texting while driving")
    assert align(c39, p, strict_period=False).label == UNKNOWN
    assert align(c, p).label == MATCH
    assert pa("200,000 new federal jobs were added", "500,000 federal government jobs were added").label == CONFLICT
