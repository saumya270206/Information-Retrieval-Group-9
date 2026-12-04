"""Specification tests for src/numeric_reasoning.py, derived from general conventions, NOT from dataset examples.

Every sentence here was written from a published convention or from the definition of the rule, on made-up topics
(no claim or passage of train/dev/test was used).  They check that the rules generalise beyond the sentences
inspected during development; tests/test_numeric_reasoning.py holds the regression cases found on train.

Sources of the conventions:
  * number formats: CLDR locale data, en-US (1,234,567.8) and en-IN (12,34,567) grouping;
  * news style (AP / Chicago): numerals with separators for counts >= 1,000, years without; 'percent';
    '$3 million'; 'No. 1'; numeric labels after nouns (Flight 370, Section 230, Interstate 95);
  * ISO 4217 currency symbols / codes; SI and common imperial units;
  * rounding semantics: a stated value carries half a unit of its last stated digit;
  * quantity representation (value, unit, change, quantified noun, time), as in quantity-reasoning work
    (e.g. Roy, Vieira & Roth 2015, "Reasoning about Quantities in Natural Language").
Run:  python -m pytest tests -q
"""
from decimal import Decimal as D

import pytest

from src.numeric_reasoning import CONFLICT, MATCH, UNKNOWN, align, parse_quantities


def main_q(text, **kw):
    qs = [q for q in parse_quantities(text, **kw) if q.unit != "year"]
    assert len(qs) == 1, f"expected 1 non-year quantity in {text!r}, got {[(q.text, q.unit) for q in qs]}"
    return qs[0]


def pa(claim, passage, **kw):
    return align(main_q(claim), main_q(passage, is_snippet=True), **kw)


# ---------------------------------------------------------------- number formats (CLDR) ----------------
@pytest.mark.parametrize("text,value", [
    ("a fleet of 1,234,567 bicycles", D(1234567)),        # en-US grouping
    ("a fleet of 12,34,567 bicycles", D(1234567)),        # en-IN grouping
    ("a fleet of 1234567 bicycles", D(1234567)),          # no grouping
    ("a pond of 0.75 hectares", D("0.75")),
    ("a deficit of -3.2 points", D("-3.2")),
])
def test_cldr_number_formats(text, value):
    assert main_q(text).value == value


@pytest.mark.parametrize("text,value", [
    ("3.4 million bicycles", D(3_400_000)), ("3.4 mn bicycles", D(3_400_000)), ("12k bicycles", D(12_000)),
    ("two billion bicycles", D(2 * 10 ** 9)), ("4.5 crore bicycles", D(45_000_000)), ("7 lakh bicycles", D(700_000)),
    ("a dozen bicycles", D(12)), ("three hundred and twelve bicycles", D(312)),
])
def test_scale_words_and_word_numbers(text, value):
    assert main_q(text).value == value


# ---------------------------------------------------------------- currencies (ISO 4217) ----------------
@pytest.mark.parametrize("text,code", [
    ("a bridge costing €40 million", "EUR"), ("a bridge costing £40 million", "GBP"), ("a bridge costing ₹40 crore", "INR"),
    ("a bridge costing ¥40 million", "JPY"), ("a bridge costing 40 million euros", "EUR"),
    ("a bridge costing EUR 40 million", "EUR"), ("a bridge costing US$40 million", "USD"),
])
def test_iso_currencies(text, code):
    q = main_q(text)
    assert q.unit == "currency" and q.currency == code


def test_different_currencies_never_compared():
    assert pa("the bridge cost €40 million", "the bridge cost £90 million").label == UNKNOWN


# ---------------------------------------------------------------- percent family ----------------------
def test_percent_spellings_are_one_unit():
    assert {main_q(t).unit for t in ["turnout of 61 percent", "turnout of 61%", "turnout of 61 per cent"]} == {"percent"}


def test_percentage_points_and_basis_points_are_not_percent():
    assert main_q("turnout fell 3 percentage points").unit == "pp"
    assert main_q("rates rose 25 basis points").unit == "pp"
    assert main_q("rates rose 25 basis points").value == D("0.25")
    assert pa("turnout fell 3 percentage points", "turnout fell 3 percent").label == UNKNOWN


def test_fractions_ratios_and_percent_share_one_scale():
    assert pa("three quarters of farmers own land", "75% of farmers own land").label == MATCH
    assert pa("one in ten farmers own land", "10% of farmers own land").label == MATCH


# ---------------------------------------------------------------- hedges, bounds, ranges ---------------
@pytest.mark.parametrize("text,comp", [
    ("roughly 800 lighthouses", "approx"), ("approximately 800 lighthouses", "approx"),
    ("at least 800 lighthouses", "ge"), ("no more than 800 lighthouses", "le"), ("fewer than 800 lighthouses", "lt"),
    ("in excess of 800 lighthouses", "ge"), ("800 or more lighthouses", "ge"),
])
def test_comparators(text, comp):
    assert main_q(text).comparator == comp


def test_range_forms():
    for t in ["between 300 and 400 lighthouses", "300-400 lighthouses", "300 to 400 lighthouses"]:
        q = main_q(t)
        assert (q.low, q.high) == (D(300), D(400)), t


def test_bound_alignment_follows_interval_logic():
    assert pa("at least 800 lighthouses were built", "1,200 lighthouses were built").label == MATCH
    assert pa("fewer than 800 lighthouses were built", "2,000 lighthouses were built").label == CONFLICT
    assert pa("between 300 and 400 lighthouses were built", "350 lighthouses were built").label == MATCH


# ---------------------------------------------------------------- rounding semantics ------------------
def test_rounding_and_hedges():
    assert pa("the archive holds 4.2 million maps", "the archive holds 4.24 million maps").label == MATCH   # 4.2 = 4.15-4.25
    assert pa("the archive holds about 900 maps", "the archive holds 960 maps").label == MATCH          # hedge
    assert pa("the archive holds 900 maps", "the archive holds 9,000 maps").label == CONFLICT            # x10
    assert pa("the archive holds 900 maps", "the archive holds 930 maps").label == UNKNOWN               # gray zone


# ---------------------------------------------------------------- years vs counts (style guides) ---------
@pytest.mark.parametrize("text,unit", [
    ("the canal opened in 1914", "year"), ("by 2030 the canal will", "year"), ("the 1998 treaty", "year"),
    ("since 2001 the canal", "year"), ("more than 1914 sailors", "count"), ("1,914 sailors", "count"),
    ("2000 people attended", "count"), ("a 2000 km canal", "count"), ("Rs 1500 fine", "currency"),
])
def test_years_follow_style_conventions(text, unit):
    q = parse_quantities(text)
    assert len(q) == 1 and q[0].unit == unit, [(x.text, x.unit) for x in q]


def test_year_ranges():
    assert parse_quantities("in fiscal 2019-20 the canal")[0].period == (2019, 2020)
    assert parse_quantities("during the 1990s the canal")[0].period == (1990, 1999)


# ---------------------------------------------------------------- non-quantities -----------------------
@pytest.mark.parametrize("text", ["the meeting is at 10:30 am", "his 3rd attempt", "the 2nd floor",
                                  "covid-19 restrictions", "mig-29 jets", "the 24/7 helpline"])
def test_non_quantities(text):
    assert [q for q in parse_quantities(text) if q.unit != "year"] == []


@pytest.mark.parametrize("text,label", [
    ("Flight 370 disappeared", "id:flight"), ("under Section 230 of the law", "id:section"),
    ("traffic on Interstate 95", "id:interstate"), ("voters approved Proposition 22", "id:proposition"),
    ("ranked No. 1 in the league", "id:number"), ("chapter 11 bankruptcy", "id:chapter"),
])
def test_numeric_labels_are_identifiers(text, label):
    assert main_q(text).measure == label


def test_bare_no_is_negation_not_label():
    assert main_q("no, 300 lighthouses were not built").measure is None


def test_labels_never_conflict_with_amounts():
    # identifiers are nominal: different labels are not a numerical disagreement
    assert pa("Flight 370 crashed into the sea", "Flight 100 crashed into the sea").label == UNKNOWN
    assert pa("Flight 370 crashed into the sea", "Flight 370 crashed into the sea").label == MATCH


# ---------------------------------------------------------------- quantity identity (value, unit, change, noun, time)
def test_same_noun_entity_and_time_can_conflict():
    assert pa("Norway built 900 lighthouses in 1990", "in 1990 Norway built 9,000 lighthouses").label == CONFLICT


def test_different_noun_does_not_conflict():
    assert pa("Norway built 900 lighthouses in 1990", "in 1990 Norway built 9,000 harbours").label == UNKNOWN


def test_different_time_does_not_conflict():
    assert pa("Norway built 900 lighthouses in 1990", "in 1995 Norway built 9,000 lighthouses").label == UNKNOWN


def test_change_and_level_are_different_quantities():
    assert pa("lighthouse visits rose 12% in Norway", "lighthouse visits were 12% of tourism in Norway").label == UNKNOWN


def test_measure_units_are_not_converted():
    assert pa("the Norwegian canal is 40 km long", "the Norwegian canal is 40 miles long").label == UNKNOWN


def test_property_before_number_for_rates():
    assert pa("Norway's lighthouse occupancy rate was 40%", "Norway's lighthouse occupancy rate was 80%").label == CONFLICT
