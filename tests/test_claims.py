from decimal import Decimal

import pytest

from citation_needed.claims import Claim, DateValue, Kind, Vocabulary, extract_claims


def only(text: str) -> Claim:
    claims = extract_claims(text)
    assert len(claims) == 1, claims
    return claims[0]


def kinds(text: str) -> list[tuple[Kind, str]]:
    return [(c.kind, c.text) for c in extract_claims(text)]


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("$4.2 million", "4,200,000 dollars"),
        ("$4.2M", "USD 4,200,000"),
        ("$1.2B", "$1,200 million"),
        ("13 percent", "13%"),
        ("13.0%", "13 per cent"),
        ("6 weeks", "42 days"),
        ("2 years", "24 months"),
        ("twelve weeks", "12 weeks"),
        ("March 3, 2024", "2024-03-03"),
        ("3 March 2024", "3/3/2024"),
        ("Mar. 3rd, 2024", "2024-03-03T09:30:00Z"),
        ("E11.65", "E1165"),
    ],
)
def test_normalized_values_compare_equal(a: str, b: str) -> None:
    first, second = only(a), only(b)
    assert first.value == second.value
    assert first.unit == second.unit


@pytest.mark.parametrize(
    ("text", "kind", "value"),
    [
        ("revenue of $40k", Kind.MONEY, Decimal(40_000)),
        ("about 4.2 million patients", Kind.QUANTITY, Decimal(4_200_000)),
        ("HbA1c of 8.2 %", Kind.PERCENT, Decimal("8.2")),
        ("Humira 40mg", Kind.QUANTITY, Decimal(40)),
        ("a 12-week program", Kind.QUANTITY, Decimal(84)),
        ("12 consecutive weeks", Kind.QUANTITY, Decimal(84)),
        ("in 2024 the plan", Kind.DATE, DateValue(2024)),
        ("since March 2024", Kind.DATE, DateValue(2024, 3)),
        ("on May 5", Kind.DATE, DateValue(None, 5, 5)),
        ("claim CLM-2024-00187", Kind.CODE, "CLM-2024-00187"),
        ("member W123456789", Kind.CODE, "W123456789"),
        ("HCPCS J1745", Kind.CODE, "J1745"),
        ("billed as CPT 99213", Kind.CODE, "99213"),
        ("LOINC 4548-4", Kind.CODE, "4548-4"),
        ("call 617-555-0100", Kind.CODE, "617-555-0100"),
    ],
)
def test_values(text: str, kind: Kind, value: object) -> None:
    claim = next(c for c in extract_claims(text) if c.kind is kind)
    assert claim.value == value


def test_written_unit_is_kept_next_to_the_converted_value() -> None:
    claim = only("6 weeks")
    assert (claim.value, claim.unit) == (Decimal(42), "day")
    assert (claim.number, claim.written_unit) == (Decimal(6), "week")


def test_codes_without_a_cue_word_stay_numbers() -> None:
    assert kinds("99213 people") == [(Kind.QUANTITY, "99213 people")]
    assert Kind.CODE not in [kind for kind, _ in kinds("vitamin B12 levels")]


def test_known_terms_are_not_codes_or_numbers() -> None:
    assert kinds("COVID-19 and ICD-10 guidance") == []


def test_list_markers_are_not_claims() -> None:
    assert kinds("1. Review the chart\n2) Draft") == []


@pytest.mark.parametrize(
    "text",
    [
        "Criterion 5 is met.",
        "See criteria (1)-(4) above.",
        "Criteria (1), (2) and (3) apply.",
        "Section 2.1 and pages 4-6 cover it.",
        "Item No. 7 and #12 shipped.",
    ],
)
def test_document_labels_are_not_claims(text: str) -> None:
    assert extract_claims(text) == []


def test_numbers_after_a_label_still_count() -> None:
    claims = extract_claims("Section 3 and 40% of plans, step 2 and 45 patients.")
    assert [c.text for c in claims] == ["40%", "45 patients"]


def test_word_numbers_need_a_unit() -> None:
    assert kinds("two of them") == []
    assert kinds("one patient") == []
    assert kinds("twenty-five percent")[0][0] is Kind.PERCENT


def test_quote_covers_the_values_inside_it() -> None:
    claims = extract_claims('The policy says "at least six weeks of conservative care" first.')
    assert [(c.kind, c.value) for c in claims] == [
        (Kind.QUOTE, "at least six weeks of conservative care")
    ]


def test_short_quotes_are_ignored() -> None:
    assert kinds('the "approved" status') == []


def test_names() -> None:
    claims = extract_claims("Dr. Priya Raman at Mass General prescribed Humira.")
    assert [c.value for c in claims if c.kind is Kind.NAME] == [
        "priya raman",
        "mass general",
        "humira",
    ]


def test_capitalized_words_at_sentence_start_are_not_names() -> None:
    assert kinds("Please review. The appeal follows.") == []


def test_words_seen_in_lowercase_are_not_names() -> None:
    vocab = Vocabulary.build(["the appeal committee met", "Appeal Committee"])
    assert extract_claims("Send it to the Appeal Committee today.", vocab) == []


def test_acronyms_and_mixed_case_are_names() -> None:
    claims = extract_claims("Per CMS rules, HbA1c is tracked.")
    assert [c.value for c in claims] == ["cms", "hba1c"]


def test_context_stays_inside_the_sentence() -> None:
    first, second = extract_claims("Revenue was $4.2 million. Growth was 13%.")
    assert "revenue" in first.context
    assert "revenue" not in second.context
    assert "growth" in second.context


def test_snippet_is_trimmed_at_word_boundaries() -> None:
    text = "word " * 40 + "grew 13% last year " + "word " * 40
    snippet = only(text).snippet
    assert snippet.startswith("...") and snippet.endswith("...")
    assert "13%" in snippet
    assert len(snippet) <= 126


@pytest.mark.parametrize(
    "text",
    [
        "Criteria 2 and 5 may need records.",
        "Criterion 4 requires either 4.A (insulin-treated) or 4.B (hypoglycemia).",
        "This meets criterion 4, 4.A and 4.B.",
        "See sections 3, 4 and 7.",
        "It does not question criteria 1, 2, 3, or 5.",
        "Criterion 4 is met under 4A or 4B.",
        "the phase 3 trial of type 2 diabetes in wave 1",
        "see entry 4 in the record",
    ],
)
def test_more_document_labels(text: str) -> None:
    assert extract_claims(text) == []


def test_contractions_are_not_names() -> None:
    claims = extract_claims("It isn't a claim, and I've dropped it, Dr. Roberts said.")
    assert [c.text for c in claims] == ["Roberts"]


def test_short_quotes_do_not_shift_quote_pairs() -> None:
    text = '"2" and "5" are labels, not the "6" in "within six months of ordering".'
    claims = extract_claims(text)
    quotes = [c.text for c in claims if c.kind is Kind.QUOTE]
    assert quotes == ['"within six months of ordering"']


def test_common_abbreviations_are_not_names() -> None:
    assert [c.text for c in extract_claims("Member DOB May 18, 1959, seen by an RN.")] == [
        "May 18, 1959"
    ]


def test_a_year_before_a_word_is_a_year() -> None:
    (claim,) = extract_claims("The law of 1938 followed.")
    assert claim.kind is Kind.DATE and claim.text == "1938"


def test_numbers_inside_dates_and_ratios_are_not_amounts() -> None:
    claims = extract_claims("the orders (07-13, 09-07) were for Humulin 70/30")
    assert [c.text for c in claims] == ["Humulin"]


def test_spelled_out_units_match_abbreviations() -> None:
    (pounds,) = extract_claims("infants over 9 pounds")
    (lb,) = extract_claims("infants over 9 lb")
    assert pounds.unit == lb.unit == "lb"
    assert pounds.value == lb.value


def test_unit_does_not_take_the_final_period() -> None:
    (claim,) = extract_claims("No value is below 54 mg/dL.")
    assert claim.text == "54 mg/dL"


def test_a_hedge_qualifies_only_the_value_right_after_it() -> None:
    (two_thirds, percent) = extract_claims("Fentanyl caused nearly two-thirds (64%) of deaths.")
    assert two_thirds.hedge == "nearly"
    assert percent.hedge is None
    (claim,) = extract_claims("Thalidomide may total as high as 100 cases.")
    assert claim.hedge == "as high as"


def test_attribution_is_not_a_hedge() -> None:
    (claim,) = extract_claims("Another entry gives the figure as 107 people.")
    assert claim.hedge is None
    assert claim.attributed
