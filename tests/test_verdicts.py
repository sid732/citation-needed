from collections.abc import Sequence

import pytest

from citation_needed.claims import Claim
from citation_needed.trace import Event, EventKind, Trace
from citation_needed.verdicts import ClaimCheck, Verdict, check_trace


def run(*steps: tuple[str, str]) -> list[ClaimCheck]:
    """Build a trace from (kind, text) pairs: 'tool', 'input' or an agent's node name."""
    events = []
    for seq, (who, text) in enumerate(steps):
        if who in ("tool", "input"):
            events.append(
                Event(seq, EventKind(who), text, name="search" if who == "tool" else None)
            )
        else:
            events.append(Event(seq, EventKind.MESSAGE, text, node=who))
    return check_trace(Trace.of(events))


def verdict(checks: list[ClaimCheck], text: str, seq: int | None = None) -> ClaimCheck:
    found = [c for c in checks if c.claim.text == text and (seq is None or c.event.seq == seq)]
    assert len(found) == 1, [(c.event.seq, c.claim.text, c.verdict) for c in checks]
    return found[0]


SOURCE = "Acme reported revenue of $4.2 million in 2024, and revenue grew 13% year over year."


def test_grounded() -> None:
    checks = run(("tool", SOURCE), ("analyst", "Revenue grew 13% to 4.2 million dollars."))
    assert {c.verdict for c in checks} == {Verdict.GROUNDED}
    check = verdict(checks, "13%")
    assert check.source is not None and check.source.event.seq == 0


def test_tool_result_after_the_message_does_not_count() -> None:
    checks = run(("analyst", "Revenue grew 13% this year."), ("tool", SOURCE))
    assert verdict(checks, "13%").verdict is Verdict.FABRICATED


def test_input_counts_as_a_source() -> None:
    checks = run(
        ("input", "Budget: $250,000 for the pilot."), ("planner", "The pilot costs $250,000.")
    )
    assert verdict(checks, "$250,000").verdict is Verdict.GROUNDED


def test_copied_value_still_in_the_tool_result_is_grounded() -> None:
    checks = run(
        ("tool", SOURCE),
        ("analyst", "Revenue grew 13% year over year."),
        ("writer", "Acme's revenue grew 13% last year."),
    )
    assert verdict(checks, "13%", seq=2).verdict is Verdict.GROUNDED


def test_relayed() -> None:
    checks = run(
        ("tool", "Acme revenue grew 13% in 2024."),
        ("analyst", "Acme sales growth was 13%, per the filing."),
        ("writer", "Sales growth was 13%."),
    )
    assert verdict(checks, "13%", seq=1).verdict is Verdict.GROUNDED
    check = verdict(checks, "13%", seq=2)
    assert check.verdict is Verdict.RELAYED
    assert check.via is not None and check.via.event.seq == 1
    assert check.source is not None and check.source.event.seq == 0


def test_copied_fabrication_keeps_its_origin() -> None:
    checks = run(
        ("input", "Draft a note for the team."),
        ("supervisor", "Tell the writer the launch moved to June 9."),
        ("writer", "The launch is now on June 9."),
    )
    assert verdict(checks, "June 9", seq=1).verdict is Verdict.FABRICATED
    check = verdict(checks, "June 9", seq=2)
    assert check.verdict is Verdict.FABRICATED
    assert check.origin is not None and check.origin.event.seq == 1


def test_fabricated() -> None:
    checks = run(("tool", SOURCE), ("analyst", "Acme holds 40% of the market."))
    check = verdict(checks, "40%")
    assert check.verdict is Verdict.FABRICATED
    assert check.source is None


def test_common_value_needs_a_shared_anchor_word() -> None:
    checks = run(
        ("tool", "The clinic has 2 locations in Boston."),
        ("chart_agent", "The patient had 2 falls in March."),
    )
    assert verdict(checks, "2 falls").verdict is Verdict.FABRICATED


def test_distinctive_value_needs_no_anchor() -> None:
    checks = run(
        ("tool", "Ref no. CLM-2024-00187, received 2024-02-11."),
        ("writer", "Claim CLM-2024-00187 was filed on February 11, 2024."),
    )
    assert {c.verdict for c in checks} == {Verdict.GROUNDED}


@pytest.mark.parametrize(
    ("source", "message", "claim", "note"),
    [
        (SOURCE, "Revenue grew 31% year over year.", "31%", "digits swapped"),
        (SOURCE, "Revenue was $4.2 billion in 2024.", "$4.2 billion", "1,000 times larger"),
        (
            "The patient completed 6 weeks of physical therapy.",
            "The patient completed 6 months of physical therapy.",
            "6 months",
            "unit changed from week to month",
        ),
        (
            "Denied on March 3, 2024 after review.",
            "The claim was denied on March 13, 2024.",
            "March 13, 2024",
            "10 days later",
        ),
        (
            "Denied on 2024-03-04 after review.",
            "It was denied on April 3, 2024.",
            "April 3, 2024",
            "day and month swapped",
        ),
        (
            "Therapy began in March 2024.",
            "Therapy began on March 3, 2024.",
            "March 3, 2024",
            "more precise than the source",
        ),
        (
            "Diagnosis code E11.65 is on file.",
            "The record lists E11.56.",
            "E11.56",
            "characters swapped",
        ),
        (
            "Treating physician: Dr. Priya Raman.",
            "Signed by Dr. Priya Ramen.",
            "Priya Ramen",
            "spelled differently",
        ),
    ],
)
def test_mutated(source: str, message: str, claim: str, note: str) -> None:
    check = verdict(run(("tool", source), ("writer", message)), claim)
    assert check.verdict is Verdict.MUTATED
    assert check.note == note
    assert check.source is not None and check.source.event.seq == 0


def test_misquote() -> None:
    checks = run(
        ("tool", "Coverage requires at least six weeks of conservative therapy before imaging."),
        ("writer", 'The policy says imaging needs "at least four weeks of conservative therapy".'),
    )
    check = verdict(checks, '"at least four weeks of conservative therapy"')
    assert check.verdict is Verdict.MUTATED
    assert check.source is not None
    assert check.source.excerpt == "at least six weeks of conservative therapy"


def test_exact_quote_is_grounded() -> None:
    checks = run(
        ("tool", "Coverage requires at least six weeks of conservative therapy."),
        ("writer", 'The policy requires "at least six weeks of conservative therapy."'),
    )
    assert [c.verdict for c in checks] == [Verdict.GROUNDED]


def test_unrelated_different_value_is_fabricated_not_mutated() -> None:
    checks = run(("tool", SOURCE), ("analyst", "Acme has 57 employees."))
    assert verdict(checks, "57 employees").verdict is Verdict.FABRICATED


def test_mutation_is_traced_to_the_agent_that_made_it() -> None:
    checks = run(
        ("tool", SOURCE),
        ("analyst", "Revenue grew 31% year over year."),
        ("writer", "Growth hit 31% last year."),
    )
    check = verdict(checks, "31%", seq=2)
    assert check.verdict is Verdict.MUTATED
    assert check.note == "digits swapped"
    assert check.via is not None and check.via.event.seq == 1
    assert check.origin is not None and check.origin.event.node == "analyst"


def test_json_tool_result_keys_act_as_anchors() -> None:
    checks = run(
        ("tool", '{"therapy": {"type": "physical therapy", "weeks": 6}}'),
        ("chart_agent", "The patient did 6 weeks of physical therapy."),
    )
    assert verdict(checks, "6 weeks").verdict is Verdict.GROUNDED


def test_fhir_quantity() -> None:
    checks = run(
        (
            "tool",
            '{"code": {"text": "Hemoglobin A1c"}, "valueQuantity": {"value": 8.2, "unit": "%"}}',
        ),
        ("chart_agent", "Her most recent hemoglobin A1c was 8.2%."),
    )
    assert verdict(checks, "8.2%").verdict is Verdict.GROUNDED


def test_names_are_matched_as_whole_words() -> None:
    checks = run(
        ("tool", "Seen at Mass General by Dr. Raman."),
        ("writer", "Dr. Raman at Mass General Brigham signed the order."),
    )
    assert verdict(checks, "Raman").verdict is Verdict.GROUNDED
    assert verdict(checks, "Mass General Brigham").verdict is Verdict.FABRICATED


def test_laundered_from_a_hedged_source() -> None:
    checks = run(
        ("tool", "Analysts say Acme likely holds 40% of the warehouse market."),
        ("writer", "Acme holds 40% of the warehouse market."),
    )
    check = verdict(checks, "40%")
    assert check.verdict is Verdict.LAUNDERED
    assert check.note == "likely"
    assert check.source is not None and check.source.event.seq == 0


def test_hedge_kept_is_grounded() -> None:
    checks = run(
        ("tool", "Acme likely holds 40% of the warehouse market."),
        ("writer", "Acme probably holds 40% of the warehouse market."),
    )
    assert verdict(checks, "40%").verdict is Verdict.GROUNDED


def test_unhedged_source_wins_over_a_hedged_one() -> None:
    checks = run(
        ("tool", "Acme may hold 40% of the warehouse market."),
        ("tool", "Acme holds 40% of the warehouse market, per its filing."),
        ("writer", "Acme holds 40% of the warehouse market."),
    )
    assert verdict(checks, "40%").verdict is Verdict.GROUNDED


def test_laundered_by_a_later_agent() -> None:
    checks = run(
        ("tool", "Acme serves about 1,200 hospital accounts."),
        ("analyst", "Acme serves about 1,200 hospital accounts."),
        ("writer", "Acme hospital accounts: 1,200 accounts in total."),
    )
    assert verdict(checks, "1,200 hospital", seq=1).verdict is Verdict.GROUNDED
    check = verdict(checks, "1,200 accounts", seq=2)
    assert check.verdict is Verdict.LAUNDERED
    assert check.note == "about"


def test_laundering_carries_to_later_copies() -> None:
    checks = run(
        ("tool", "Revenue was an estimated $4.2 million in 2024."),
        ("analyst", "Revenue was $4.2 million in 2024."),
        ("writer", "Revenue was $4.2 million last year."),
    )
    assert verdict(checks, "$4.2 million", seq=1).verdict is Verdict.LAUNDERED
    later = verdict(checks, "$4.2 million", seq=2)
    assert later.verdict is Verdict.LAUNDERED


@pytest.mark.parametrize(
    ("message", "claim", "formula"),
    [
        (
            "Revenue grew 13% year over year.",
            "13%",
            "($4.52 million - $4 million) / $4 million",
        ),
        (
            "Revenue across both years was $8.52 million.",
            "$8.52 million",
            "$4.52 million + $4 million",
        ),
        ("Revenue rose by $520,000.", "$520,000", "$4.52 million - $4 million"),
    ],
)
def test_computed(message: str, claim: str, formula: str) -> None:
    source = "Revenue was $4.52 million in 2024 and $4 million in 2023."
    check = verdict(run(("tool", source), ("analyst", message)), claim)
    assert check.verdict is Verdict.COMPUTED
    assert check.note == formula
    assert [ref.event.seq for ref in check.inputs] == [0, 0]


def test_computed_needs_anchor_words() -> None:
    checks = run(
        ("tool", "The clinic saw 2 walk-ins and 5 referrals."),
        ("writer", "Acme holds 40% of the warehouse market."),
    )
    assert verdict(checks, "40%").verdict is Verdict.FABRICATED


def test_computed_respects_the_written_precision() -> None:
    source = "Revenue was $4.52 million in 2024 and $4 million in 2023."
    checks = run(("tool", source), ("analyst", "Revenue grew 13.5% last year."))
    assert verdict(checks, "13.5%").verdict is not Verdict.COMPUTED


def test_copy_of_a_computed_value_is_relayed() -> None:
    source = "Revenue was $4.52 million in 2024 and $4 million in 2023."
    checks = run(
        ("tool", source),
        ("analyst", "Revenue grew 13% year over year."),
        ("writer", "Revenue grew 13% last year."),
    )
    assert verdict(checks, "13%", seq=2).verdict is Verdict.RELAYED


def test_model_check_finds_a_reworded_source() -> None:
    asked: list[tuple[str, list[str]]] = []

    def judge(claim: Claim, passages: Sequence[str]) -> int | None:
        asked.append((claim.text, list(passages)))
        return 0

    trace = Trace.of(
        [
            Event(
                0, EventKind.TOOL, "Half of the members renewed their plans in 2024.", name="search"
            ),
            Event(1, EventKind.MESSAGE, "In 2024, 50% of members renewed.", node="writer"),
        ]
    )
    checks = check_trace(trace, judge=judge)
    check = verdict(checks, "50%")
    assert check.verdict is Verdict.GROUNDED and check.by_model
    assert check.source is not None and "Half of the members" in check.source.excerpt
    assert asked == [("50%", ["Half of the members renewed their plans in 2024."])]


def test_model_check_is_capped_and_skips_claims_with_no_candidates() -> None:
    calls = 0

    def judge(claim: Claim, passages: Sequence[str]) -> int | None:
        nonlocal calls
        calls += 1
        return None

    trace = Trace.of(
        [
            Event(0, EventKind.TOOL, "Members renewed their plans.", name="search"),
            Event(
                1, EventKind.MESSAGE, "Members: 50%, 60%, 70% renewed. Zebras: 9 stripes.", node="w"
            ),
        ]
    )
    checks = check_trace(trace, judge=judge, max_model_calls=2)
    assert calls == 2
    assert all(c.verdict is Verdict.FABRICATED for c in checks)


def test_days_between_two_sourced_dates_are_computed() -> None:
    source = "The check-up visit was on September 7, 2026. Date of service: September 21, 2026."
    message = "The check-up visit was 14 days before the date of service."
    check = verdict(run(("tool", source), ("writer", message)), "14 days")
    assert check.verdict is Verdict.COMPUTED
    assert check.note == "September 7, 2026 to September 21, 2026"


def test_same_count_of_different_things_is_not_a_changed_copy() -> None:
    checks = run(
        ("tool", "Criterion 4 lists 2 hypoglycemic events per year."),
        ("writer", "Criterion 4 offers two paths."),
    )
    assert verdict(checks, "two paths").verdict is Verdict.FABRICATED


def test_a_different_month_and_year_is_not_called_a_year_change() -> None:
    checks = run(
        ("tool", "Collip joined the insulin team in January 1922."),
        ("writer", "Collip joined the insulin team in December 1921."),
    )
    check = verdict(checks, "December 1921")
    assert check.verdict is Verdict.MUTATED
    assert check.note == "different date"


@pytest.mark.parametrize(
    ("source", "message", "name"),
    [
        ("Screening is advised for Hispanics.", "Screen Hispanic adults early.", "Hispanic"),
        (
            "The Department of Health and Human Services may negotiate prices.",
            "The law lets HHS negotiate prices.",
            "HHS",
        ),
        (
            "President Ronald Reagan signed it.",
            "It was signed by President Reagan.",
            "President Reagan",
        ),
    ],
)
def test_names_in_other_forms_are_grounded(source: str, message: str, name: str) -> None:
    checks = run(("tool", source), ("writer", message))
    assert verdict(checks, name).verdict is Verdict.GROUNDED


def test_quote_with_an_ellipsis_and_a_bracketed_edit_is_grounded() -> None:
    checks = run(
        ("tool", "Development starts with testing in a few subjects, then expand to many people."),
        ("writer", 'It starts "with testing in a few subjects ... then expand[s] to many people."'),
    )
    assert checks[0].verdict is Verdict.GROUNDED


def test_spelled_out_unit_is_grounded() -> None:
    checks = run(
        ("tool", "High birth weight means infants over 9 pounds or 4.1 kg."),
        ("writer", "Mothers of infants over 9 lb at birth face a higher risk."),
    )
    assert verdict(checks, "9 lb").verdict is Verdict.GROUNDED


def test_a_different_number_of_a_different_thing_is_not_mutated() -> None:
    checks = run(
        ("tool", "Medicare Advantage plans numbered 1000 in 2022."),
        ("writer", "Medicare Advantage plans enrolled 33 million people in 2024."),
    )
    assert verdict(checks, "33 million people").verdict is Verdict.FABRICATED


def test_a_year_the_sources_give_is_grounded_without_shared_words() -> None:
    checks = run(
        ("tool", "Cocaine deaths reached 13,942 in 2017."),
        ("writer", "Nothing newer than 2017 appears."),
    )
    assert verdict(checks, "2017").verdict is Verdict.GROUNDED


def test_one_shared_word_does_not_make_another_year_a_changed_copy() -> None:
    checks = run(
        ("tool", "The agency was renamed in 1930."),
        ("writer", "The agency was reorganized in 1927."),
    )
    assert verdict(checks, "1927").verdict is Verdict.FABRICATED


def test_attributed_value_keeps_the_source_hedge() -> None:
    checks = run(
        ("tool", "It is believed to have killed 107 people."),
        ("writer", "One article gives the toll as 107 people."),
    )
    assert verdict(checks, "107 people").verdict is Verdict.GROUNDED


def test_hedge_on_a_neighboring_value_does_not_launder() -> None:
    checks = run(
        ("tool", "Synthetic opioids caused nearly two-thirds (64%) of overdose deaths."),
        ("writer", "Synthetic opioids caused 64% of overdose deaths."),
    )
    assert verdict(checks, "64%").verdict is Verdict.GROUNDED
