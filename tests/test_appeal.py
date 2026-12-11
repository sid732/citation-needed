import json

from examples.appeal.search import BM25, search_chart, search_policy


def test_bm25_ranks_matching_documents_first() -> None:
    index = BM25(["red apples", "green pears and green apples", "blue sky"])
    assert index.search("green apples", 5) == [1, 0]
    assert index.search("violet", 5) == []


def test_search_tools() -> None:
    chart = json.loads(search_chart.invoke({"query": "insulin Humulin"}))
    humulin = [r for r in chart if r["resourceType"] == "MedicationRequest"]
    assert [r["authoredOn"] for r in humulin][:1] == ["2016-08-15"]
    policy = search_policy.invoke({"query": "CGM initial coverage insulin-treated"})
    assert "LCD L33822: Glucose Monitors, Continuous glucose monitors (CGMs)" in policy
    assert "The beneficiary is insulin-treated" in policy
