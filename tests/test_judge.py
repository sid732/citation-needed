from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from citation_needed.claims import extract_claims
from citation_needed.judge import ModelJudge, parse_reply


def test_parse_reply() -> None:
    assert parse_reply('{"passage": 2}', 3) == 1
    assert parse_reply('Sure. {"passage": 1} is it.', 3) == 0
    assert parse_reply('{"passage": null}', 3) is None
    assert parse_reply('{"passage": 4}', 3) is None
    assert parse_reply('{"passage": true}', 3) is None
    assert parse_reply("passage 2", 3) is None


def test_model_judge_sends_the_claim_and_numbered_passages() -> None:
    model = GenericFakeChatModel(messages=iter([AIMessage('{"passage": 2}')]))
    claim = extract_claims("In 2024, 50% of members renewed.")[1]
    judge = ModelJudge(model)
    assert judge(claim, ["Plans changed in 2024.", "Half of the members renewed."]) == 1
