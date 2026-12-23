import json
from types import SimpleNamespace

import pytest

from hotel_claim_verifier.extraction import (
    CLAIMS_SCHEMA,
    DEFAULT_MODEL,
    AnthropicJSONModel,
    ExtractionError,
    LLMClaimExtractor,
    ScriptedExtractor,
    build_prompt,
    parse_claims,
)

from conftest import make_hotel


def test_prompt_lists_every_citable_source():
    prompt = build_prompt(make_hotel())
    for source_id in ("[facilities]", "[description]", "[room:std]", "[review:r1]"):
        assert source_id in prompt


def test_parse_claims_maps_other_to_none():
    claims = parse_claims(
        {"claims": [{"claim": "c", "amenity": "other", "citations": [{"source_id": "s", "quote": "q"}]}]}
    )
    assert claims[0].amenity is None
    assert claims[0].citations[0].quote == "q"


def test_parse_claims_skips_malformed_items(caplog):
    payload = {
        "claims": [{"claim": "no citations key"}, {"claim": "ok", "amenity": "hot_tub", "citations": []}]
    }
    claims = parse_claims(payload)
    assert [c.text for c in claims] == ["ok"]
    assert "skipping malformed claim #0" in caplog.text


@pytest.mark.parametrize("payload", [None, [], {"claims": "nope"}, {}])
def test_parse_claims_requires_a_claims_list(payload):
    with pytest.raises(ExtractionError):
        parse_claims(payload)


class FakeModel:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def complete_json(self, *, system, prompt, schema):
        self.calls.append((system, prompt, schema))
        return self.payload


def test_llm_extractor_sends_prompt_and_schema():
    model = FakeModel({"claims": []})
    assert LLMClaimExtractor(model).extract(make_hotel()) == []
    system, prompt, schema = model.calls[0]
    assert "VERBATIM" in system
    assert "Test Hotel" in prompt
    assert schema is CLAIMS_SCHEMA


def test_scripted_extractor_replays_by_hotel_id(examples_dir, provider):
    extractor = ScriptedExtractor(examples_dir / "scripted_model_output.json")
    assert len(extractor.extract(provider.get("serra-azul-lodge"))) == 4
    with pytest.raises(ExtractionError, match="no scripted output"):
        extractor.extract(make_hotel())


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def fake_client(stop_reason="end_turn", text='{"claims": []}'):
    content = [SimpleNamespace(type="text", text=text)] if text is not None else []
    messages = FakeMessages(SimpleNamespace(stop_reason=stop_reason, content=content, stop_details=None))
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


def test_anthropic_model_requests_structured_json():
    client, messages = fake_client(text=json.dumps({"claims": [1]}))
    model = AnthropicJSONModel(client=client)
    assert model.complete_json(system="s", prompt="p", schema=CLAIMS_SCHEMA) == {"claims": [1]}
    sent = messages.kwargs
    assert sent["model"] == DEFAULT_MODEL
    assert sent["output_config"]["format"] == {"type": "json_schema", "schema": CLAIMS_SCHEMA}
    assert sent["messages"] == [{"role": "user", "content": "p"}]
    assert sent["fallbacks"] == "default"


@pytest.mark.parametrize(
    ("stop_reason", "text", "message"),
    [
        ("refusal", None, "declined"),
        ("max_tokens", "{", "truncated"),
        # Valid JSON on purpose: the stop reason alone must be enough to reject it.
        ("schema_enforcement_failed", '{"claims": [{"claim": "Has a pool"}]}', "does not match the schema"),
        ("end_turn", None, "no text block"),
        ("end_turn", "not json", "invalid JSON"),
    ],
)
def test_anthropic_model_surfaces_failures(stop_reason, text, message):
    client, _ = fake_client(stop_reason, text)
    with pytest.raises(ExtractionError, match=message):
        AnthropicJSONModel(client=client).complete_json(system="s", prompt="p", schema={})
