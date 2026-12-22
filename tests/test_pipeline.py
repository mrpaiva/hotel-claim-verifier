import json

import pytest

from hotel_claim_verifier.cli import main
from hotel_claim_verifier.extraction import ScriptedExtractor
from hotel_claim_verifier.pipeline import verify_hotel


@pytest.fixture
def scripted(examples_dir):
    return ScriptedExtractor(examples_dir / "scripted_model_output.json")


def verdicts(report):
    return {v.claim.text: v.verdict.value for v in report.verdicts}


def test_serra_azul_end_to_end(provider, scripted):
    report = verify_hotel(provider.get("serra-azul-lodge"), scripted)
    assert verdicts(report) == {
        "The Master Suite has a jacuzzi tub.": "accepted",
        "Breakfast features local cheese.": "accepted",
        "The pool is heated.": "rejected",
        "Staff offer a free airport shuttle.": "rejected",
    }
    assert report.acceptance_rate == 0.5


def test_harbor_light_end_to_end(provider, scripted):
    report = verify_hotel(provider.get("harbor-light-hotel"), scripted)
    assert verdicts(report) == {
        "Deluxe Ocean rooms have an in-room jacuzzi.": "rejected",
        "The indoor pool is heated.": "needs_review",
        "Rooms have ocean views.": "accepted",
        "Breakfast is included in the rate.": "rejected",
        "The hotel has a fitness centre.": "rejected",
    }


def test_report_serializes_to_json(provider, scripted):
    data = verify_hotel(provider.get("harbor-light-hotel"), scripted).to_dict()
    json.dumps(data)
    jacuzzi = data["claims"][0]
    assert jacuzzi["amenity_check"]["decision"] == "rejected"
    assert jacuzzi["citations"][0]["status"] == "exact"


def test_cli_text_report(capsys):
    assert main(["--hotel", "serra-azul-lodge"]) == 0
    out = capsys.readouterr().out
    assert "[ACCEPT] The Master Suite has a jacuzzi tub." in out
    assert "not found in review:r4" in out


def test_cli_json_report(capsys):
    assert main(["--json"]) == 0
    reports = json.loads(capsys.readouterr().out)
    assert [r["hotel_id"] for r in reports] == ["serra-azul-lodge", "harbor-light-hotel"]


def test_cli_unknown_hotel_exits_2(caplog):
    assert main(["--hotel", "nope"]) == 2
    assert "unknown hotel id" in caplog.text
