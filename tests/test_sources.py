import pytest

from hotel_claim_verifier.hierarchy import SourceType
from hotel_claim_verifier.sources import HotelRecord, InMemoryProvider, Review

from conftest import make_hotel


def test_documents_are_addressed_by_stable_ids():
    docs = make_hotel().documents()
    assert set(docs) == {"facilities", "description", "room:std", "review:r1"}
    assert docs["room:std"].text == "Standard: Double bed, walk-in shower."


def test_verified_stays_rank_above_plain_reviews():
    hotel = make_hotel(reviews=[Review("a", "x", verified_stay=True), Review("b", "y")])
    docs = hotel.documents()
    assert docs["review:a"].source_type is SourceType.VERIFIED_REVIEW
    assert docs["review:b"].source_type is SourceType.GUEST_REVIEW


def test_empty_sections_produce_no_documents():
    hotel = HotelRecord(id="h", name="H")
    assert hotel.documents() == {}


def test_from_dict_rejects_bad_records():
    with pytest.raises(ValueError, match="invalid hotel record"):
        HotelRecord.from_dict({"id": "x"})
    with pytest.raises(ValueError):
        HotelRecord.from_dict({"id": "x", "name": "X", "rooms": [{"id": "r"}]})


def test_json_provider_loads_the_examples(provider):
    assert provider.ids() == ["serra-azul-lodge", "harbor-light-hotel"]
    assert provider.get("serra-azul-lodge").rooms[0].id == "master-suite"


def test_unknown_hotel_raises_key_error():
    with pytest.raises(KeyError, match="unknown hotel id"):
        InMemoryProvider([make_hotel()]).get("nope")
