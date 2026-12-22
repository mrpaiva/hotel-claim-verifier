from pathlib import Path

import pytest

from hotel_claim_verifier.sources import HotelRecord, JsonFileProvider, Review, Room

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def examples_dir() -> Path:
    return EXAMPLES


@pytest.fixture
def provider() -> JsonFileProvider:
    return JsonFileProvider(EXAMPLES / "hotels.json")


def make_hotel(**overrides) -> HotelRecord:
    base = dict(
        id="test-hotel",
        name="Test Hotel",
        description="A small hotel by the lake.",
        facilities=["Free WiFi"],
        rooms=[Room("std", "Standard", "Double bed, walk-in shower.")],
        reviews=[Review("r1", "Lovely stay, friendly staff.", reviewer="A.", date="2025-01-01")],
    )
    base.update(overrides)
    return HotelRecord(**base)
