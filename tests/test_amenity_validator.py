import pytest

from hotel_claim_verifier.amenity_validator import AmenityDecision, StrictAmenityValidator, is_critical
from hotel_claim_verifier.sources import Review, Room

from conftest import make_hotel

validator = StrictAmenityValidator()


def test_listing_mention_verifies_a_hot_tub():
    hotel = make_hotel(
        rooms=[Room("pres", "Presidential Suite", "Luxurious jacuzzi bathtub with hydromassage jets.")]
    )
    check = validator.validate(hotel, "hot_tub")
    assert check.decision is AmenityDecision.VERIFIED
    assert check.assessment.primary.source_id == "room:pres"


def test_explicit_negative_rejects():
    hotel = make_hotel(
        rooms=[Room("std", "Standard", "Walk-in shower only, no bathtub available.")],
        reviews=[Review("r1", "We loved the jacuzzi!")],
    )
    check = validator.validate(hotel, "hot_tub")
    assert check.decision is AmenityDecision.REJECTED
    assert "contradicted" in check.reason


def test_paid_spa_hot_tub_is_not_an_in_room_hot_tub():
    hotel = make_hotel(
        description="Spa facilities including jacuzzi available for additional charge at our spa center."
    )
    check = validator.validate(hotel, "hot_tub")
    assert check.decision is AmenityDecision.REJECTED
    assert check.exclusion


def test_exclusion_words_alone_do_not_count():
    # "extra fee" without any mention of a hot tub is about something else.
    hotel = make_hotel(
        description="Parking for an extra fee.",
        rooms=[Room("suite", "Suite", "Bathroom with jacuzzi tub.")],
    )
    assert validator.validate(hotel, "hot_tub").decision is AmenityDecision.VERIFIED


def test_words_starting_with_no_are_not_negations():
    # The original pattern r"\bno.*jacuzzi\b" read "noisy ... jacuzzi" as "no jacuzzi".
    hotel = make_hotel(
        rooms=[Room("suite", "Suite", "Bathroom with jacuzzi tub.")],
        reviews=[Review("r1", "A bit noisy at night but the jacuzzi was great.")],
    )
    check = validator.validate(hotel, "hot_tub")
    assert check.negative == []
    assert check.decision is AmenityDecision.VERIFIED


def test_reviews_alone_send_a_critical_amenity_to_review():
    hotel = make_hotel(
        reviews=[
            Review("r1", "The pool is heated, lovely.", verified_stay=True),
            Review("r2", "Heated pool was perfect for the kids."),
        ]
    )
    check = validator.validate(hotel, "heated_pool")
    assert check.decision is AmenityDecision.NEEDS_REVIEW


def test_single_guest_review_is_not_enough():
    hotel = make_hotel(reviews=[Review("r1", "The pool is heated.")])
    assert validator.validate(hotel, "heated_pool").decision is AmenityDecision.REJECTED


@pytest.mark.parametrize(
    "text",
    ["A piscina é linda, mas a água estava gelada em julho.", "The pool was freezing.", "Unheated pool."],
)
def test_cold_pool_contradicts_heated_pool(text):
    hotel = make_hotel(facilities=["Heated pool"], reviews=[Review("r1", text)])
    assert validator.validate(hotel, "heated_pool").decision is AmenityDecision.REJECTED


def test_seasonal_heating_is_an_exclusion():
    hotel = make_hotel(facilities=["Outdoor pool, heated only in summer"])
    check = validator.validate(hotel, "heated_pool")
    assert check.decision is AmenityDecision.REJECTED
    assert check.exclusion


def test_no_mention_at_all_is_rejected():
    check = validator.validate(make_hotel(), "private_pool")
    assert check.decision is AmenityDecision.REJECTED
    assert check.pattern_score == 0


def test_is_critical():
    assert is_critical("hot_tub")
    assert not is_critical("breakfast")
    assert not is_critical(None)
