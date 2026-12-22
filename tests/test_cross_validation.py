from hotel_claim_verifier.cross_validation import (
    Citation,
    CitationStatus,
    CrossValidator,
    ExtractedClaim,
    Verdict,
)
from hotel_claim_verifier.evidence import Confidence
from hotel_claim_verifier.sources import Review, Room

from conftest import make_hotel

validator = CrossValidator()

HOTEL = make_hotel(
    description="Lakeside hotel with a restaurant serving local fish.",
    facilities=["Free WiFi", "Restaurant", "Kayak rental"],
    rooms=[Room("suite", "Lake Suite", "King bed, lake view, bathroom with jacuzzi tub.")],
    reviews=[
        Review("r1", "The restaurant's grilled fish was excellent.", reviewer="Bea", date="2025-02-01"),
        Review("r2", "Rented a kayak at the front desk, super easy."),
    ],
)


def claim(text, *citations, amenity=None):
    return ExtractedClaim(text, [Citation(s, q) for s, q in citations], amenity)


def test_grounded_claim_is_accepted_and_hedged():
    v = validator.validate_claim(
        HOTEL, claim("Guests praise the fish", ("review:r1", "grilled fish was excellent"))
    )
    assert v.verdict is Verdict.ACCEPTED
    assert v.graded.confidence is Confidence.LIKELY
    assert v.published_text == "Some guests report: Guests praise the fish"
    assert v.graded.evidence[0].reviewer == "Bea"


def test_invented_quote_is_rejected():
    v = validator.validate_claim(
        HOTEL, claim("There is a rooftop bar", ("review:r1", "the rooftop bar was amazing"))
    )
    assert v.verdict is Verdict.REJECTED
    assert v.citations[0].status is CitationStatus.NOT_FOUND
    assert v.published_text is None


def test_quote_from_another_source_is_misattributed():
    v = validator.validate_claim(HOTEL, claim("Kayaks for rent", ("review:r1", "Kayak rental")))
    assert v.verdict is Verdict.REJECTED
    assert v.citations[0].status is CitationStatus.MISATTRIBUTED
    assert v.citations[0].found_in == "facilities"


def test_unknown_source_is_rejected():
    v = validator.validate_claim(HOTEL, claim("Has a gym", ("review:r99", "great gym")))
    assert v.citations[0].status is CitationStatus.UNKNOWN_SOURCE
    assert v.verdict is Verdict.REJECTED


def test_claim_without_citations_is_rejected():
    v = validator.validate_claim(HOTEL, claim("Has a gym"))
    assert v.verdict is Verdict.REJECTED
    assert v.reasons == ["no citation given"]


def test_half_the_citations_must_hold():
    one_of_three = claim(
        "Restaurant is great",
        ("review:r1", "grilled fish was excellent"),
        ("review:r2", "best restaurant in town"),
        ("description", "Michelin-starred chef"),
    )
    two_of_three = claim(
        "Restaurant is great",
        ("review:r1", "grilled fish was excellent"),
        ("description", "restaurant serving local fish"),
        ("review:r2", "best restaurant in town"),
    )
    assert validator.validate_claim(HOTEL, one_of_three).verdict is Verdict.REJECTED
    accepted = validator.validate_claim(HOTEL, two_of_three)
    assert accepted.verdict is Verdict.ACCEPTED
    assert accepted.graded.confidence is Confidence.CONFIRMED
    assert len(accepted.reasons) == 1


def test_critical_amenity_needs_the_strict_validator_too():
    v = validator.validate_claim(
        HOTEL,
        claim("Lake Suite has a jacuzzi", ("room:suite", "bathroom with jacuzzi tub"), amenity="hot_tub"),
    )
    assert v.verdict is Verdict.ACCEPTED
    assert v.amenity_check is not None


def test_real_quote_that_does_not_support_a_critical_claim_is_rejected():
    hotel = make_hotel(reviews=[Review("r1", "The pool is beautiful but the water was freezing.")])
    v = validator.validate_claim(
        hotel, claim("The pool is heated", ("review:r1", "The pool is beautiful"), amenity="heated_pool")
    )
    assert v.citations[0].ok
    assert v.verdict is Verdict.REJECTED
    assert "contradicted" in v.reasons[-1]


def test_validate_returns_one_verdict_per_claim():
    claims = [claim("a", ("review:r1", "grilled fish")), claim("b")]
    assert [v.verdict for v in validator.validate(HOTEL, claims)] == [Verdict.ACCEPTED, Verdict.REJECTED]
