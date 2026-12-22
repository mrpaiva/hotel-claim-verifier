import pytest

from hotel_claim_verifier.hierarchy import (
    SOURCE_WEIGHTS,
    EvidenceSource,
    SourceType,
    Status,
    assess,
    highest_ranked,
)

OFFICIAL = EvidenceSource("facilities", SourceType.OFFICIAL_FACILITIES, "Jacuzzi bathtub in the suite")
ROOM = EvidenceSource("room:suite", SourceType.ROOM_DETAILS, "whirlpool bath")
VERIFIED = EvidenceSource("review:r1", SourceType.VERIFIED_REVIEW, "Loved the jacuzzi in our suite!")
GUEST = EvidenceSource("review:r2", SourceType.GUEST_REVIEW, "The jacuzzi was great")


def test_weights_follow_the_ranking():
    ordered = sorted(SourceType, key=lambda t: t.value)
    weights = [SOURCE_WEIGHTS[t] for t in ordered]
    assert weights == sorted(weights, reverse=True)


def test_highest_ranked_source_becomes_primary():
    result = assess([GUEST, ROOM, OFFICIAL], [], critical=True)
    assert result.primary is OFFICIAL
    assert result.confidence >= 0.8
    assert result.status is Status.CONFIRMED
    assert result.meets_critical_rank


def test_no_support_is_unverified():
    result = assess([], [], critical=False)
    assert result.status is Status.UNVERIFIED
    assert result.confidence == 0.0


def test_only_contradictions_is_conflicted():
    assert assess([], [GUEST], critical=False).status is Status.CONFLICTED


def test_as_many_conflicts_as_supports_is_conflicted():
    assert assess([OFFICIAL], [GUEST], critical=False).status is Status.CONFLICTED


def test_conflicts_lower_confidence():
    clean = assess([VERIFIED, GUEST], [], critical=False)
    disputed = assess([VERIFIED, GUEST], [ROOM], critical=False)
    assert disputed.confidence == pytest.approx(clean.confidence - 0.15)


def test_critical_amenities_are_scored_more_strictly():
    normal = assess([VERIFIED], [], critical=False)
    critical = assess([VERIFIED], [], critical=True)
    assert critical.confidence < normal.confidence
    # 0.6 + 0.1 bonus = 0.7: enough to confirm an ordinary claim, while the
    # critical version (x0.9 = 0.63) only reaches "likely".
    assert normal.status is Status.CONFIRMED
    assert critical.status is Status.LIKELY


def test_reviews_never_meet_the_critical_rank():
    result = assess([VERIFIED, GUEST], [], critical=True)
    assert not result.meets_critical_rank


def test_highest_ranked_of_nothing_is_none():
    assert highest_ranked([]) is None
