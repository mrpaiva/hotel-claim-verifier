"""Source hierarchy: not every source is equally trustworthy.

A hotel's own facilities list outranks a room description, which outranks a
marketing blurb, which outranks a guest review. Critical amenities (the ones
LLMs love to invent, like an in-room hot tub) need evidence from the top of the
hierarchy; guest reviews alone can at most send them to human review.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class SourceType(Enum):
    """Source kinds, most reliable first (lower value = higher rank)."""

    OFFICIAL_FACILITIES = 1
    ROOM_DETAILS = 2
    HOTEL_DESCRIPTION = 3
    VERIFIED_REVIEW = 4
    GUEST_REVIEW = 5
    INFERRED = 6


SOURCE_WEIGHTS: dict[SourceType, float] = {
    SourceType.OFFICIAL_FACILITIES: 1.0,
    SourceType.ROOM_DETAILS: 0.95,
    SourceType.HOTEL_DESCRIPTION: 0.8,
    SourceType.VERIFIED_REVIEW: 0.6,
    SourceType.GUEST_REVIEW: 0.4,
    SourceType.INFERRED: 0.2,
}

#: A critical amenity must have its best supporting source at or above this rank.
CRITICAL_MIN_RANK = SourceType.ROOM_DETAILS

MULTI_SOURCE_BONUS = 0.1
MAX_MULTI_SOURCE_BONUS = 0.3
CONFLICT_PENALTY = 0.15
MAX_CONFLICT_PENALTY = 0.4
CRITICAL_STRICTNESS = 0.9


class Status(str, Enum):
    CONFIRMED = "confirmed"
    LIKELY = "likely"
    CONFLICTED = "conflicted"
    UNVERIFIED = "unverified"


@dataclass(frozen=True)
class EvidenceSource:
    source_id: str
    source_type: SourceType
    content: str

    @property
    def weight(self) -> float:
        return SOURCE_WEIGHTS[self.source_type]


@dataclass(frozen=True)
class HierarchicalAssessment:
    primary: EvidenceSource | None
    confidence: float
    status: Status
    supporting: list[EvidenceSource] = field(default_factory=list)
    conflicting: list[EvidenceSource] = field(default_factory=list)

    @property
    def meets_critical_rank(self) -> bool:
        return self.primary is not None and self.primary.source_type.value <= CRITICAL_MIN_RANK.value


def highest_ranked(sources: list[EvidenceSource]) -> EvidenceSource | None:
    return min(sources, key=lambda s: s.source_type.value, default=None)


def assess(
    supporting: list[EvidenceSource],
    conflicting: list[EvidenceSource],
    *,
    critical: bool,
) -> HierarchicalAssessment:
    """Score a claim from the sources that support and contradict it.

    confidence = weight of the best supporting source
                 + 0.1 per supporting source (max +0.3)
                 - 0.15 per conflicting source (max -0.4),
    then scaled by 0.9 for critical amenities and clamped to [0, 1].
    """
    primary = highest_ranked(supporting)
    if primary is None:
        return HierarchicalAssessment(
            primary=None,
            confidence=0.0,
            status=Status.CONFLICTED if conflicting else Status.UNVERIFIED,
            conflicting=list(conflicting),
        )

    score = primary.weight
    score += min(len(supporting) * MULTI_SOURCE_BONUS, MAX_MULTI_SOURCE_BONUS)
    score -= min(len(conflicting) * CONFLICT_PENALTY, MAX_CONFLICT_PENALTY)
    if critical:
        score *= CRITICAL_STRICTNESS
    score = max(0.0, min(1.0, score))

    return HierarchicalAssessment(
        primary=primary,
        confidence=score,
        status=_status(score, supporting, conflicting, critical=critical),
        supporting=list(supporting),
        conflicting=list(conflicting),
    )


def _status(
    score: float,
    supporting: list[EvidenceSource],
    conflicting: list[EvidenceSource],
    *,
    critical: bool,
) -> Status:
    if conflicting and len(conflicting) >= len(supporting):
        return Status.CONFLICTED
    confirmed_at, likely_at = (0.8, 0.6) if critical else (0.7, 0.5)
    if score >= confirmed_at:
        return Status.CONFIRMED
    if score >= likely_at:
        return Status.LIKELY
    return Status.UNVERIFIED
