"""Strict validation for critical amenities.

Some amenities are both high-stakes for a guest and easy for an LLM to invent
(an in-room hot tub, a heated pool). For those, a verbatim quote is not enough:
the quote "the pool is beautiful" exists, but does not prove the pool is heated.

The validator scans every source of the hotel with bilingual (EN/PT) patterns:

* positive patterns support the amenity;
* negative patterns contradict it ("no bathtub", "a piscina estava gelada");
* exclusion patterns, when they appear next to a positive mention, show it is
  not what the claim implies ("hot tub at the spa, for an extra fee").

The pattern score is then combined with the source hierarchy: a critical
amenity is verified only when both agree and the best source is the hotel's own
facilities list or room details.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from .hierarchy import SOURCE_WEIGHTS, EvidenceSource, HierarchicalAssessment, Status, assess
from .sources import HotelRecord


@dataclass(frozen=True)
class AmenityPatterns:
    positive: list[str]
    negative: list[str] = field(default_factory=list)
    exclusion: list[str] = field(default_factory=list)


CRITICAL_AMENITIES: dict[str, AmenityPatterns] = {
    "hot_tub": AmenityPatterns(
        positive=[
            r"\bjacuzzi\b",
            r"\bhot ?tub\b",
            r"\bwhirlpool\b",
            r"\bhydro ?massage\b",
            r"\bhidromassagem\b",
            r"\bofur[oô]\b",
        ],
        negative=[
            r"\bno (jacuzzi|hot ?tub|bath ?tub|whirlpool)\b",
            r"\bshower only\b",
            r"\bsem (banheira|hidromassagem|jacuzzi)\b",
            r"\bnão (tem|há|havia|tinha) (banheira|hidromassagem|jacuzzi)\b",
        ],
        exclusion=[
            r"\b(extra|additional) (fee|charge|cost)\b",
            r"\bspa (centre|center)\b",
            r"\bat the spa\b",
            r"\btaxa (extra|adicional)\b",
            r"\bmediante pagamento\b",
        ],
    ),
    "heated_pool": AmenityPatterns(
        positive=[
            r"\bheated\b[^.]{0,20}\bpool\b",
            r"\bpool\b[^.]{0,20}\bheated\b",
            r"\bwarm\b[^.]{0,10}\bpool\b",
            r"\bpiscina\b[^.]{0,20}\baquecida\b",
        ],
        negative=[
            r"\bunheated\b",
            r"\bnot heated\b",
            r"\bpool\b[^.]{0,40}\b(cold|freezing|icy)\b",
            r"\bpiscina\b[^.]{0,40}\b(gelada|fria|congelante)\b",
            r"\bnão (é )?aquecida\b",
        ],
        exclusion=[
            r"\bseasonal(ly)? heated\b",
            r"\bheated (only )?in (the )?summer\b",
            r"\baquecida (apenas|só) no verão\b",
        ],
    ),
    "private_pool": AmenityPatterns(
        positive=[r"\bprivate pool\b", r"\bplunge pool\b", r"\bpiscina privativa\b"],
        negative=[r"\bshared pool\b", r"\bpiscina compartilhada\b"],
    ),
}

#: Thresholds for combining the pattern score with the hierarchy assessment.
PATTERN_CONFIRM = 0.8
PATTERN_REVIEW = 0.6


class AmenityDecision(str, Enum):
    VERIFIED = "verified"
    NEEDS_REVIEW = "needs_review"
    REJECTED = "rejected"


@dataclass(frozen=True)
class PatternHit:
    source_id: str
    pattern: str
    snippet: str


@dataclass(frozen=True)
class AmenityCheck:
    amenity: str
    decision: AmenityDecision
    reason: str
    pattern_score: float
    assessment: HierarchicalAssessment
    positive: list[PatternHit] = field(default_factory=list)
    negative: list[PatternHit] = field(default_factory=list)
    exclusion: list[PatternHit] = field(default_factory=list)


def is_critical(amenity: str | None) -> bool:
    return amenity in CRITICAL_AMENITIES


class StrictAmenityValidator:
    def __init__(self, amenities: dict[str, AmenityPatterns] | None = None):
        self.amenities = amenities if amenities is not None else CRITICAL_AMENITIES

    def validate(self, hotel: HotelRecord, amenity: str) -> AmenityCheck:
        patterns = self.amenities[amenity]
        positive: list[PatternHit] = []
        negative: list[PatternHit] = []
        exclusion: list[PatternHit] = []
        supporting: list[EvidenceSource] = []
        conflicting: list[EvidenceSource] = []

        for doc in hotel.documents().values():
            source = EvidenceSource(doc.source_id, doc.source_type, doc.text)
            pos = _hits(doc.source_id, doc.text, patterns.positive)
            neg = _hits(doc.source_id, doc.text, patterns.negative)
            # An exclusion only matters next to a mention of the amenity itself.
            exc = _hits(doc.source_id, doc.text, patterns.exclusion) if pos else []
            positive += pos
            negative += neg
            exclusion += exc
            if neg:
                conflicting.append(source)
            elif pos and not exc:
                supporting.append(source)

        weights = {d.source_id: SOURCE_WEIGHTS[d.source_type] for d in hotel.documents().values()}
        pattern_score = sum(weights[s] for s in {h.source_id for h in positive})
        pattern_score -= sum(weights[s] for s in {h.source_id for h in negative})
        pattern_score = max(0.0, pattern_score)

        assessment = assess(supporting, conflicting, critical=True)
        decision, reason = self._decide(pattern_score, assessment, negative, exclusion)
        return AmenityCheck(
            amenity=amenity,
            decision=decision,
            reason=reason,
            pattern_score=round(pattern_score, 3),
            assessment=assessment,
            positive=positive,
            negative=negative,
            exclusion=exclusion,
        )

    @staticmethod
    def _decide(
        pattern_score: float,
        assessment: HierarchicalAssessment,
        negative: list[PatternHit],
        exclusion: list[PatternHit],
    ) -> tuple[AmenityDecision, str]:
        if negative:
            where = ", ".join(sorted({h.source_id for h in negative}))
            return AmenityDecision.REJECTED, f'contradicted by {where}: "{negative[0].snippet}"'
        if exclusion:
            where = ", ".join(sorted({h.source_id for h in exclusion}))
            return (
                AmenityDecision.REJECTED,
                f'only mentioned with a restriction in {where}: "{exclusion[0].snippet}"',
            )
        if (
            pattern_score >= PATTERN_CONFIRM
            and assessment.status is Status.CONFIRMED
            and assessment.meets_critical_rank
        ):
            return AmenityDecision.VERIFIED, f"confirmed by {assessment.primary.source_id}"
        if pattern_score >= PATTERN_REVIEW and assessment.status in (Status.CONFIRMED, Status.LIKELY):
            return (
                AmenityDecision.NEEDS_REVIEW,
                f"best source is {assessment.primary.source_id}; a critical amenity needs "
                "the hotel's own facilities list or room details",
            )
        return AmenityDecision.REJECTED, "not enough evidence for a critical amenity"


def _hits(source_id: str, text: str, patterns: list[str]) -> list[PatternHit]:
    lowered = text.casefold()
    hits = []
    for pattern in patterns:
        m = re.search(pattern, lowered)
        if m:
            hits.append(PatternHit(source_id, pattern, _context(text, m.start(), m.end())))
    return hits


def _context(text: str, start: int, end: int, size: int = 40) -> str:
    """Return the match with up to ``size`` characters around it, cut at word boundaries."""
    left = max(0, start - size)
    right = min(len(text), end + size)
    if left > 0:
        left = text.find(" ", left, start) + 1 or start
    if right < len(text):
        cut = text.rfind(" ", end, right)
        right = cut if cut != -1 else end
    prefix = "…" if left > 0 else ""
    suffix = "…" if right < len(text) else ""
    return f"{prefix}{text[left:right].strip()}{suffix}"
