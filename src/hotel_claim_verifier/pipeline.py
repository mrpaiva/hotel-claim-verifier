"""End-to-end: extract claims for a hotel, verify them, build a report."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .cross_validation import ClaimVerdict, CrossValidator, Verdict
from .extraction import Extractor
from .sources import HotelRecord


@dataclass(frozen=True)
class HotelReport:
    hotel_id: str
    hotel_name: str
    verdicts: list[ClaimVerdict]

    def by_verdict(self, verdict: Verdict) -> list[ClaimVerdict]:
        return [v for v in self.verdicts if v.verdict is verdict]

    @property
    def acceptance_rate(self) -> float:
        if not self.verdicts:
            return 0.0
        return len(self.by_verdict(Verdict.ACCEPTED)) / len(self.verdicts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hotel_id": self.hotel_id,
            "hotel_name": self.hotel_name,
            "acceptance_rate": round(self.acceptance_rate, 3),
            "claims": [_verdict_dict(v) for v in self.verdicts],
        }


def verify_hotel(
    hotel: HotelRecord, extractor: Extractor, validator: CrossValidator | None = None
) -> HotelReport:
    validator = validator or CrossValidator()
    claims = extractor.extract(hotel)
    return HotelReport(hotel.id, hotel.name, validator.validate(hotel, claims))


def _verdict_dict(v: ClaimVerdict) -> dict[str, Any]:
    out: dict[str, Any] = {
        "claim": v.claim.text,
        "amenity": v.claim.amenity,
        "verdict": v.verdict.value,
        "confidence": v.graded.confidence.value,
        "published_text": v.published_text,
        "reasons": v.reasons,
        "citations": [
            {
                "source_id": c.citation.source_id,
                "quote": c.citation.quote,
                "status": c.status.value,
                "found_in": c.found_in,
            }
            for c in v.citations
        ],
    }
    if v.amenity_check is not None:
        a = v.amenity_check
        out["amenity_check"] = {
            "decision": a.decision.value,
            "reason": a.reason,
            "pattern_score": a.pattern_score,
            "hierarchy_confidence": round(a.assessment.confidence, 3),
            "hierarchy_status": a.assessment.status.value,
            "primary_source": a.assessment.primary.source_id if a.assessment.primary else None,
        }
    return out
