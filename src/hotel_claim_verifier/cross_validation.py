"""Cross-validation: check every claim's citations against the cited sources.

A citation passes only if its quote is found in *the source it names*. A quote
that exists somewhere else in the hotel's data is reported as misattributed and
does not count: an LLM that cites the wrong review is still guessing.

A claim is accepted when at least one citation passes and at least half of its
citations pass. Claims about critical amenities must also pass the
``StrictAmenityValidator``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum

from .amenity_validator import AmenityCheck, AmenityDecision, StrictAmenityValidator, is_critical
from .evidence import Claim, Evidence, Match, create_claim, find_quote, render
from .sources import HotelRecord, SourceDocument

logger = logging.getLogger(__name__)

MIN_VALID_CITATION_SHARE = 0.5


@dataclass(frozen=True)
class Citation:
    source_id: str
    quote: str


@dataclass(frozen=True)
class ExtractedClaim:
    """A claim as produced by the extractor (usually an LLM), not yet trusted."""

    text: str
    citations: list[Citation]
    amenity: str | None = None


class CitationStatus(str, Enum):
    EXACT = "exact"
    FUZZY = "fuzzy"
    NOT_FOUND = "not_found"
    MISATTRIBUTED = "misattributed"
    UNKNOWN_SOURCE = "unknown_source"


@dataclass(frozen=True)
class CitationCheck:
    citation: Citation
    status: CitationStatus
    found_in: str | None = None

    @property
    def ok(self) -> bool:
        return self.status in (CitationStatus.EXACT, CitationStatus.FUZZY)


class Verdict(str, Enum):
    ACCEPTED = "accepted"
    NEEDS_REVIEW = "needs_review"
    REJECTED = "rejected"


@dataclass(frozen=True)
class ClaimVerdict:
    claim: ExtractedClaim
    verdict: Verdict
    reasons: list[str]
    citations: list[CitationCheck]
    graded: Claim
    amenity_check: AmenityCheck | None = None
    published_text: str | None = None


@dataclass
class CrossValidator:
    amenity_validator: StrictAmenityValidator = field(default_factory=StrictAmenityValidator)

    def validate(self, hotel: HotelRecord, claims: list[ExtractedClaim]) -> list[ClaimVerdict]:
        verdicts = [self.validate_claim(hotel, c) for c in claims]
        accepted = sum(v.verdict is Verdict.ACCEPTED for v in verdicts)
        logger.info("%s: %d/%d claims accepted", hotel.id, accepted, len(verdicts))
        return verdicts

    def validate_claim(self, hotel: HotelRecord, claim: ExtractedClaim) -> ClaimVerdict:
        docs = hotel.documents()
        checks = [self._check_citation(c, docs) for c in claim.citations]
        evidence = [
            Evidence(
                source_id=chk.citation.source_id,
                source_type=docs[chk.citation.source_id].source_type,
                quote=chk.citation.quote,
                match=Match(chk.status.value),
                reviewer=docs[chk.citation.source_id].reviewer,
                date=docs[chk.citation.source_id].date,
            )
            for chk in checks
            if chk.ok
        ]
        graded = create_claim(claim.text, evidence)
        reasons = [_describe(chk) for chk in checks if not chk.ok]

        valid = sum(chk.ok for chk in checks)
        if not checks:
            return self._verdict(claim, Verdict.REJECTED, ["no citation given"], checks, graded)
        if valid == 0 or valid < MIN_VALID_CITATION_SHARE * len(checks):
            return self._verdict(claim, Verdict.REJECTED, reasons, checks, graded)

        if is_critical(claim.amenity):
            check = self.amenity_validator.validate(hotel, claim.amenity)
            verdict = {
                AmenityDecision.VERIFIED: Verdict.ACCEPTED,
                AmenityDecision.NEEDS_REVIEW: Verdict.NEEDS_REVIEW,
                AmenityDecision.REJECTED: Verdict.REJECTED,
            }[check.decision]
            reasons.append(f"critical amenity '{claim.amenity}': {check.reason}")
            return self._verdict(claim, verdict, reasons, checks, graded, check)

        return self._verdict(claim, Verdict.ACCEPTED, reasons, checks, graded)

    @staticmethod
    def _verdict(
        claim: ExtractedClaim,
        verdict: Verdict,
        reasons: list[str],
        checks: list[CitationCheck],
        graded: Claim,
        amenity_check: AmenityCheck | None = None,
    ) -> ClaimVerdict:
        return ClaimVerdict(
            claim=claim,
            verdict=verdict,
            reasons=reasons,
            citations=checks,
            graded=graded,
            amenity_check=amenity_check,
            published_text=render(graded) if verdict is Verdict.ACCEPTED else None,
        )

    @staticmethod
    def _check_citation(citation: Citation, docs: dict[str, SourceDocument]) -> CitationCheck:
        doc = docs.get(citation.source_id)
        if doc is None:
            return CitationCheck(citation, CitationStatus.UNKNOWN_SOURCE)
        match = find_quote(citation.quote, doc.text)
        if match is not Match.NOT_FOUND:
            return CitationCheck(citation, CitationStatus(match.value), found_in=doc.source_id)
        for other in docs.values():
            if other.source_id == doc.source_id:
                continue
            if find_quote(citation.quote, other.text) is not Match.NOT_FOUND:
                return CitationCheck(citation, CitationStatus.MISATTRIBUTED, found_in=other.source_id)
        return CitationCheck(citation, CitationStatus.NOT_FOUND)


def _describe(check: CitationCheck) -> str:
    c = check.citation
    if check.status is CitationStatus.UNKNOWN_SOURCE:
        return f"cites unknown source '{c.source_id}'"
    if check.status is CitationStatus.MISATTRIBUTED:
        return f'quote "{c.quote}" is not in {c.source_id} (it is in {check.found_in})'
    return f'quote "{c.quote}" not found in {c.source_id}'
