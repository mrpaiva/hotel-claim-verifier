"""Evidence primitives: a claim is only as good as the quotes that back it.

Every claim an LLM makes about a hotel must cite a verbatim quote from a named
source. This module decides whether a quote really occurs in its source and how
much confidence a set of verified quotes buys.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum

from .hierarchy import SourceType

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_QUOTE_CHARS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})

#: Minimum number of tokens a quote needs before fuzzy matching is allowed.
FUZZY_MIN_TOKENS = 4
#: Share of quote tokens that must appear, in order, inside one source window.
FUZZY_MIN_RATIO = 0.8


class Match(str, Enum):
    """How a cited quote was found in its source."""

    EXACT = "exact"
    FUZZY = "fuzzy"
    NOT_FOUND = "not_found"


class Confidence(str, Enum):
    CONFIRMED = "confirmed"
    LIKELY = "likely"
    UNVERIFIED = "unverified"


def normalize(text: str) -> str:
    """Case-fold, unify quotes and collapse whitespace (accents are kept)."""
    text = unicodedata.normalize("NFC", text).translate(_QUOTE_CHARS).casefold()
    return " ".join(text.split())


def tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(normalize(text))


def find_quote(quote: str, source: str, *, fuzzy: bool = True) -> Match:
    """Check that ``quote`` occurs in ``source``.

    An exact match is a case- and whitespace-insensitive substring match. A
    fuzzy match tolerates small edits (a dropped article, a typo) in quotes of at
    least ``FUZZY_MIN_TOKENS`` words: at least ``FUZZY_MIN_RATIO`` of the quote's
    tokens must appear *in order* within a window of the source no longer than
    the quote plus a little slack. Matching whole tokens (not substrings) avoids
    the classic bug where the quote word "a" "matches" inside "pizza".
    """
    if not quote.strip() or not source.strip():
        return Match.NOT_FOUND

    if normalize(quote) in normalize(source):
        return Match.EXACT
    if not fuzzy:
        return Match.NOT_FOUND

    q = tokens(quote)
    s = tokens(source)
    if len(q) < FUZZY_MIN_TOKENS:
        return Match.NOT_FOUND

    window = len(q) + max(2, len(q) // 4)
    needed = FUZZY_MIN_RATIO * len(q)
    for start in range(len(s)):
        if s[start] not in q:
            continue
        if _in_order_hits(q, s[start : start + window]) >= needed:
            return Match.FUZZY
    return Match.NOT_FOUND


def _in_order_hits(quote_tokens: list[str], window: list[str]) -> int:
    """Length of the longest common subsequence of the two token lists."""
    prev = [0] * (len(window) + 1)
    for qt in quote_tokens:
        cur = [0] * (len(window) + 1)
        for j, wt in enumerate(window, start=1):
            cur[j] = prev[j - 1] + 1 if qt == wt else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


@dataclass(frozen=True)
class Evidence:
    """A quote that was checked against the source it claims to come from."""

    source_id: str
    source_type: SourceType
    quote: str
    match: Match
    reviewer: str | None = None
    date: str | None = None

    @property
    def verified(self) -> bool:
        return self.match in (Match.EXACT, Match.FUZZY)


@dataclass(frozen=True)
class Claim:
    text: str
    confidence: Confidence
    evidence: list[Evidence] = field(default_factory=list)

    @property
    def evidence_count(self) -> int:
        return len(self.evidence)


_AUTHORITATIVE = {
    SourceType.OFFICIAL_FACILITIES,
    SourceType.ROOM_DETAILS,
    SourceType.HOTEL_DESCRIPTION,
}


def create_claim(text: str, evidence: list[Evidence]) -> Claim:
    """Grade a claim from its *verified* evidence only.

    * confirmed: an exact quote from the hotel's own listing, or verified quotes
      from at least two independent sources;
    * likely: a single verified quote (typically one guest review);
    * unverified: nothing verified.
    """
    verified = [e for e in evidence if e.verified]
    if not verified:
        confidence = Confidence.UNVERIFIED
    elif any(e.source_type in _AUTHORITATIVE and e.match is Match.EXACT for e in verified):
        confidence = Confidence.CONFIRMED
    elif len({e.source_id for e in verified}) >= 2:
        confidence = Confidence.CONFIRMED
    else:
        confidence = Confidence.LIKELY
    return Claim(text=text, confidence=confidence, evidence=list(evidence))


HEDGES = {
    Confidence.CONFIRMED: "Confirmed: {text}",
    Confidence.LIKELY: "Some guests report: {text}",
    Confidence.UNVERIFIED: "We found no evidence that: {text}",
}

#: Absolute phrasings that should never reach published copy unhedged.
ABSOLUTE_PATTERNS = [
    r"\ball rooms (have|include|feature)\b",
    r"\bevery room\b",
    r"\bguaranteed?\b",
    r"\btodos os quartos\b",
    r"\bgarantid[oa]s?\b",
    r"\bsempre\b",
    r"\balways\b",
]


def render(claim: Claim) -> str:
    """Phrase a claim with wording that matches its confidence."""
    return HEDGES[claim.confidence].format(text=claim.text.rstrip("."))


def find_absolute_statements(text: str) -> list[str]:
    """Return the absolute phrasings found in ``text`` (case-insensitive)."""
    lowered = normalize(text)
    return [p for p in ABSOLUTE_PATTERNS if re.search(p, lowered)]
