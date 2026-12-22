"""Hotel data model and pluggable data providers.

The verifier never fetches anything itself: it reads ``HotelRecord`` objects
from a ``HotelDataProvider``. The bundled ``JsonFileProvider`` reads the
synthetic fixtures in ``examples/``; plug in your own provider to read from an
API or database you are allowed to use.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .hierarchy import SourceType


@dataclass(frozen=True)
class Review:
    id: str
    text: str
    reviewer: str | None = None
    date: str | None = None
    verified_stay: bool = False


@dataclass(frozen=True)
class Room:
    id: str
    name: str
    description: str


@dataclass(frozen=True)
class SourceDocument:
    """One citable piece of text, addressed by a stable ``source_id``."""

    source_id: str
    source_type: SourceType
    text: str
    reviewer: str | None = None
    date: str | None = None


@dataclass(frozen=True)
class HotelRecord:
    id: str
    name: str
    description: str = ""
    facilities: list[str] = field(default_factory=list)
    rooms: list[Room] = field(default_factory=list)
    reviews: list[Review] = field(default_factory=list)

    def documents(self) -> dict[str, SourceDocument]:
        """All citable sources, keyed by the id an LLM must cite."""
        docs: list[SourceDocument] = []
        if self.facilities:
            docs.append(
                SourceDocument("facilities", SourceType.OFFICIAL_FACILITIES, "; ".join(self.facilities))
            )
        if self.description:
            docs.append(SourceDocument("description", SourceType.HOTEL_DESCRIPTION, self.description))
        for room in self.rooms:
            docs.append(
                SourceDocument(f"room:{room.id}", SourceType.ROOM_DETAILS, f"{room.name}: {room.description}")
            )
        for review in self.reviews:
            kind = SourceType.VERIFIED_REVIEW if review.verified_stay else SourceType.GUEST_REVIEW
            docs.append(
                SourceDocument(f"review:{review.id}", kind, review.text, review.reviewer, review.date)
            )
        return {d.source_id: d for d in docs}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HotelRecord:
        try:
            return cls(
                id=data["id"],
                name=data["name"],
                description=data.get("description", ""),
                facilities=list(data.get("facilities", [])),
                rooms=[Room(**r) for r in data.get("rooms", [])],
                reviews=[Review(**r) for r in data.get("reviews", [])],
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"invalid hotel record {data.get('id', '?')!r}: {exc}") from exc


class HotelDataProvider(Protocol):
    def ids(self) -> list[str]: ...

    def get(self, hotel_id: str) -> HotelRecord: ...


class InMemoryProvider:
    def __init__(self, hotels: Iterable[HotelRecord]):
        self._hotels = {h.id: h for h in hotels}

    def ids(self) -> list[str]:
        return list(self._hotels)

    def get(self, hotel_id: str) -> HotelRecord:
        try:
            return self._hotels[hotel_id]
        except KeyError:
            raise KeyError(f"unknown hotel id {hotel_id!r}; known: {', '.join(self._hotels)}") from None


class JsonFileProvider(InMemoryProvider):
    """Reads ``{"hotels": [...]}`` from a JSON file."""

    def __init__(self, path: str | Path):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        super().__init__(HotelRecord.from_dict(h) for h in raw["hotels"])
