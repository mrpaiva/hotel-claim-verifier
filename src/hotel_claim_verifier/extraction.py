"""Claim extraction: ask an LLM for claims, each with verbatim citations.

The extractor is deliberately untrusted. Its output is parsed defensively and
then handed to ``CrossValidator``, which decides what survives.

Two implementations ship with the package:

* ``LLMClaimExtractor`` prompts a ``JSONModel`` (``AnthropicJSONModel`` talks
  to Claude through the official ``anthropic`` SDK);
* ``ScriptedExtractor`` replays hand-written model output from a JSON file, so
  the demo and the test suite run offline and deterministically.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Protocol

from .amenity_validator import CRITICAL_AMENITIES
from .cross_validation import Citation, ExtractedClaim
from .sources import HotelRecord

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-6"

SYSTEM_PROMPT = """\
You extract factual claims about a hotel for a travel recommendation.

Rules:
1. Only state what the sources say. Never infer amenities that are not written down.
2. Every claim needs at least one citation: the id of the source and a quote copied
   VERBATIM from that source (same words, same language; do not translate or paraphrase).
3. Set "amenity" to one of the listed amenity keys when the claim is about it, else "other".
4. Prefer claims a guest would care about (bathroom, pool, breakfast, view, noise, staff).
"""

CLAIMS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "amenity": {"type": "string", "enum": [*CRITICAL_AMENITIES, "other"]},
                    "citations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "source_id": {"type": "string"},
                                "quote": {"type": "string"},
                            },
                            "required": ["source_id", "quote"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["claim", "amenity", "citations"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}


class Extractor(Protocol):
    def extract(self, hotel: HotelRecord) -> list[ExtractedClaim]: ...


class JSONModel(Protocol):
    def complete_json(self, *, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]: ...


class ExtractionError(RuntimeError):
    pass


def build_prompt(hotel: HotelRecord) -> str:
    lines = [f"Hotel: {hotel.name}", "", "Amenity keys: " + ", ".join(CRITICAL_AMENITIES), "", "Sources:"]
    for doc in hotel.documents().values():
        lines.append(f"[{doc.source_id}] ({doc.source_type.name.lower()}) {doc.text}")
    lines += ["", "Return the claims as JSON."]
    return "\n".join(lines)


def parse_claims(payload: Any) -> list[ExtractedClaim]:
    """Turn model output into ``ExtractedClaim`` objects, skipping malformed items."""
    if not isinstance(payload, dict) or not isinstance(payload.get("claims"), list):
        raise ExtractionError("model output has no 'claims' list")
    claims = []
    for i, item in enumerate(payload["claims"]):
        try:
            citations = [Citation(str(c["source_id"]), str(c["quote"])) for c in item["citations"]]
            amenity = item.get("amenity")
            claims.append(
                ExtractedClaim(
                    text=str(item["claim"]),
                    citations=citations,
                    amenity=None if amenity in (None, "other") else str(amenity),
                )
            )
        except (KeyError, TypeError) as exc:
            logger.warning("skipping malformed claim #%d: %r (%s)", i, item, exc)
    return claims


class LLMClaimExtractor:
    def __init__(self, model: JSONModel):
        self.model = model

    def extract(self, hotel: HotelRecord) -> list[ExtractedClaim]:
        payload = self.model.complete_json(
            system=SYSTEM_PROMPT, prompt=build_prompt(hotel), schema=CLAIMS_SCHEMA
        )
        claims = parse_claims(payload)
        logger.info("%s: model returned %d claims", hotel.id, len(claims))
        return claims


class ScriptedExtractor:
    """Replays model output stored as ``{hotel_id: {"claims": [...]}}``."""

    def __init__(self, path: str | Path):
        self.outputs: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))

    def extract(self, hotel: HotelRecord) -> list[ExtractedClaim]:
        if hotel.id not in self.outputs:
            raise ExtractionError(f"no scripted output for hotel {hotel.id!r}")
        return parse_claims(self.outputs[hotel.id])


class AnthropicJSONModel:
    """``JSONModel`` backed by Claude with structured JSON output.

    Credentials come from the environment (``ANTHROPIC_API_KEY`` or an
    ``ant auth login`` profile). The ``anthropic`` package is an optional extra:
    ``pip install "hotel-claim-verifier[anthropic]"``.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        effort: str = "medium",
        max_tokens: int = 16000,
        client: Any = None,
    ):
        if client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise ExtractionError(
                    'the anthropic SDK is not installed: pip install "hotel-claim-verifier[anthropic]"'
                ) from exc
            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens

    def complete_json(self, *, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
            # On a policy decline, let the API retry on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise ExtractionError(f"model declined the request: {getattr(response, 'stop_details', None)}")
        if response.stop_reason == "max_tokens":
            raise ExtractionError("model output was truncated (max_tokens)")
        # Claude Opus 5.6 can end a structured-output response without matching the schema.
        # The text may still be valid JSON, so check this before parsing.
        if response.stop_reason == "schema_enforcement_failed":
            raise ExtractionError("model output does not match the schema (schema_enforcement_failed)")
        text = next((b.text for b in response.content if b.type == "text"), None)
        if text is None:
            raise ExtractionError("model returned no text block")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise ExtractionError(f"model returned invalid JSON: {exc}") from exc
