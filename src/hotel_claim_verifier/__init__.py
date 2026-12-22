"""Verify LLM-generated claims about hotels against the sources they cite."""

from .amenity_validator import AmenityDecision, StrictAmenityValidator
from .cross_validation import Citation, CrossValidator, ExtractedClaim, Verdict
from .evidence import Confidence, Match, create_claim, find_quote
from .extraction import AnthropicJSONModel, LLMClaimExtractor, ScriptedExtractor
from .pipeline import HotelReport, verify_hotel
from .sources import HotelDataProvider, HotelRecord, JsonFileProvider

__all__ = [
    "AmenityDecision",
    "AnthropicJSONModel",
    "Citation",
    "Confidence",
    "CrossValidator",
    "ExtractedClaim",
    "HotelDataProvider",
    "HotelRecord",
    "HotelReport",
    "JsonFileProvider",
    "LLMClaimExtractor",
    "Match",
    "ScriptedExtractor",
    "StrictAmenityValidator",
    "Verdict",
    "create_claim",
    "find_quote",
    "verify_hotel",
]
