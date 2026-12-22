"""Command-line entry point: ``hotel-claim-verifier`` / ``python -m hotel_claim_verifier``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .cross_validation import Verdict
from .extraction import (
    DEFAULT_MODEL,
    AnthropicJSONModel,
    ExtractionError,
    LLMClaimExtractor,
    ScriptedExtractor,
)
from .pipeline import HotelReport, verify_hotel
from .sources import JsonFileProvider

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"

_MARK = {Verdict.ACCEPTED: "ACCEPT", Verdict.NEEDS_REVIEW: "REVIEW", Verdict.REJECTED: "REJECT"}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    provider = JsonFileProvider(args.hotels)
    if args.extractor == "scripted":
        extractor = ScriptedExtractor(args.scripted_output)
    else:
        extractor = LLMClaimExtractor(AnthropicJSONModel(model=args.model))

    hotel_ids = [args.hotel] if args.hotel else provider.ids()
    reports = []
    try:
        for hotel_id in hotel_ids:
            reports.append(verify_hotel(provider.get(hotel_id), extractor))
    except (KeyError, ExtractionError) as exc:
        logging.getLogger(__name__).error("%s", exc)
        return 2

    if args.json:
        json.dump([r.to_dict() for r in reports], sys.stdout, indent=2, ensure_ascii=False)
        sys.stdout.write("\n")
    else:
        sys.stdout.write("\n\n".join(format_report(r) for r in reports) + "\n")
    return 0


def format_report(report: HotelReport) -> str:
    lines = [f"{report.hotel_name} ({report.hotel_id}) - {report.acceptance_rate:.0%} of claims accepted"]
    for v in report.verdicts:
        lines.append(f"  [{_MARK[v.verdict]}] {v.claim.text}")
        if v.published_text:
            lines.append(f"           publish as: {v.published_text}")
        for reason in v.reasons:
            lines.append(f"           - {reason}")
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hotel-claim-verifier",
        description="Verify LLM claims about hotels against the sources they cite.",
    )
    p.add_argument("--hotels", type=Path, default=EXAMPLES / "hotels.json", help="hotel fixtures (JSON)")
    p.add_argument("--hotel", help="verify only this hotel id")
    p.add_argument(
        "--extractor",
        choices=["scripted", "anthropic"],
        default="scripted",
        help="scripted: replay hand-written model output (offline, default); anthropic: call Claude",
    )
    p.add_argument(
        "--scripted-output",
        type=Path,
        default=EXAMPLES / "scripted_model_output.json",
        help="model output to replay with --extractor scripted",
    )
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Claude model id (default: {DEFAULT_MODEL})")
    p.add_argument("--json", action="store_true", help="print the full report as JSON")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return p


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
