# hotel-claim-verifier

**Cite or reject: an anti-hallucination layer for LLM claims about hotels.**

When an LLM summarizes hotel listings and guest reviews, it invents just the
details guests care most about: the in-room hot tub, the heated pool, the free
airport shuttle. This project makes the model *prove* every claim with a
verbatim quote from a named source. Code, not the model, checks each quote
against that source and grades it by how trustworthy the source is. Claims
about high-stakes amenities must also survive a strict, pattern-based check
that looks for contradictions anywhere in the hotel's data.

It runs fully offline (synthetic hotels, scripted model output), or live
against Claude through the official `anthropic` SDK.

## How it works

```mermaid
flowchart LR
    P[HotelDataProvider] --> H[HotelRecord<br/>facilities · rooms · description · reviews]
    H --> X[Extractor<br/>LLM or scripted]
    X -->|claims + citations| C{Quote found in<br/>the cited source?}
    C -->|no / wrong source / unknown id| R[REJECT]
    C -->|yes| K{Critical amenity?<br/>hot tub · heated pool · private pool}
    K -->|no| G[Grade by source hierarchy] --> A[ACCEPT<br/>with hedged wording]
    K -->|yes| S[StrictAmenityValidator<br/>positive / negative / exclusion patterns<br/>over every source + hierarchy]
    S -->|verified| A
    S -->|reviews only| V[NEEDS REVIEW]
    S -->|contradicted, restricted<br/>or too weak| R
```

1. **Citation check** ([`cross_validation.py`](src/hotel_claim_verifier/cross_validation.py)).
   Each citation names a source id (`facilities`, `description`, `room:<id>`,
   `review:<id>`) and a quote. The quote must occur *in that source*: an
   exact match ignoring case and whitespace, or a conservative fuzzy match
   ([`evidence.py`](src/hotel_claim_verifier/evidence.py)): at least 4 tokens,
   80% of them in order inside a window of the source. A quote found in a
   different source counts as *misattributed* and is rejected too. A claim
   needs at least half of its citations to hold.
2. **Source hierarchy** ([`hierarchy.py`](src/hotel_claim_verifier/hierarchy.py)).
   Verified quotes are graded `confirmed`, `likely` or `unverified`, and
   accepted claims are rephrased to match ("Confirmed: …", "Some guests
   report: …").

   | Rank | Source | Weight |
   |---|---|---|
   | 1 | Official facilities list | 1.00 |
   | 2 | Room details | 0.95 |
   | 3 | Hotel description | 0.80 |
   | 4 | Review from a verified stay | 0.60 |
   | 5 | Guest review | 0.40 |
   | 6 | Inferred | 0.20 |

3. **Strict check for critical amenities** ([`amenity_validator.py`](src/hotel_claim_verifier/amenity_validator.py)).
   A real quote is not proof: "the pool is beautiful" exists but says nothing
   about heating. For critical amenities the validator scans *all* of the
   hotel's sources with bilingual (EN/PT) patterns:
   - **positive** mentions support the amenity;
   - **negative** mentions reject it outright ("no bathtub", "a água estava gelada");
   - **exclusions** next to a positive mention reject it ("hot tub at the spa, for an extra fee").

   The amenity is verified only if the pattern score and the hierarchy agree
   *and* the best source is the hotel's own facilities list or room details.
   Reviews alone can at most send it to human review.

## Examples

The bundled demo verifies two fictional hotels against
[hand-written model output](examples/scripted_model_output.json) that mixes
grounded claims with the typical failure modes.

**Accepted:** the room details and a verified review both mention the hot tub.

```json
{
  "claim": "The Master Suite has a jacuzzi tub.",
  "verdict": "accepted",
  "published_text": "Confirmed: The Master Suite has a jacuzzi tub",
  "citations": [
    {"source_id": "room:master-suite", "quote": "bathroom with jacuzzi tub", "status": "exact"},
    {"source_id": "review:r1", "quote": "a banheira de hidromassagem era enorme", "status": "exact"}
  ],
  "amenity_check": {"decision": "verified", "primary_source": "room:master-suite", "hierarchy_confidence": 1.0}
}
```

**Rejected:** the quote is real, but the same review says the water was cold.

```json
{
  "claim": "The pool is heated.",
  "verdict": "rejected",
  "citations": [{"source_id": "review:r3", "quote": "A piscina é linda", "status": "exact"}],
  "reasons": [
    "critical amenity 'heated_pool': contradicted by review:r3: \"A piscina é linda, mas a água estava gelada em julho.\""
  ]
}
```

The full run:

```text
$ python -m hotel_claim_verifier
Serra Azul Lodge (serra-azul-lodge) - 50% of claims accepted
  [ACCEPT] The Master Suite has a jacuzzi tub.
           publish as: Confirmed: The Master Suite has a jacuzzi tub
           - critical amenity 'hot_tub': confirmed by room:master-suite
  [ACCEPT] Breakfast features local cheese.
           publish as: Confirmed: Breakfast features local cheese
  [REJECT] The pool is heated.
           - critical amenity 'heated_pool': contradicted by review:r3: "A piscina é linda, mas a água estava gelada em julho."
  [REJECT] Staff offer a free airport shuttle.
           - quote "the staff arranged a free airport shuttle for us" not found in review:r4

Harbor Light Hotel (harbor-light-hotel) - 20% of claims accepted
  [REJECT] Deluxe Ocean rooms have an in-room jacuzzi.
           - critical amenity 'hot_tub': only mentioned with a restriction in description, review:r1: "…a hot tub and sauna, available for an extra fee."
  [REVIEW] The indoor pool is heated.
           - critical amenity 'heated_pool': best source is review:r3; a critical amenity needs the hotel's own facilities list or room details
  [ACCEPT] Rooms have ocean views.
           publish as: Confirmed: Rooms have ocean views
  [REJECT] Breakfast is included in the rate.
           - quote "o café da manhã está incluso" not found in review:r2
  [REJECT] The hotel has a fitness centre.
           - quote "Fitness centre" is not in review:r1 (it is in facilities)
```

## Running it

Offline, no API key needed:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m hotel_claim_verifier            # text report
python -m hotel_claim_verifier --json     # full report with every check
pytest                                    # offline test suite
```

Live, with Claude extracting the claims (default model `claude-opus-5-6`,
which requires 30-day data retention unless your organization is eligible for zero data
retention):

```bash
pip install -e ".[anthropic]"
ant auth login        # or: export ANTHROPIC_API_KEY=...
python -m hotel_claim_verifier --extractor anthropic --hotel serra-azul-lodge
```

The live extractor asks for structured JSON output against
[`CLAIMS_SCHEMA`](src/hotel_claim_verifier/extraction.py) and treats the
response as untrusted input, exactly like the scripted one.

## Plugging in your own data

The verifier never fetches anything. Implement the two-method protocol and
pass `HotelRecord`s from any source you are allowed to use:

```python
from hotel_claim_verifier import HotelRecord, LLMClaimExtractor, AnthropicJSONModel, verify_hotel


class MyProvider:
    def ids(self) -> list[str]: ...
    def get(self, hotel_id: str) -> HotelRecord: ...


report = verify_hotel(MyProvider().get("some-id"), LLMClaimExtractor(AnthropicJSONModel()))
print(report.to_dict())
```

## Limitations

- Amenity checks are hotel-wide, not per room: "no bathtub" in one room type
  contradicts a hot-tub claim about another.
- The critical-amenity patterns are hand-written regexes for English and
  Portuguese and cover three amenities. They are a starting point to extend,
  not a complete taxonomy.
- Fuzzy matching tolerates small edits only. Translations and paraphrases are
  rejected on purpose; the prompt asks the model to quote verbatim.
- The scripted model output is written by hand to exercise each failure mode;
  CI runs only the offline path.

## Background

This is the verification core of an earlier multi-agent hotel-curation
prototype, extracted and rewritten as a standalone library. Compared with the
prototype, quote matching now uses whole tokens (the old substring check let
the quote word "a" match inside "pizza"), negation patterns no longer read
"noisy" as "no", exclusions count only next to an actual mention of the
amenity, and the validators run on a pluggable data source instead of
scraped pages.

## License

[MIT](LICENSE)
