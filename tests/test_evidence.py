import pytest

from hotel_claim_verifier.evidence import (
    Confidence,
    Evidence,
    Match,
    create_claim,
    find_absolute_statements,
    find_quote,
    render,
)
from hotel_claim_verifier.hierarchy import SourceType

REVIEW = (
    "Adorei o hotel! A piscina é maravilhosa e o café da manhã muito variado. "
    "Staff super atencioso. A vista do mar é incrível."
)


@pytest.mark.parametrize(
    "quote",
    ["A piscina é maravilhosa", "o café da manhã muito variado", "staff SUPER   atencioso"],
)
def test_real_quotes_are_found_exactly(quote):
    assert find_quote(quote, REVIEW) is Match.EXACT


@pytest.mark.parametrize(
    "quote",
    [
        "spa luxuoso com tratamentos exclusivos",
        "suítes românticas com banheira de hidromassagem",
        "jantar à luz de velas no terraço",
    ],
)
def test_invented_quotes_are_rejected(quote):
    assert find_quote(quote, REVIEW) is Match.NOT_FOUND


def test_fuzzy_match_tolerates_a_small_edit():
    assert find_quote("o café da manhã é muito variado", REVIEW) is Match.FUZZY


def test_fuzzy_match_can_be_disabled():
    assert find_quote("o café da manhã é muito variado", REVIEW, fuzzy=False) is Match.NOT_FOUND


def test_reworded_quote_is_not_a_fuzzy_match():
    assert find_quote("a vista para o mar é incrível", REVIEW) is Match.NOT_FOUND


def test_short_quotes_must_match_exactly():
    assert find_quote("piscina incrível", REVIEW) is Match.NOT_FOUND


def test_tokens_are_matched_whole_not_as_substrings():
    # The old implementation checked `word in source`, so "a", "e" and "o"
    # matched inside any longer word and nonsense quotes passed.
    assert find_quote("a e o a e o", "pizza queijo tomate") is Match.NOT_FOUND


def test_scattered_words_do_not_make_a_fuzzy_match():
    source = "The pool was great. Later we went to the beach. The room had a view."
    assert find_quote("the pool had a great view", source) is Match.NOT_FOUND


def test_empty_inputs_never_match():
    assert find_quote("", REVIEW) is Match.NOT_FOUND
    assert find_quote("piscina", "") is Match.NOT_FOUND


def _ev(source_id, source_type, match=Match.EXACT):
    return Evidence(source_id, source_type, "quote", match)


def test_claim_without_verified_evidence_is_unverified():
    claim = create_claim("Has a pool", [_ev("review:r1", SourceType.GUEST_REVIEW, Match.NOT_FOUND)])
    assert claim.confidence is Confidence.UNVERIFIED


def test_single_review_makes_a_claim_likely():
    claim = create_claim("Has a pool", [_ev("review:r1", SourceType.GUEST_REVIEW)])
    assert claim.confidence is Confidence.LIKELY


def test_two_independent_reviews_confirm_a_claim():
    claim = create_claim(
        "Has a good pool",
        [_ev("review:r1", SourceType.GUEST_REVIEW), _ev("review:r3", SourceType.GUEST_REVIEW)],
    )
    assert claim.confidence is Confidence.CONFIRMED
    assert claim.evidence_count == 2


def test_the_same_review_twice_is_not_independent():
    claim = create_claim(
        "Has a pool",
        [_ev("review:r1", SourceType.GUEST_REVIEW), _ev("review:r1", SourceType.GUEST_REVIEW)],
    )
    assert claim.confidence is Confidence.LIKELY


def test_exact_quote_from_the_listing_confirms_a_claim():
    claim = create_claim("Has a pool", [_ev("facilities", SourceType.OFFICIAL_FACILITIES)])
    assert claim.confidence is Confidence.CONFIRMED


def test_fuzzy_quote_from_the_listing_is_only_likely():
    claim = create_claim("Has a pool", [_ev("facilities", SourceType.OFFICIAL_FACILITIES, Match.FUZZY)])
    assert claim.confidence is Confidence.LIKELY


@pytest.mark.parametrize(
    ("confidence", "prefix"),
    [
        (Confidence.CONFIRMED, "Confirmed:"),
        (Confidence.LIKELY, "Some guests report:"),
        (Confidence.UNVERIFIED, "We found no evidence that:"),
    ],
)
def test_render_hedges_by_confidence(confidence, prefix):
    from hotel_claim_verifier.evidence import Claim

    assert render(Claim("The pool is heated.", confidence)) == f"{prefix} The pool is heated"


def test_absolute_statements_are_flagged():
    found = find_absolute_statements("All rooms have a jacuzzi. Café da manhã garantido!")
    assert len(found) == 2
    assert find_absolute_statements("Some guests mention a jacuzzi.") == []
