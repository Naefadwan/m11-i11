"""YOUR tests for the evaluation methodology helpers.

Per the integration guide, write at least 3 substantive tests against the
scorer helpers in `lib/`. At least 1 assertion per test. The autograder
enforces the structure via AST.
"""

from lib import ner_scorer, cypher_normalizer, grounding_scorer


def test_ner_scorer_handles_perfect_match():
    """compute_micro_f1 returns 1.0 on perfect match, ~0.0 on disjoint."""
    # Perfect match: 3 docs, predictions == gold
    pred = {
        "d1": [{"entity_text": "Acme", "entity_label": "ORG"},
               {"entity_text": "Boston", "entity_label": "LOC"}],
        "d2": [{"entity_text": "Jane", "entity_label": "PER"},
               {"entity_text": "Sony", "entity_label": "ORG"}],
        "d3": [{"entity_text": "Tokyo", "entity_label": "LOC"}],
    }
    gold = {
        "d1": [{"entity_text": "Acme", "entity_label": "ORG"},
               {"entity_text": "Boston", "entity_label": "LOC"}],
        "d2": [{"entity_text": "Jane", "entity_label": "PER"},
               {"entity_text": "Sony", "entity_label": "ORG"}],
        "d3": [{"entity_text": "Tokyo", "entity_label": "LOC"}],
    }
    p, r, f1 = ner_scorer.compute_micro_f1(pred, gold)
    assert abs(f1 - 1.0) < 1e-6, f"Expected F1=1.0 for perfect match, got {f1}"
    assert abs(p - 1.0) < 1e-6
    assert abs(r - 1.0) < 1e-6

    # Disjoint: no predictions match any gold
    pred2 = {
        "d1": [{"entity_text": "Wrong", "entity_label": "ORG"}],
        "d2": [],
        "d3": [{"entity_text": "AlsoWrong", "entity_label": "PER"}],
    }
    p2, r2, f12 = ner_scorer.compute_micro_f1(pred2, gold)
    assert f12 < 0.1, f"Expected F1≈0.0 for disjoint match, got {f12}"


def test_cypher_normalizer_collapses_whitespace():
    """normalize_cypher collapses whitespace and uppercases keywords."""
    raw = "match   (r:Restaurant)\n  return  r.name"
    expected = "MATCH (r:Restaurant) RETURN r.name"
    result = cypher_normalizer.normalize_cypher(raw)
    assert result == expected, (
        f"normalize_cypher({raw!r}) = {result!r}, expected {expected!r}"
    )

    # Verify keyword uppercasing on all seven keywords
    raw2 = "match (r) where r.x = 'a' optional match (r)-[:S]->(c) with r, c return r.name order by r.rating desc limit 5"
    out2 = cypher_normalizer.normalize_cypher(raw2)
    for kw in ("MATCH", "WHERE", "OPTIONAL", "WITH", "RETURN", "ORDER BY", "LIMIT"):
        assert kw in out2, f"Normalized output missing uppercase keyword {kw}: {out2}"


def test_grounding_scorer_excludes_declines():
    """is_decline matches canonical string; is_grounded checks both citation conditions."""
    decline_str = "I cannot answer this from the available sources."
    assert grounding_scorer.is_decline({"answer": decline_str}) is True
    assert grounding_scorer.is_decline({"answer": "Hello"}) is False
    assert grounding_scorer.is_decline({"answer": "I cannot answer that from these sources."}) is False

    # 10 answered + 5 declined => denominator = 10
    answered = [{"answer": "X", "citations": [{"chunk_id": "c1"}]}] * 10
    declined = [{"answer": decline_str, "citations": []}] * 5
    population = answered + declined
    denom = sum(1 for r in population if not grounding_scorer.is_decline(r))
    assert denom == 10, f"Expected denominator 10, got {denom}"

    # is_grounded: citations must be non-empty AND all must be in candidate set
    grounded_resp = {
        "answer": "ok",
        "citations": [{"chunk_id": "c1"}, {"chunk_id": "c2"}],
    }
    candidates = {"c1", "c2", "c3"}
    assert grounding_scorer.is_grounded(grounded_resp, candidates) is True

    # citing non-existent chunk => not grounded
    ungrounded_resp = {
        "answer": "ok",
        "citations": [{"chunk_id": "c1"}, {"chunk_id": "ghost"}],
    }
    assert grounding_scorer.is_grounded(ungrounded_resp, candidates) is False

    # no citations => not grounded
    no_cit_resp = {"answer": "ok", "citations": []}
    assert grounding_scorer.is_grounded(no_cit_resp, candidates) is False
