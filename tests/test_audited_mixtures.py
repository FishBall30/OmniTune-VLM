import pytest

from scripts.summarize_audited_mixtures import aggregate_mixture


def test_replacement_draws_keep_multiplicity_and_separate_cost_denominators():
    rows = [{"id": "a", "source": "domain", "token_count": 100},
            {"id": "a", "source": "domain", "token_count": 100},
            {"id": "b", "source": "text", "token_count": 100}]
    costs = {key: {"source": source, "previous_processor_input_tokens": 100,
                   "truncated": False, "visual_tokens_preserved": True,
                   "bounded": {"input_tokens": tokens, "supervised_tokens": labels}}
             for key, source, tokens, labels in [("a", "domain", 110, 2), ("b", "text", 100, 80)]}
    result = aggregate_mixture(rows, costs)
    assert result["draws"] == 3 and result["unique_ids"] == 2
    assert result["lf_input_tokens"]["total"] == 320
    assert result["supervised_tokens"]["total"] == 84
    assert result["supervised_tokens"]["ratios"]["domain"] == 4 / 84


def test_missing_or_changed_audited_cost_cannot_be_silently_recounted():
    row = {"id": "a", "source": "domain", "token_count": 100}
    with pytest.raises(ValueError, match="unaudited"):
        aggregate_mixture([row], {})
    with pytest.raises(ValueError, match="differs"):
        aggregate_mixture([row], {"a": {"source": "domain", "previous_processor_input_tokens": 99}})
