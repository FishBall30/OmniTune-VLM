import pytest

from scripts.audit_preprocessing import load_verified_upstream, select_rows, summarize_labels


def test_mask_audit_rejects_prompt_supervision_and_zero_targets():
    good = summarize_labels([7, 99, 12, 13], [-100, -100, 12, 13], 99)
    assert (good["supervised_tokens"], good["masked_tokens"], good["image_tokens"]) == (2, 2, 1)
    for labels in ([7, -100, 12, 13], [-100] * 4, [-100, -100, 15, 13], [-100, 99, 12, 13]):
        with pytest.raises(ValueError):
            summarize_labels([7, 99, 12, 13], labels, 99)


def test_source_mismatch_is_rejected_before_upstream_import(tmp_path):
    path = tmp_path / "src/llamafactory/data/template.py"
    path.parent.mkdir(parents=True)
    path.write_text("raise RuntimeError('must never execute')")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_verified_upstream(tmp_path, {"files_sha256": {"data/template.py": "0" * 64}})


def test_selection_covers_sources_and_uses_frozen_cost_not_answers():
    rows = [{"id": "a", "source": "domain", "token_count": 4},
            {"id": "b", "source": "domain", "token_count": 9},
            {"id": "c", "source": "text", "token_count": 2}]
    assert [row["id"] for row in select_rows(rows, 1)] == ["b", "c"]
    assert select_rows(rows, 0) == rows
