"""Sampling plumbing tests only: no model loading or inference-quality claims."""
import sys

import pytest
from PIL import Image

from data_pipeline import generate_dpo_candidates as candidates
from data_pipeline.build_dpo_pairs import build_pairs
from data_pipeline.common import read_jsonl, write_json, write_jsonl
from eval.predict import generate_for_record, generated_token_count, generation_options, record_seed


def test_multi_candidate_lengths_do_not_count_padding_after_eos():
    assert generated_token_count([8, 9, 2, 0, 0], 2) == 3
    assert generated_token_count([8, 9, 3, 0, 0], [2, 3]) == 3
    assert generated_token_count([8, 9, 2, 2, 2], 2) == 3
    assert generated_token_count([8, 9, 10], None) == 3


def test_greedy_default_and_explicit_sampling_reach_generate():
    greedy = generation_options()
    assert greedy == {"do_sample": False, "max_new_tokens": 256, "num_return_sequences": 1}
    options = generation_options(64, True, 3, 0.9)
    seen = []

    class Model:
        def generate(self, **kwargs):
            seen.append(kwargs)
            return "generated"

    seeds = []
    output, seed = generate_for_record(Model(), {"input_ids": "tokens"}, options, 17, "item-9", seeds.append)
    assert output == "generated"
    assert seeds == [record_seed(17, "item-9")] == [seed]
    assert seen == [{"input_ids": "tokens", "max_new_tokens": 64, "do_sample": True,
                    "num_return_sequences": 3, "temperature": 0.9, "top_k": 0, "top_p": 1.0}]
    assert record_seed(17, "item-9") == record_seed(17, "item-9")
    assert len({record_seed(17, "item-9"), record_seed(18, "item-9"), record_seed(17, "item-10")}) == 3


@pytest.mark.parametrize("kwargs", [
    {"num_candidates": 2}, {"temperature": 0}, {"temperature": float("nan")},
    {"temperature": float("inf")}, {"do_sample": True, "num_candidates": 9},
])
def test_invalid_sampling_fails_before_model_loading(kwargs):
    with pytest.raises(ValueError):
        generation_options(**kwargs)


def test_candidate_identity_mapping_and_heldout_boundary():
    rows = [{"id": "source-b", "source": "domain", "group_id": "held-out-group",
             "prompt": "visible value?", "response": "42", "images": ["original.png"]}]
    seed = record_seed(5, "source-b")
    originals = [{"source_id": "source-b", "candidate_index": i, "seed": seed, "prediction": f"original-{i}"} for i in (1, 0)]
    negatives = [{"source_id": "source-b", "candidate_index": i, "seed": seed, "prediction": f"negative-{i}"} for i in (0, 1)]
    result = candidates.assemble_candidates(rows, originals, negatives, "local-sft", 2, 5, 0.8)
    assert [r["id"] for r in result] == ["source-b::candidate:0", "source-b::candidate:1"]
    assert [(r["original_model_answer"], r["rejected"]) for r in result] == [("original-0", "negative-0"), ("original-1", "negative-1")]
    assert [r["chosen"] for r in result] == ["original-0", "original-1"]
    assert all(r["reference_annotation"] == "42" for r in result)
    assert all(r["chosen_source"] == "unreviewed_original_image_policy_sample" for r in result)
    assert all(r["images"] == ["original.png"] and r["group_id"] == "held-out-group" for r in result)
    assert all(r["review_status"] == "pending" and r["generation_seed"] == seed for r in result)
    # Sampling never bypasses human review, or group isolation even after review.
    assert build_pairs(result)[0] == []
    reviewed = [dict(r, review_status="approved", reviewer="test-reviewer", evidence="fixture") for r in result]
    pairs, audit = build_pairs(reviewed, {"held-out-group"})
    assert pairs == [] and all(r["reason"] == "held_out_group" for r in audit)
    with pytest.raises(ValueError, match="cover exactly"):
        candidates.assemble_candidates(rows, originals[:1], negatives, "m", 2, 5, 0.8)
    with pytest.raises(ValueError, match="seed provenance"):
        candidates.assemble_candidates(rows, [dict(r, seed=0) for r in originals], negatives, "m", 2, 5, 0.8)


@pytest.mark.parametrize("failed_variant", ["original", "degraded"])
def test_failed_generation_cannot_pass_by_only_marking_approved(failed_variant):
    rows = [{"id": "source", "source": "domain", "group_id": "train-group",
             "prompt": "value?", "response": "42", "images": ["original.png"]}]
    original = {"source_id": "source", "candidate_index": 0,
                "seed": record_seed(42, "source"), "prediction": "model-chosen"}
    degraded = dict(original, prediction="model-rejected")
    failed = original if failed_variant == "original" else degraded
    failed["error"] = "RuntimeError: partial generation failed"
    result = candidates.assemble_candidates(rows, [original], [degraded], "m", 1, 42, 0.7)
    assert result[0]["review_status"] == "pending"
    assert result[0]["generation_errors"] == {failed_variant: failed["error"]}
    assert result[0]["chosen" if failed_variant == "original" else "rejected"] == ""
    approved = [dict(result[0], review_status="approved", reviewer="reviewer", evidence="unchecked")]
    pairs, audit = build_pairs(approved)
    assert pairs == [] and audit[0]["reason"] == "empty_or_identical_answers"


def test_cli_passes_sampling_and_keeps_original_assets(tmp_path, monkeypatch):
    image_path = tmp_path / "source.png"
    Image.new("RGB", (32, 32), "red").save(image_path)
    train = tmp_path / "train.jsonl"
    write_jsonl(train, [{"id": "source-1", "source": "domain", "group_id": "train-asset",
                        "prompt": "What color?", "response": "red", "images": [str(image_path)]}])
    out = tmp_path / "run"
    calls = []

    def fake_subprocess(command, check):
        assert check is True
        calls.append(command)
        assert command[command.index("--do-sample") + 1] == "--num-candidates"
        assert command[command.index("--num-candidates") + 1] == "2"
        assert command[command.index("--seed") + 1] == "17"
        assert command[command.index("--temperature") + 1] == "0.6"
        rows = read_jsonl(command[3])
        outputs = [{"source_id": row["id"], "candidate_index": i,
                    "seed": record_seed(17, row["id"]), "prediction": f"fixture-{i}"}
                   for row in rows for i in range(2)]
        write_jsonl(command[4], outputs)
        write_json(command[4] + ".manifest.json", {"backend": "test stub; no model executed"})

    monkeypatch.setattr(candidates.subprocess, "run", fake_subprocess)
    monkeypatch.setattr(sys, "argv", ["generate", str(train), str(out), "--model", "local-sft",
                                     "--limit", "1", "--num-candidates", "2", "--seed", "17", "--temperature", "0.6"])
    candidates.main()
    assert len(calls) == 2
    result = read_jsonl(out / "candidates_to_review.jsonl")
    assert len(result) == 2 and all(r["images"] == [str(image_path)] for r in result)
    assert (out / "candidate_manifest.json").is_file()
    with pytest.raises(ValueError, match="not empty"):
        candidates.main()
