import json
import sys

import cv2
import numpy as np
import pytest
from PIL import Image

from data_pipeline.build_dpo_pairs import build_pairs
from data_pipeline.clean_image_text import clean
from data_pipeline.common import processor_messages, sharegpt
from data_pipeline.mix_dataset import grouped_split, mix
from data_pipeline.process_video import extract, select_frames
from eval.eval_summary import evaluate, score, wilson
from scripts.record_run import run
from scripts.export_model import prepare_export


def record(i, **kwargs):
    row = {"id": str(i), "group_id": str(i), "source": "domain", "prompt": f"question {i}", "response": "42", "images": [], "token_count": 10}
    return dict(row, **kwargs)


def test_split_groups_and_independence():
    rows = [record(i) for i in range(12)]
    rows[1]["group_id"] = rows[0]["group_id"]
    rows[2]["asset_sha256"] = "shared"
    rows[1]["asset_sha256"] = "shared"
    result = grouped_split(rows, 2, 2)
    partitions = [{r["id"] for r in split} for split in result.values()]
    assert sum(map(len, partitions)) == len(rows)
    assert any({"0", "1", "2"} <= ids for ids in partitions)
    assert all(not a & b for i, a in enumerate(partitions) for b in partitions[i + 1:])
    assert result == grouped_split(rows, 2, 2)


def test_split_rejects_too_few_groups():
    with pytest.raises(ValueError, match="Too few"):
        grouped_split([record(i, group_id="same") for i in range(20)], 2, 2)


def test_split_joins_copied_assets_even_if_ids_differ(tmp_path):
    original, copy = tmp_path / "first.png", tmp_path / "renamed.png"
    Image.new("RGB", (10, 10), "red").save(original)
    copy.write_bytes(original.read_bytes())
    rows = [record(i) for i in range(10)]
    rows[0]["images"] = [str(original)]
    rows[1]["images"] = [str(copy)]
    result = grouped_split(rows, 2, 2)
    assert any({"0", "1"} <= {r["id"] for r in values} for values in result.values())


def test_token_mix_and_actual_counts():
    rows = [record(1, source="domain", token_count=10), record(2, source="general", token_count=5), record(3, source="text", token_count=5)]
    values, summary = mix(rows, {"domain": .6, "general": .2, "text": .2}, 100)
    assert summary["actual_ratios"] == {"domain": .6, "general": .2, "text": .2}
    assert len(values) == 14
    assert summary["replacement_sampling"]
    del rows[0]["token_count"]
    with pytest.raises(ValueError, match="measured"):
        mix(rows, {"domain": 1.0}, 100)


def test_clean_keeps_distinct_qa_and_logs_rejections(tmp_path):
    image = tmp_path / "noise.png"
    Image.fromarray(np.random.default_rng(1).integers(0, 256, (100, 100, 3), dtype=np.uint8)).save(image)
    black = tmp_path / "black.png"
    Image.new("RGB", (100, 100)).save(black)
    rows = [record(1, images=[str(image)]), record(2, images=[str(image)]),
            record(3, images=[str(image)], prompt="question 1"), record(4, images=[str(black)])]
    accepted, audit = clean(rows)
    assert len(accepted) == 2
    assert accepted[0]["dedup_group"] == accepted[1]["dedup_group"]
    assert [r["reason"] for r in audit[2:]] == ["duplicate_image_question", "below_blur_threshold"]


def test_dpo_requires_review_and_excludes_heldout():
    base = record(1, chosen="42", rejected="15", review_status="pending", reviewer="human", evidence="visible cell")
    assert build_pairs([base])[0] == []
    base["review_status"] = "approved"
    pairs, _ = build_pairs([base])
    assert pairs[0]["chosen"]["value"] == "42"
    assert len(pairs[0]["conversations"]) == 1
    assert build_pairs([base], {"1"})[0] == []


def test_sharegpt_image_placeholders():
    with pytest.raises(ValueError, match="placeholder"):
        sharegpt(record(1, prompt="<image>bad"))


def test_processor_messages_preserve_frame_timestamp_order():
    row = record(1, prompt="Before <image>[00:01] middle <image>[00:07] after", images=["frame1.png", "frame2.png"])
    content = processor_messages(row)[0]["content"]
    assert [v["type"] for v in content] == ["text", "image", "text", "image", "text"]
    assert content[2]["text"] == "[00:01] middle "
    assert content[4]["text"] == "[00:07] after"
    assert len(processor_messages(row, include_response=True)) == 2


def test_gsm8k_scores_final_value_without_changing_training_rationale():
    rationale = "There are 6 groups of 7, giving 42.\n#### 42"
    assert score("42", rationale, "gsm8k_final")
    assert score("The answer is 42.", rationale, "gsm8k_final")
    assert score("Calculation done. \\boxed{42}", rationale, "gsm8k_final")
    assert not score("I saw 42 and then 43", rationale, "gsm8k_final")
    assert not score("43", rationale, "gsm8k_final")
    assert not score("", rationale, "gsm8k_final")


def test_export_records_correct_base_and_arbitrary_adapter(tmp_path):
    base, adapter = tmp_path / "sft_merged", tmp_path / "dpo_adapter"
    base.mkdir()
    adapter.mkdir()
    (base / "config.json").write_text("{}")
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": str(base)}))
    config, inputs = prepare_export(base, adapter, tmp_path / "dpo_merged")
    assert config["model_name_or_path"] == str(base.resolve())
    assert config["adapter_name_or_path"] == str(adapter.resolve())
    assert len(inputs) == 2
    wrong = tmp_path / "stage1"
    wrong.mkdir()
    (wrong / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="different base"):
        prepare_export(wrong, adapter, tmp_path / "wrong_export")


def test_frame_selection_retains_change_with_budget():
    selected = select_frames([(i, 1.0 if i == 7 else .01) for i in range(20)], 4)
    assert len(selected) == 4 and 7 in selected and 0 in selected and 19 in selected


def test_video_extract_real_decode(tmp_path):
    video = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    assert writer.isOpened(), "Test requires MJPG video writer"
    for i in range(30):
        writer.write(np.full((64, 64, 3), (0, 0, 255) if i >= 15 else (255, 0, 0), dtype=np.uint8))
    writer.release()
    frames = extract(video, tmp_path / "frames", max_frames=4, scan_fps=5)
    assert len(frames) == 4
    assert [r["timestamp_sec"] for r in frames] == sorted(r["timestamp_sec"] for r in frames)
    assert any(r["scene_score"] > .9 for r in frames)


def test_metrics_no_silent_dropped_predictions():
    gold = [record(1), record(2)]
    predictions = [{"id": "1", "prediction": "42"}, {"id": "2", "prediction": "", "error": "OOM"}]
    result = evaluate(gold, predictions)
    assert result["slices"]["all"]["accuracy"] == .5
    with pytest.raises(ValueError, match="exactly"):
        evaluate(gold, predictions[:1])
    assert score("104", "100", "chart_relaxed")
    assert not score("106", "100", "chart_relaxed")
    assert not score("0.01", "0", "chart_relaxed")
    low, high = wilson(5, 10)
    assert .23 < low < .24 and .76 < high < .77


def test_recorder_preserves_failed_command(tmp_path):
    code = run([sys.executable, "-c", "print('deliberate failure'); raise SystemExit(7)"], "recorder-test", tmp_path)
    assert code == 7
    manifest = json.loads(next(tmp_path.glob("*/manifest.json")).read_text())
    assert manifest["status"] == "failed" and manifest["exit_code"] == 7
    assert "deliberate failure" in next(tmp_path.glob("*/output.log")).read_text()
