"""Bounded scene-aware frame sampling; output is timestamped multi-image SFT.

This representation does NOT claim native video temporal M-RoPE training.
"""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from .common import sha256, write_jsonl


def select_frames(candidates, max_frames):
    if max_frames < 1 or not candidates:
        raise ValueError("max_frames must be positive and candidates nonempty")
    n = len(candidates)
    if n <= max_frames:
        return list(range(n))
    # Half of budget reserves scene changes; half covers the whole duration.
    uniform = set(np.linspace(0, n - 1, max(1, max_frames // 2), dtype=int).tolist())
    ranked = sorted(range(n), key=lambda i: (-candidates[i][1], i))
    for index in ranked:
        if len(uniform) == max_frames:
            break
        uniform.add(index)
    return sorted(uniform)


def extract(video, output_dir, max_frames=12, scan_fps=2.0, max_candidates=7200):
    if not 0 < scan_fps <= 30 or max_frames < 1 or max_candidates < max_frames:
        raise ValueError("Invalid frame/scan budget")
    cap = cv2.VideoCapture(str(video))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or count <= 0:
            raise ValueError("Unreadable video or missing FPS/frame count")
        stride = max(1, round(fps / scan_fps), math.ceil(count / max_candidates))
        candidates, previous = [], None
        for frame_index in range(0, count, stride):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Decode failed at frame {frame_index}")
            small = cv2.resize(frame, (160, 90))
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            score = 0.0 if previous is None else float(cv2.compareHist(previous, hist, cv2.HISTCMP_BHATTACHARYYA))
            candidates.append((frame_index, score))
            previous = hist
        selected = []
        for index in select_frames(candidates, max_frames):
            frame_index, score = candidates[index]
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Second decode failed at {frame_index}")
            path = output_dir / f"frame_{frame_index:08d}.jpg"
            if not cv2.imwrite(str(path), frame):
                raise OSError(f"Cannot write {path}")
            selected.append({"path": str(path.resolve()), "timestamp_sec": frame_index / fps,
                             "frame_index": frame_index, "scene_score": score})
        return selected
    finally:
        cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video")
    p.add_argument("output")
    p.add_argument("--prompt", required=True)
    p.add_argument("--response", required=True, help="Human-verified annotation")
    p.add_argument("--max-frames", type=int, default=12)
    p.add_argument("--scan-fps", type=float, default=2)
    a = p.parse_args()
    frames = extract(a.video, Path(a.output).with_suffix(""), a.max_frames, a.scan_fps)
    digest = sha256(a.video)
    prompt = "\n".join(f"<image>[{f['timestamp_sec']:.3f}s]" for f in frames) + "\n" + a.prompt
    write_jsonl(a.output, [{"id": digest[:16], "source": "domain", "group_id": "video:" + digest,
                           "video_sha256": digest, "prompt": prompt, "response": a.response,
                           "images": [f["path"] for f in frames], "frames": frames,
                           "representation": "timestamped_multi_image"}])


if __name__ == "__main__":
    main()
