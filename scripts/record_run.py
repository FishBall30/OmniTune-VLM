"""Run a real command, preserve its exit code, log, source and environment hashes."""
import argparse
import datetime as dt
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

from data_pipeline.common import sha256, write_json


def capture(command):
    try:
        result = subprocess.run(command, text=True, encoding="utf-8", errors="replace", capture_output=True, timeout=20)
        return {"exit_code": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}


def environment_packages():
    """Resolve metadata through this interpreter, without publishing installation paths.

    system-site-packages can expose several distributions for the same package.
    Enumeration order must not let a later system copy overwrite the distribution
    selected by importlib.metadata.distribution(name).
    """
    visible = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if name:
            normalized = re.sub(r"[-_.]+", "-", name).lower()
            visible.setdefault(normalized, []).append({"name": name, "version": distribution.version})
    packages, errors = {}, {}
    for normalized in sorted(visible):
        try:
            selected = importlib.metadata.distribution(normalized)
        except importlib.metadata.PackageNotFoundError:
            # A distribution disappearing during capture is not a license to guess.
            errors[normalized] = "PackageNotFoundError"
            continue
        name = selected.metadata.get("Name") or normalized
        packages[name] = selected.version
    return {
        "packages": packages,
        "duplicate_distributions": {name: candidates for name, candidates in sorted(visible.items())
                                    if len(candidates) > 1},
        "package_resolution_errors": errors,
        "package_resolution_scope": (
            "importlib.metadata.distribution(name) in the recorder interpreter. "
            "Duplicate entries are visible metadata candidates, not active imports. "
            "This does not attest imported module versions or a different command interpreter."
        ),
    }


def run(command, label, evidence_dir="experiments/runs", inputs=(), timeout=None):
    if not command:
        raise ValueError("Missing command")
    stamp = dt.datetime.now(dt.timezone.utc)
    run_id = stamp.strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    directory = Path(evidence_dir) / run_id
    directory.mkdir(parents=True, exist_ok=False)
    sources = {str(p): sha256(p) for pattern in ("*.py", "*.yaml", "*.json", "*.sh")
               for root in ("data_pipeline", "scripts", "configs", "eval", "tests", "exercises")
               for p in Path(root).rglob(pattern) if "__pycache__" not in str(p)}
    meta = {"run_id": run_id, "label": label, "status": "running", "started_utc": stamp.isoformat(),
            "command": command, "python": sys.version, "platform": platform.platform(),
            "git_head": capture(["git", "rev-parse", "HEAD"]),
            "git_status": capture(["git", "status", "--porcelain"]), "source_sha256": sources,
            "input_sha256": {str(p): sha256(p) for p in inputs},
            **environment_packages(),
            "gpu": capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"])}
    write_json(directory / "manifest.json", meta)
    start = time.monotonic()
    code = 1
    try:
        with (directory / "output.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace", timeout=timeout)
            code = result.returncode
        meta["status"] = "passed" if code == 0 else "failed"
    except subprocess.TimeoutExpired:
        meta["status"] = "timeout"
        code = 124
    except OSError as exc:
        meta.update(status="failed_to_start", error=str(exc))
    finally:
        meta.update(exit_code=code, elapsed_seconds=time.monotonic() - start,
                    finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        if (directory / "output.log").exists():
            meta["output_sha256"] = sha256(directory / "output.log")
        write_json(directory / "manifest.json", meta)
    print(json.dumps({"run": str(directory), "status": meta["status"], "exit_code": code}))
    return code


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", required=True)
    p.add_argument("--input", action="append", default=[])
    p.add_argument("--timeout", type=float)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    raise SystemExit(run(command, a.label, inputs=a.input, timeout=a.timeout))


if __name__ == "__main__":
    main()
