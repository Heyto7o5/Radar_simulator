import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_evidence_index.py"


@pytest.fixture
def archive(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    result = root / "结果.json"
    result.write_text('{"count": 3}', encoding="utf-8")
    index = {
        "version": 1,
        "artifacts": {"score": {"path": result.name, "sha256": hashlib.sha256(result.read_bytes()).hexdigest()}},
        "claims": [
            {
                "id": "held-out-score",
                "kind": "external_measurement",
                "producer": "Example program version 1",
                "statement": "A score was recorded for the held-out group.",
                "limitations": "Applies to the three archived samples.",
                "artifact_ids": ["score"],
            }
        ],
    }
    return root, result, index


def run_audit(root, index):
    index_path = root.parent / "evidence-index.json"
    index_path.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(index_path), "--root", str(root)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_audit_accepts_intact_archive(archive):
    root, _, index = archive
    result = run_audit(root, index)
    assert result.returncode == 0
    assert "1 claims and SHA-256 for 1 artifacts" in result.stdout


@pytest.mark.parametrize("change, message", [("modify", "SHA-256 mismatch"), ("remove", "file not found")])
def test_audit_reports_damaged_artifact(archive, change, message):
    root, artifact, index = archive
    if change == "modify":
        artifact.write_text("{}", encoding="utf-8")
    else:
        artifact.unlink()

    result = run_audit(root, index)
    assert result.returncode == 1
    assert f"artifact score: {message}" in result.stderr


def test_audit_reports_missing_claim_metadata_and_reference(archive):
    root, _, index = archive
    claim = index["claims"][0]
    claim.update({"kind": "unclassified", "producer": "", "artifact_ids": ["unknown"]})
    result = run_audit(root, index)
    assert result.returncode == 1
    assert "claim held-out-score: unrecognized evidence kind" in result.stderr
    assert "claim held-out-score: missing producer" in result.stderr
    assert "claim held-out-score: unknown artifact ID unknown" in result.stderr


def test_audit_rejects_artifacts_outside_the_archive(archive):
    root, artifact, index = archive
    outside = artifact.rename(root.parent / artifact.name)
    alias = root / "alias.json"
    alias.symlink_to(outside)
    index["artifacts"]["score"]["path"] = alias.name
    result = run_audit(root, index)
    assert result.returncode == 1
    assert "artifact score: path resolves outside the archive root" in result.stderr
