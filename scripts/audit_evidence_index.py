#!/usr/bin/env python3
"""Verify local report citations and artifact fingerprints."""

import argparse
import json
from pathlib import Path
import re
import sys

from datasets import sha256


EVIDENCE_KINDS = (
    "platform_measurement",
    "external_measurement",
    "numerical_check",
    "observation_reference",
)
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
SHA256 = re.compile(r"[0-9a-f]{64}")


def unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate JSON field: {key!r}")
        fields[key] = value
    return fields


def check_artifact(root: Path, entry) -> None:
    if not isinstance(entry, dict):
        raise ValueError("expected an object with path and sha256")
    path = entry.get("path")
    fingerprint = entry.get("sha256")
    if not isinstance(path, str) or not path.strip() or "\\" in path or ":" in path:
        raise ValueError("expected a relative file path with '/' separators")
    relative = Path(path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("path must stay within the archive root")
    if not isinstance(fingerprint, str) or not SHA256.fullmatch(fingerprint):
        raise ValueError("expected a lowercase SHA-256 fingerprint")

    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError("path resolves outside the archive root")
    if not candidate.is_file():
        raise ValueError(f"file not found: {path}")
    if sha256(candidate) != fingerprint:
        raise ValueError(f"SHA-256 mismatch: {path}")


def audit(index: Path, root: Path) -> tuple[int, int, list[str]]:
    document = json.loads(index.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    if not isinstance(document, dict) or type(document.get("version")) is not int or document["version"] != 1:
        raise ValueError("expected evidence index version 1")
    artifacts = document.get("artifacts")
    claims = document.get("claims")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("artifacts must be a nonempty object keyed by artifact ID")
    if not isinstance(claims, list) or not claims:
        raise ValueError("claims must be a nonempty list")

    errors = []
    for artifact_id, entry in artifacts.items():
        if not IDENTIFIER.fullmatch(artifact_id):
            errors.append(f"invalid artifact ID: {artifact_id!r}")
            continue
        try:
            check_artifact(root, entry)
        except (OSError, RuntimeError, ValueError) as exc:
            errors.append(f"artifact {artifact_id}: {exc}")

    claim_ids = set()
    for number, claim in enumerate(claims, start=1):
        claim_id = claim.get("id") if isinstance(claim, dict) else None
        if not isinstance(claim_id, str) or not IDENTIFIER.fullmatch(claim_id):
            errors.append(f"claim {number}: missing or invalid ID")
            continue
        if claim_id in claim_ids:
            errors.append(f"claim {claim_id}: duplicate ID")
        claim_ids.add(claim_id)
        if claim.get("kind") not in EVIDENCE_KINDS:
            errors.append(f"claim {claim_id}: unrecognized evidence kind")
        for field in ("producer", "statement", "limitations"):
            value = claim.get(field)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"claim {claim_id}: missing {field}")
        references = claim.get("artifact_ids")
        if not isinstance(references, list) or not references or not all(
            isinstance(reference, str) and IDENTIFIER.fullmatch(reference) for reference in references
        ):
            errors.append(f"claim {claim_id}: expected at least one valid artifact ID")
            continue
        for reference in references:
            if reference not in artifacts:
                errors.append(f"claim {claim_id}: unknown artifact ID {reference}")

    return len(claims), len(artifacts), errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path, help="version 1 evidence index in JSON format")
    parser.add_argument("--root", required=True, type=Path, help="directory containing the indexed artifacts")
    args = parser.parse_args()

    try:
        root = args.root.resolve()
        if not root.is_dir():
            raise ValueError("archive root must be an existing directory")
        claim_count, artifact_count, errors = audit(args.index, root)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Invalid evidence index: {exc}", file=sys.stderr)
        return 1
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1

    print(f"Verified references for {claim_count} claims and SHA-256 for {artifact_count} artifacts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
