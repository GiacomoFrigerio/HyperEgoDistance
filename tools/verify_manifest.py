# Check that the repository files still match the version recorded in the source manifest.

from __future__ import annotations

import hashlib
import json
from manifest_files import ROOT, MANIFEST, release_files


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    recorded = {record["file"]: record["sha256"] for record in manifest["files"]}
    if len(recorded) != len(manifest["files"]):
        raise ValueError("The manifest contains duplicate paths")
    expected = release_files()
    errors = []
    for path in sorted(expected - recorded.keys()):
        errors.append(f"Not recorded: {path}")
    for path in sorted(recorded.keys() - expected):
        errors.append(f"Not in repository: {path}")
    for relative, digest in recorded.items():
        path = ROOT / relative
        if path.is_file():
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != digest:
                errors.append(f"Changed: {relative}")
    if errors:
        raise SystemExit("Manifest check failed:\n" + "\n".join(errors))
    print(f"Verified {len(recorded)} repository files against source_manifest.json")


if __name__ == "__main__":
    main()
