# Enumerate release files consistently for manifest creation and verification.

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "source_manifest.json"
OMIT = {"__pycache__", "outputs", "RealWorld_results", "venv", "build", "dist"}
HIDDEN = {".gitignore", ".gitattributes", ".github/workflows/tests.yml"}


def release_files():
    files = set()
    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if path == MANIFEST or path.suffix in {".pyc", ".pyo"} or OMIT.intersection(rel.parts):
            continue
        if rel.as_posix() not in HIDDEN and any(p.startswith(".") for p in rel.parts):
            continue
        if path.is_file():
            files.add(rel.as_posix())
    return files
