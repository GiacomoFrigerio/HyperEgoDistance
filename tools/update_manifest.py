# Record the SHA-256 hash of every release file.

import hashlib
import json

from manifest_files import ROOT, MANIFEST, release_files


def main():
    files = [{"file": name, "sha256": hashlib.sha256((ROOT / name).read_bytes()).hexdigest()}
             for name in sorted(release_files())]
    MANIFEST.write_bytes((json.dumps({"files": files}, indent=2) + "\n").encode())
    print(f"Recorded {len(files)} release files")


if __name__ == "__main__":
    main()
