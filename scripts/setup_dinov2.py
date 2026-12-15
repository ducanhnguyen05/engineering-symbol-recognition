"""Opt-in download from Meta; normal inference runs offline."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from engineering_symbol_recognition.models import DINO, DINO_URL, verified_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Local model directory")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    target = args.directory / DINO.filename
    if target.exists():
        verified_bytes(target, DINO)
        print(f"Already verified {target.name}")
        return

    temporary = None
    try:
        with NamedTemporaryFile(dir=args.directory, prefix=".dinov2-", delete=False) as file:
            temporary = Path(file.name)
            with urlopen(DINO_URL, timeout=30) as response:
                digest = sha256()
                count = 0
                while chunk := response.read(1024 * 1024):
                    count += len(chunk)
                    if count > DINO.size:
                        raise ValueError("Publisher file exceeds the expected checkpoint size.")
                    digest.update(chunk)
                    file.write(chunk)
        if count != DINO.size or digest.hexdigest() != DINO.sha256:
            raise ValueError("Publisher checkpoint did not match the recorded SHA-256.")
        temporary.replace(target)
        print(f"Verified {target.name}")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
