"""Download the trained checkpoints from the GitHub release into models/ and verify them.

    python scripts/download_weights.py
"""

import hashlib
import sys
import urllib.request

from brain_mri_seg.config import resolve_path

RELEASE_URL = "https://github.com/uruthia/BrainRMI-Segmentation/releases/download/v1.0"
# sha256 of every released file
WEIGHTS = {
    "unet_resnet34.pth": "c2e80d27f3ec1cc2eb523c2d9a7e559cf384e805781065de24a5b69696ebb4b5",
    "unet_efficientnet_b2.pth": "9452310bfa14c30d4efe519b14996003a1f5514d945c6667e1bbc849de124a57",
}


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    models_dir = resolve_path("models")
    for name, expected in WEIGHTS.items():
        path = models_dir / name
        if not path.is_file():
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(f"{RELEASE_URL}/{name}", path)
        if expected is not None and sha256(path) != expected:
            path.unlink()
            sys.exit(f"{name}: checksum mismatch, file removed. Download it again.")
        print(f"{name}: OK")


if __name__ == "__main__":
    main()
