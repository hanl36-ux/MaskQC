"""Explicit download and verification of a pinned, non-executable checkpoint."""
from hashlib import file_digest
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MODEL = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
SHA256 = {
    "config.json": "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
    "model.safetensors": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
}


def directory():
    default = Path(__file__).resolve().parent / "weights"
    return Path(os.environ.get("MASKQC_DINOV2_DIR", default)).expanduser().resolve()


def verified(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest() == digest


def download():
    """Only invoked by the explicit setup command. Never part of inference."""
    folder = directory()
    folder.mkdir(exist_ok=True, parents=True)
    for name, digest in SHA256.items():
        target = folder / name
        if not verified(target, digest):
            if target.exists():
                raise FileExistsError(f"Checksum mismatch for {target}. Choose a new MASKQC_DINOV2_DIR.")
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
            with NamedTemporaryFile(dir=folder, delete=False) as tmp:
                path = Path(tmp.name)
            try:
                with urlopen(url, timeout=120) as src, path.open("wb") as dest:
                    shutil.copyfileobj(src, dest)
                if not verified(path, digest):
                    raise ValueError(f"SHA-256 mismatch for {name}")
                path.replace(target)
            finally:
                path.unlink(missing_ok=True)
        print(f"Verified {target}")


if __name__ == "__main__":
    download()
