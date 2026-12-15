"""Explicit local model slots and verified artifact bytes."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import os


@dataclass(frozen=True)
class ModelArtifact:
    id: str
    filename: str
    sha256: str
    size: int


A17 = ModelArtifact("phase14-v100-a17", "A17.pt",
                    "6958998992886ce5164679937d7370ed639760e89a76c7608d9bbe35cc0a438e", 12200042)
B17 = ModelArtifact("phase14-v100-b17", "B17.pt",
                    "b0c90b50258ecc1a2103f1ff985835408862d2f8c9e020329eead85f681b8131", 13233372)
DINO = ModelArtifact("dinov2-vits14", "dinov2_vits14_pretrain.pth",
                     "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9", 88283115)
DINO_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
DINO_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"


class ModelUnavailableError(ValueError):
    pass


class ModelIntegrityError(ValueError):
    pass


@dataclass(frozen=True)
class ModelConfig:
    a17: Path | None = None
    b17: Path | None = None
    dino: Path | None = None

    @classmethod
    def from_directory(cls, root):
        if root is None:
            return cls()
        root = Path(root).expanduser().resolve()
        return cls(root / A17.filename, root / B17.filename, root / DINO.filename)

    @classmethod
    def from_environment(cls):
        return cls.from_directory(os.environ.get("ESR_MODEL_DIR"))


def verified_bytes(path, artifact):
    if path is None:
        raise ModelUnavailableError(f"Configure the trusted local {artifact.filename} checkpoint.")
    try:
        if not Path(path).is_file():
            raise OSError("Checkpoint file is unavailable")
        with Path(path).open("rb") as stream:
            data = stream.read(artifact.size + 1)
    except OSError as exc:
        raise ModelUnavailableError(f"The trusted local {artifact.filename} checkpoint is unavailable.") from exc
    if len(data) != artifact.size or sha256(data).hexdigest() != artifact.sha256:
        raise ModelIntegrityError(f"Size or SHA-256 verification failed for {artifact.filename}.")
    return data


def model_present(path, artifact):
    try:
        return path is not None and Path(path).is_file() and Path(path).stat().st_size == artifact.size
    except OSError:
        return False
