"""Run the original TabPFN classifier locally as an optional baseline."""

import hashlib
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

TABPFN_LABEL = "TabPFN v1"
CHECKPOINT = "prior_diff_real_checkpoint_n_0_epoch_42.cpkt"
CHECKPOINT_URL = (
    "https://raw.githubusercontent.com/PriorLabs/TabPFN/v1.0.0/"
    f"tabpfn/models_diff/{CHECKPOINT}"
)
CHECKPOINT_SHA256 = "3c9aadaeddbf51462af8c0ee4b3ca3c697890f77e92318abbb0821b75261c392"


def _matches_checkpoint(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == CHECKPOINT_SHA256


def _checkpoint_root():
    root = Path(
        os.environ.get("TABPFN_V1_CACHE", Path.home() / ".cache" / "heart-tabpfn-v1")
    ).expanduser()
    checkpoint = root / "models_diff" / CHECKPOINT
    if checkpoint.is_file() and _matches_checkpoint(checkpoint):
        return root

    # The legacy package unpickles its weights, so check the official file first.
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=checkpoint.parent, delete=False) as temporary:
        download = Path(temporary.name)
    try:
        with urlopen(CHECKPOINT_URL, timeout=60) as source, download.open("wb") as out:
            shutil.copyfileobj(source, out)
        if not _matches_checkpoint(download):
            raise RuntimeError("The official TabPFN checkpoint did not match its SHA-256.")
        download.replace(checkpoint)
    finally:
        download.unlink(missing_ok=True)
    return root


def make_tabpfn(seed):
    from tabpfn import TabPFNClassifier

    return TabPFNClassifier(
        device="cpu",
        base_path=_checkpoint_root(),
        N_ensemble_configurations=4,
        seed=seed,
    )
