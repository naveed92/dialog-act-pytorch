"""Download the Switchboard Dialog Act Corpus and the GloVe word vectors.

Neither is part of this repository. The corpus comes from a pinned commit of
https://github.com/NathanDuran/Switchboard-Corpus and the word vectors from the Stanford NLP
mirror on Hugging Face. Both are checked against known SHA-256 digests::

    python -m dialog_act.download              # corpus (23 MB) and GloVe 6B (862 MB), into ./data
    python -m dialog_act.download --only swda  # corpus only
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from dialog_act.data import GLOVE_DIR, GLOVE_FILE, SPLITS, SWDA_DIR

logger = logging.getLogger(__name__)

SWDA_COMMIT = "2aec5da98f15808d578c83328b871907b9d31f05"
SWDA_URL = f"https://codeload.github.com/NathanDuran/Switchboard-Corpus/tar.gz/{SWDA_COMMIT}"
# GitHub does not promise that the bytes of a generated archive stay the same, so the digests
# are taken over the content: the files of a split, concatenated in the order of their names.
SWDA_SHA256 = {
    "train": "5035ddec84bfcee909176f7de59b08845830e25ae7781de634138d81884a1588",
    "val": "51be26976ad5aa76c01dcdcd85d9ecab216f88b019f5b7cca6afc07dd4879354",
    "test": "e60b4c3ba9ab6443f825aefd1561447e2237b572c761fadff758d04b16bf3dce",
}
_SWDA_MEMBER = re.compile(r"^[^/]+/swda_data/(train|val|test)/([A-Za-z0-9_.-]+\.txt)$")

GLOVE_URL = "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip"
GLOVE_ZIP_SHA256 = "6471382cdd837544bf3ac72497a38715e845897d265b2b424b4761832009c837"
GLOVE_SHA256 = (
    "a12599d41e3589c7160be27fffe5b0080eccd0f0c75f46666c59f90188093c40"  # of glove.6B.300d.txt, the only file kept
)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_sha256(split_dir):
    """Digest of the ``.txt`` files of a split directory, concatenated in the order of their names."""
    digest = hashlib.sha256()
    for path in sorted(Path(split_dir).glob("*.txt"), key=lambda p: p.name):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _fetch(url, target):
    """Download ``url`` to ``target`` through a ``.part`` file."""
    logger.info("Downloading %s", url)
    partial = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "dialog-act-download"})
    with urllib.request.urlopen(request, timeout=60) as response, open(partial, "wb") as out:
        for chunk in iter(lambda: response.read(1 << 20), b""):
            out.write(chunk)
    os.replace(partial, target)


def swda_is_complete(data_dir="data"):
    root = Path(data_dir) / SWDA_DIR
    return all(split_sha256(root / split) == SWDA_SHA256[split] for split in SPLITS)


def extract_swda(archive, data_dir="data"):
    """Unpack the three split folders of the corpus archive into ``<data_dir>/swda/``.

    Only members named ``<root>/swda_data/<split>/<name>.txt`` are written, each to a path
    built from its split and file name, so nothing in the archive can choose where it lands.
    Raises ``ValueError`` if a split does not match its digest.
    """
    root = Path(data_dir) / SWDA_DIR
    with tempfile.TemporaryDirectory(dir=Path(data_dir)) as tmp:
        staging = Path(tmp)
        for split in SPLITS:
            (staging / split).mkdir()
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                match = _SWDA_MEMBER.match(member.name)
                if not match or not member.isfile():
                    continue
                split, name = match.groups()
                with tar.extractfile(member) as source:
                    (staging / split / name).write_bytes(source.read())

        for split in SPLITS:
            actual = split_sha256(staging / split)
            if actual != SWDA_SHA256[split]:
                raise ValueError(
                    f"Checksum mismatch for the {split} split: expected {SWDA_SHA256[split]}, got {actual}"
                )

        root.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            target = root / split
            if target.exists():
                for old in target.glob("*.txt"):
                    old.unlink()
                target.rmdir()
            os.replace(staging / split, target)


def download_swda(data_dir="data", force=False):
    """Fetch the corpus into ``<data_dir>/swda/{train,val,test}/``, one file per dialogue."""
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    if not force and swda_is_complete(data_dir):
        logger.info("%s is up to date", Path(data_dir) / SWDA_DIR)
        return
    archive = Path(data_dir) / "swda.tar.gz"
    _fetch(SWDA_URL, archive)
    try:
        extract_swda(archive, data_dir)
    finally:
        archive.unlink()
    logger.info("Saved %s", Path(data_dir) / SWDA_DIR)


def download_glove(data_dir="data", force=False):
    """Fetch ``glove.6B.zip`` and keep ``glove.6B.300d.txt`` in ``<data_dir>/glove/``."""
    target_dir = Path(data_dir) / GLOVE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / GLOVE_FILE
    if target.exists() and not force and sha256_of(target) == GLOVE_SHA256:
        logger.info("%s is up to date", target)
        return

    archive = target_dir / "glove.6B.zip"
    _fetch(GLOVE_URL, archive)
    try:
        actual = sha256_of(archive)
        if actual != GLOVE_ZIP_SHA256:
            raise ValueError(f"Checksum mismatch for {GLOVE_URL}: expected {GLOVE_ZIP_SHA256}, got {actual}")
        partial = target.with_name(target.name + ".part")
        with zipfile.ZipFile(archive) as zf, zf.open(GLOVE_FILE) as source, open(partial, "wb") as out:
            for chunk in iter(lambda: source.read(1 << 20), b""):
                out.write(chunk)
    finally:
        archive.unlink()

    actual = sha256_of(partial)
    if actual != GLOVE_SHA256:
        partial.unlink()
        raise ValueError(f"Checksum mismatch for {GLOVE_FILE}: expected {GLOVE_SHA256}, got {actual}")
    os.replace(partial, target)
    logger.info("Saved %s", target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=("swda", "glove"), help="download only the corpus or only the word vectors")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--force", action="store_true", help="download even if the files are present")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.only != "glove":
        download_swda(args.data_dir, args.force)
    if args.only != "swda":
        download_glove(args.data_dir, args.force)


if __name__ == "__main__":
    main()
