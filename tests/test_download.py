import io
import tarfile

import pytest

from dialog_act import download
from dialog_act.data import SPLITS


def make_archive(path, members):
    with tarfile.open(path, "w:gz") as tar:
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))


@pytest.fixture
def archive(tmp_path, monkeypatch):
    """A corpus archive that also holds members which must not be extracted."""
    root = "Switchboard-Corpus-abc"
    members = {
        f"{root}/swda_data/train/b.txt": b"A|second|sd\n",
        f"{root}/swda_data/train/a.txt": b"A|first|sd\n",
        f"{root}/swda_data/val/c.txt": b"B|third|b\n",
        f"{root}/swda_data/test/d.txt": b"B|fourth|b\n",
        f"{root}/swda_data/train_set.txt": b"combined file\n",
        f"{root}/swda_data/metadata/labels.txt": b"other folder\n",
        f"{root}/swda_data/train/../../../escape.txt": b"path traversal\n",
        f"{root}/swda_data/train/nested/e.txt": b"nested\n",
        "/swda_data/train/absolute.txt": b"absolute path\n",
        f"{root}/README.md": b"readme\n",
    }
    path = tmp_path / "corpus.tar.gz"
    make_archive(path, members)
    digests = {
        "train": download.hashlib.sha256(b"A|first|sd\nA|second|sd\n").hexdigest(),
        "val": download.hashlib.sha256(b"B|third|b\n").hexdigest(),
        "test": download.hashlib.sha256(b"B|fourth|b\n").hexdigest(),
    }
    monkeypatch.setattr(download, "SWDA_SHA256", digests)
    return path


def test_extract_swda_writes_only_the_split_folders(archive, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    download.extract_swda(archive, data_dir)

    written = sorted(str(p.relative_to(data_dir)) for p in data_dir.rglob("*") if p.is_file())
    assert written == ["swda/test/d.txt", "swda/train/a.txt", "swda/train/b.txt", "swda/val/c.txt"]
    assert not (tmp_path / "escape.txt").exists()
    assert download.swda_is_complete(data_dir)


def test_extract_swda_replaces_an_earlier_download(archive, tmp_path):
    data_dir = tmp_path / "data"
    (data_dir / "swda" / "train").mkdir(parents=True)
    (data_dir / "swda" / "train" / "stale.txt").write_text("A|old|sd\n")
    assert not download.swda_is_complete(data_dir)

    download.extract_swda(archive, data_dir)
    assert sorted(p.name for p in (data_dir / "swda" / "train").iterdir()) == ["a.txt", "b.txt"]


def test_extract_swda_rejects_changed_content(archive, tmp_path, monkeypatch):
    monkeypatch.setitem(download.SWDA_SHA256, "val", "0" * 64)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    with pytest.raises(ValueError, match="val split"):
        download.extract_swda(archive, data_dir)
    assert list(data_dir.iterdir()) == []  # nothing is left behind


def test_split_digest_follows_file_name_order(tmp_path):
    (tmp_path / "2.txt").write_bytes(b"two")
    (tmp_path / "1.txt").write_bytes(b"one")
    (tmp_path / "notes.md").write_bytes(b"ignored")
    assert download.split_sha256(tmp_path) == download.hashlib.sha256(b"onetwo").hexdigest()


def test_pinned_digests_cover_every_split():
    assert set(download.SWDA_SHA256) == set(SPLITS)
    assert all(len(digest) == 64 for digest in download.SWDA_SHA256.values())
    assert len(download.GLOVE_SHA256) == len(download.GLOVE_ZIP_SHA256) == 64
