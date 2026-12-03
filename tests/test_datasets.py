import hashlib

import numpy as np

from virtualcell.datasets import DatasetDownloader


def test_kolf_hash_covers_the_arrays_not_the_compression(tmp_path):
    arrays = {
        "panel": np.asarray(["g1", "g2"]),
        "genes": np.asarray(["A"]),
        "E": np.ones((1, 2), np.float32),
        "mask": np.ones(1, np.float32),
    }
    compressed, plain = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez_compressed(compressed, **arrays, source_url=np.array("x"))
    np.savez(plain, **arrays, source_url=np.array("y"))
    downloader = DatasetDownloader(tmp_path)
    assert downloader._kolf_content_sha256(compressed) == downloader._kolf_content_sha256(plain)
    arrays["E"][0, 0] = 2.0
    np.savez_compressed(compressed, **arrays)
    assert downloader._kolf_content_sha256(compressed) != downloader._kolf_content_sha256(plain)


def test_registry_records_the_kolf_hash(tmp_path):
    record = DatasetDownloader(tmp_path).kolf_rows
    assert record["members"] == ["panel.npy", "genes.npy", "E.npy", "mask.npy"]
    assert len(record["content_sha256"]) == len(hashlib.sha256().hexdigest())
