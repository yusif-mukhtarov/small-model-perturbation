import json

import pytest

from virtualcell.configuration import DatasetManifest

FILES = {
    "h1_training_cells": "train.h5ad",
    "validation_cells": "val.h5ad",
    "test_cells": "test.h5ad",
    "validation_targets": "val.csv",
    "test_targets": "test.csv",
    "gene_embeddings": "esm.pt",
    "kolf_profiles": "kolf.npz",
}


def write_manifest(directory, skip=()):
    for name in FILES.values():
        (directory / name).write_bytes(b"")
    (directory / "ext.h5ad").write_bytes(b"")
    (directory / "count.h5ad").write_bytes(b"")
    for name in skip:
        (directory / FILES[name]).unlink()
    manifest = dict(FILES)
    manifest["external_profiles"] = {
        "local_h5ads": ["ext.h5ad"],
        "count_h5ads": ["count.h5ad"],
    }
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def test_relative_entries_resolve_against_the_manifest_directory(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    loaded = DatasetManifest.load(write_manifest(data))
    assert loaded.h1_training_cells == (data / "train.h5ad").resolve()
    assert loaded.external_local_h5ads == ((data / "ext.h5ad").resolve(),)
    assert loaded.kolf_profiles == (data / "kolf.npz").resolve()
    assert loaded.target_column == "target_gene"


def test_every_missing_file_is_named(tmp_path):
    path = write_manifest(tmp_path, skip=("test_cells", "gene_embeddings"))
    with pytest.raises(FileNotFoundError) as error:
        DatasetManifest.load(path)
    assert "test_cells" in str(error.value)
    assert "gene_embeddings" in str(error.value)
