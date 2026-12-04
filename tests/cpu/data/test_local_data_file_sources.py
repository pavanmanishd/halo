"""A local path classified as a data file loads, the form the rejection-sampling scripts emit; a
``load_from_disk``-only route reads just ``save_to_disk`` directories."""

import json
import time
import traceback

import pytest
from datasets import Dataset
from datasets.exceptions import DatasetGenerationError

from halo.data.sources import loading
from halo.data.sources.loading import load_dataset_from_source, load_datasets
from halo.data.sources.paths import parse_dataset_source

ROWS = [{"prompt": "a", "label": 0}, {"prompt": "b", "label": 1}, {"prompt": "c", "label": 2}]
CAST_ERROR = "Couldn't cast array of type struct<role: string, content: string, thinking: string>"


def test_jsonl_file_loads_the_rows_it_contains(tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in ROWS))

    assert parse_dataset_source(str(path))[0] == "local"
    loaded = load_dataset_from_source(str(path))

    train = loaded["train"] if not isinstance(loaded, Dataset) else loaded
    assert len(train) == len(ROWS), f"expected {len(ROWS)} rows, got {len(train)}"
    assert train["prompt"] == ["a", "b", "c"]


@pytest.mark.parametrize("suffix", [".json", ".parquet", ".csv"])
def test_every_advertised_file_extension_loads(tmp_path, suffix):
    """Each extension `parse_dataset_source` accepts needs a builder, or the claim is false."""
    path = tmp_path / f"samples{suffix}"
    dataset = Dataset.from_list(ROWS)
    if suffix == ".json":
        path.write_text(json.dumps(ROWS))
    elif suffix == ".parquet":
        dataset.to_parquet(str(path))
    else:
        dataset.to_csv(str(path))

    loaded = load_dataset_from_source(str(path))
    train = loaded["train"] if not isinstance(loaded, Dataset) else loaded
    assert len(train) == len(ROWS)


def test_saved_directory_still_loads_through_load_from_disk(tmp_path):
    """The file branch must not capture the directory form it shares a source type with."""
    directory = tmp_path / "saved"
    Dataset.from_list(ROWS).save_to_disk(str(directory))

    loaded = load_dataset_from_source(str(directory))
    assert len(loaded) == len(ROWS)


def test_a_missing_data_file_raises_a_named_error(tmp_path):
    """Fail loud and say which forms are legal: a silent empty dataset trains on nothing."""
    with pytest.raises(FileNotFoundError, match="save_to_disk"):
        load_dataset_from_source(str(tmp_path / "absent.jsonl"))


def test_a_parquet_file_is_read_without_a_cache_copy(tmp_path):
    """The whole bake reads the file once, so the rows must come straight from it and keep its order."""
    rows = [{"text": f"doc {index}"} for index in range(5)]
    path = tmp_path / "rows.parquet"
    Dataset.from_list(rows).to_parquet(str(path))

    train = load_dataset_from_source(str(path))["train"]

    assert train["text"] == [row["text"] for row in rows]
    assert train.split == "train"
    assert train.cache_files == [], "a direct read writes no datasets cache file to read back"


def test_editing_a_parquet_file_at_the_same_path_re_keys_it(tmp_path):
    """The fingerprint stands in for the rows, so the maps keyed on it must not survive an edit."""
    path = tmp_path / "rows.parquet"
    Dataset.from_list([{"text": "before"}]).to_parquet(str(path))
    before = load_dataset_from_source(str(path))["train"]

    time.sleep(0.01)
    Dataset.from_list([{"text": "after"}]).to_parquet(str(path))
    after = load_dataset_from_source(str(path))["train"]

    assert after["text"] == ["after"]
    assert after._fingerprint != before._fingerprint


def test_a_parquet_glob_still_reads_every_matched_file(tmp_path):
    """A glob names several files, which only ``load_dataset`` expands; it must not take the single-file read."""
    for index in range(2):
        Dataset.from_list([{"text": str(index)}]).to_parquet(str(tmp_path / f"part-{index}.parquet"))

    train = load_dataset_from_source(str(tmp_path / "*.parquet"))["train"]

    assert sorted(train["text"]) == ["0", "1"]


def test_a_failed_data_file_load_shows_the_error_datasets_chained(tmp_path, monkeypatch):
    """``datasets`` raises ``DatasetGenerationError`` over the error that names the problem, here a message key first
    seen after the loader's first chunk; without it the traceback only says the generation failed."""

    def late_key_load(*args, **kwargs):
        try:
            raise TypeError(CAST_ERROR)
        except TypeError as cast:
            raise DatasetGenerationError("An error occurred while generating the dataset") from cast

    monkeypatch.setattr(loading, "load_dataset", late_key_load)
    path = tmp_path / "late-key.jsonl"
    path.write_text(json.dumps(ROWS[0]))

    with pytest.raises(DatasetGenerationError) as raised:
        load_datasets(str(path), None, None, conversation_field="prompt", template_columns={})
    assert CAST_ERROR in "".join(traceback.format_exception(raised.value))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
