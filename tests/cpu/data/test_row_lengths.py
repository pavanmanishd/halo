"""``rows_hold_one_length``: the row-shape fact the checkpointing plan admits an unpacked corpus on."""

import pytest
from datasets import Dataset, IterableDataset, concatenate_datasets

from halo.data.row_lengths import rows_hold_one_length


def _token_rows(*lengths: int) -> Dataset:
    return Dataset.from_dict({"input_ids": [list(range(length)) for length in lengths]})


def test_rows_of_one_length_hold_it_across_every_chunk_of_the_column():
    """A concatenated corpus reads as several chunks; the check spans them."""
    split = concatenate_datasets([_token_rows(4, 4), _token_rows(4)])
    assert len(split.data.column("input_ids").chunks) > 1
    assert rows_hold_one_length(split)


def test_one_row_off_the_length_refuses_it():
    assert not rows_hold_one_length(_token_rows(4, 4, 5))


def test_a_corpus_tokenized_as_it_is_collated_holds_no_length():
    """A raw chat corpus states no ``input_ids`` yet, so nothing here can certify the micro-batch size."""
    rows = Dataset.from_dict({"prompt": [[{"role": "user", "content": "hi"}]] * 3})
    assert not rows_hold_one_length(rows)


def test_an_empty_column_and_a_streaming_corpus_hold_no_length():
    assert not rows_hold_one_length(Dataset.from_dict({"input_ids": []}))
    assert not rows_hold_one_length(IterableDataset.from_generator(lambda: iter([{"input_ids": [1, 2]}])))


def test_a_null_row_holds_no_length():
    rows = Dataset.from_dict({"input_ids": [list(range(4)), None]})
    assert not rows_hold_one_length(rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
