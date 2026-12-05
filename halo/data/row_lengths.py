"""The token count a run's rows hold: whether every one of them is the same, the property an unpadded collator needs for
every micro-batch to carry one token count."""

import pyarrow as pa
import pyarrow.compute as pc


def rows_hold_one_length(dataset) -> bool:
    """Whether every row of ``dataset`` holds the same token count, so an unpacked collator's micro-batch carries
    ``rows × length`` tokens whatever the sampler draws. False for a corpus with no ``input_ids`` yet (tokenized as it
    is collated) and for a streaming one, which holds no column to read."""
    lengths = _row_token_counts(dataset)
    if lengths is None or not len(lengths) or lengths.null_count:
        return False
    bounds = pc.min_max(lengths).as_py()
    return bounds["min"] == bounds["max"]


def _row_token_counts(dataset) -> pa.Array | None:
    """Every row's ``input_ids`` length, off the column's offsets, so no token is materialized; None where the dataset
    holds no token column at all, and where that column is no list (an empty corpus stores a null one)."""
    table = getattr(dataset, "data", None)
    if table is None or "input_ids" not in getattr(dataset, "column_names", ()):
        return None
    column = table.column("input_ids")
    if not (pa.types.is_list(column.type) or pa.types.is_large_list(column.type)):
        return None
    return pc.list_value_length(column).combine_chunks()
