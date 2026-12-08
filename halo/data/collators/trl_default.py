"""TRL's own padded collator, extended with the one-document varlen set: the route that leaves padding and label
masking to TRL, so a batch matches what TRL's trainer builds for a run that picks no collator."""

from typing import Any

from trl.trainer.sft_trainer import DataCollatorForLanguageModeling as TRLDataCollatorForLanguageModeling

from halo.models.segment_markers import single_row_varlen_kwargs


class DataCollatorForLanguageModelingWithVarlen(TRLDataCollatorForLanguageModeling):
    """TRL's SFT collator, handing a one-document batch its varlen set."""

    def torch_call(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        batch = super().torch_call(examples)
        batch.update(single_row_varlen_kwargs(batch))
        return batch
