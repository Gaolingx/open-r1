"""Sequence packing is routed through `data_utils.pack_dataset`."""

from __future__ import annotations

import pytest
from datasets import Dataset, IterableDataset, Sequence as SequenceFeature, Value

from lightning_grpo.data.base import (
    BaseDataModule,
    PackedCausalLMCollator,
    token_column_features,
)
from lightning_grpo.utils.configs.base import DataConfig


def _module(**overrides) -> BaseDataModule:
    config = DataConfig(
        max_seq_length=4,
        num_workers=0,
        preprocessing_batch_size=2,
        preprocessing_use_cache=False,
        **overrides,
    )
    module = BaseDataModule(config)
    module.trainer = None
    return module


def _tokenize(batch: dict[str, list[int]]) -> dict[str, list[list[int]]]:
    documents = [[index + 1] * (index + 1) for index in batch["x"]]
    return {"input_ids": documents, "labels": documents}


def test_pack_dataset_appends_seq_lengths_and_narrows_tokens():
    module = _module(packing_enabled=True)
    tokenized = module.map_dataset(
        Dataset.from_dict({"x": list(range(4))}),
        _tokenize,
        desc="tokenize",
        features=token_column_features("input_ids", "labels"),
    )

    packed = module.pack_dataset(tokenized, desc="pack")

    assert packed.features["input_ids"] == SequenceFeature(Value("int32"))
    assert packed.features["labels"] == SequenceFeature(Value("int32"))
    assert packed["seq_lengths"] == [[4], [3, 1], [2]]


def test_collator_masks_the_start_of_every_document_after_the_first():
    collator = PackedCausalLMCollator(0, ignore_index=-100, boundary_loss_mask=True)
    batch = collator(
        [
            {"input_ids": [9, 9, 9, 7], "labels": [9, 9, 9, 7], "seq_lengths": [3, 1]},
            {"input_ids": [5, 5], "labels": [5, 5], "seq_lengths": [2]},
        ]
    )

    assert batch["labels"].tolist() == [[9, 9, 9, -100], [5, 5, -100, -100]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1], [1, 1, 0, 0]]


def test_packing_disabled_keeps_one_document_per_row():
    module = _module(packing_enabled=False)

    tokenized = module.map_dataset(
        Dataset.from_dict({"x": list(range(3))}),
        _tokenize,
        desc="tokenize",
        features=token_column_features("input_ids", "labels"),
    )

    assert len(module.pack_dataset(tokenized, desc="pack")) == 3
    assert "seq_lengths" not in tokenized.column_names


def test_packing_streaming_dataset_is_rejected():
    module = _module(packing_enabled=True)
    streaming = IterableDataset.from_generator(lambda: iter([{"x": 0}, {"x": 3}]))

    with pytest.raises(ValueError, match="requires an in-memory dataset"):
        module.pack_dataset(streaming, desc="pack")
