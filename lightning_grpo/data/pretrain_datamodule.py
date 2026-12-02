"""Pretraining data module: tokenize raw text, pack documents, and collate batches."""

from __future__ import annotations

from typing import Any, Optional

from datasets import Dataset, IterableDataset

from lightning_grpo.data.base import (
    BaseDataModule,
    PackedCausalLMCollator,
    resolve_pad_token_id,
    resolve_shuffle_state,
    token_column_features,
)
from lightning_grpo.utils.modeling_common import load_tokenizer
from lightning_grpo.utils.configs.pretrain import PretrainConfig


class PretrainTextTokenizer:
    """Tokenize raw text into one `input_ids` document per row.

    Cached rows hold `input_ids` only: the all-ones `attention_mask` and the `labels`
    copy are rebuilt by the collator, which removes two token arrays from the Arrow
    files. The shared `data_utils.pack_dataset` step then packs whole documents.
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        text_column: str,
        max_seq_length: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.text_column = text_column
        self.bos_token_id = getattr(tokenizer, "bos_token_id", None)
        self.eos_token_id = getattr(tokenizer, "eos_token_id", None)
        # Reserve room for the BOS/EOS wrappers that the tokenizer does not add itself.
        special_tokens = int(self.bos_token_id is not None) + int(self.eos_token_id is not None)
        self.inner_max_length = max(1, max_seq_length - special_tokens)

    def _wrap_document(self, token_ids: list[int]) -> list[int]:
        """Add the document delimiters used both for packing and for the LM loss."""

        tokens = list(token_ids)
        if self.bos_token_id is not None:
            tokens.insert(0, self.bos_token_id)
        if self.eos_token_id is not None:
            tokens.append(self.eos_token_id)
        return tokens

    def __call__(self, batch: dict[str, list[Any]]) -> dict[str, list[list[int]]]:
        """Tokenize one batch of raw texts into one document per row."""

        texts = [str(text) for text in batch[self.text_column]]
        encoded = self.tokenizer(
            texts,
            truncation=True,
            max_length=self.inner_max_length,
            padding=False,
            add_special_tokens=False,
        )
        return {"input_ids": [self._wrap_document(token_ids) for token_ids in encoded["input_ids"]]}


class PretrainDataModule(BaseDataModule):
    """Lightning data module for causal LM pretraining."""

    def __init__(self, config: PretrainConfig) -> None:
        super().__init__(data_config=config.data)
        self.config = config
        self.tokenizer = load_tokenizer(config.model)
        self.collator = PackedCausalLMCollator(
            resolve_pad_token_id(self.tokenizer),
            ignore_index=config.data.ignore_index,
            boundary_loss_mask=config.data.packing_boundary_loss_mask,
        )

    def _build_dataset(self, dataset: Dataset | IterableDataset, *, desc: str) -> Dataset | IterableDataset:
        """Tokenize raw text, then pack whole documents into max-length rows."""

        transform = PretrainTextTokenizer(
            self.tokenizer,
            text_column=self.config.data.text_column,
            max_seq_length=self.config.data.max_seq_length,
        )
        tokenized = self.map_dataset(
            dataset,
            transform,
            desc=f"Tokenizing {desc}",
            features=token_column_features("input_ids"),
        )
        return self.pack_dataset(tokenized, desc=f"Packing {desc}")

    def setup(self, stage: Optional[str] = None) -> None:
        """Load, tokenize, and pack the pretraining dataset."""

        dataset_dict = self.load_dataset_dict()
        train_dataset = dataset_dict[self.config.data.train_split]
        self.train_dataset = self._build_dataset(train_dataset, desc="pretraining dataset")

        self.val_dataset = None
        val_split_name = self.resolve_val_split_name(dataset_dict)
        if val_split_name is not None:
            self.val_dataset = self._build_dataset(
                dataset_dict[val_split_name],
                desc="pretraining validation dataset",
            )

    def train_dataloader(self):
        """Build the training dataloader."""

        if self.train_dataset is None:
            raise RuntimeError("Pretrain dataset is not initialized. Call setup() first.")
        return self._build_dataloader(
            self.train_dataset,
            batch_size=self.config.optimization.train_micro_batch_size,
            collate_fn=self.collator,
            shuffle=resolve_shuffle_state(self.data_config),
            drop_last=True,
        )

    def val_dataloader(self):
        """Build the validation dataloader when a validation split is configured."""

        if self.val_dataset is None:
            return None
        return self._build_dataloader(
            self.val_dataset,
            batch_size=self.config.optimization.eval_micro_batch_size,
            collate_fn=self.collator,
            shuffle=False,
            drop_last=False,
        )
