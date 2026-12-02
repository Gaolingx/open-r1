"""Shared dataset, chat formatting, and sequence-packing helpers for Lightning pipelines."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import timedelta
import hashlib
import json
import random
from typing import Any, Callable, Optional

import torch
from datasets import (
    Dataset,
    DatasetDict,
    Features,
    IterableDataset,
    IterableDatasetDict,
    Sequence as SequenceFeature,
    Value,
    concatenate_datasets,
    interleave_datasets,
    load_dataset,
)
from lightning import LightningDataModule
from packaging.version import Version
import transformers
from torch.utils.data import DataLoader

from lightning_grpo.utils.configs.base import DataConfig, DatasetConfig
from lightning_grpo.utils.data_utils import pack_dataset as pack_token_dataset
from lightning_grpo.utils.data_utils import prepare_multimodal_messages


SYSTEM_PROMPTS = [
    "你是一个知识丰富的AI，尽力为用户提供准确的信息。",
    "你是nekomind，一个小巧但有用的语言模型。",
    "你是一个专业的AI助手，请提供有价值的回答。",
    "你是nekomind，请尽力帮助用户解决问题。",
    "你是一个可靠的AI，请给出准确的回答。",
    "You are a helpful AI assistant.",
    "You are nekomind, a lightweight intelligent assistant.",
    "You are a friendly chatbot. Please answer the user's questions carefully.",
    "You are a knowledgeable AI. Try your best to provide accurate information.",
    "You are nekomind, a small but useful language model.",
]


def iter_batch_samples(batch: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """Convert a batch of columns into a list of row dictionaries."""

    return [dict(zip(batch, values)) for values in zip(*batch.values())]


def _stable_row_seed(content: Any, seed: int) -> int:
    """Derive a stable 64-bit RNG seed from a row's content and the split seed."""

    payload = json.dumps(content, sort_keys=True, ensure_ascii=True, default=str)
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
    return seed ^ int.from_bytes(digest, "little")


def sample_system_prompt(
    system_prompt: Optional[str],
    add_system_ratio: float,
    content: Any,
    *,
    seed: int,
) -> Optional[str]:
    """Resolve the system prompt for one row.

    A configured `system_prompt` always wins; otherwise `add_system_ratio` randomly picks
    one of `SYSTEM_PROMPTS`. Resolving this once per row keeps both DPO preference sides
    and every document packed into a row consistent with each other.
    """

    if system_prompt:
        return system_prompt
    if add_system_ratio > 0.0:
        rng = random.Random(_stable_row_seed(content, seed))
        if rng.random() < add_system_ratio:
            return rng.choice(SYSTEM_PROMPTS)
    return None


def preprocess_chat_messages(
    messages: Any,
    *,
    tools: Any = None,
    system_prompt: Optional[str] = None,
) -> tuple[list[dict[str, Any]], Any]:
    """Validate one OpenAI-style message list and optionally prepend a system prompt.

    Datasets must already store OpenAI messages: a non-empty list of
    `{"role": ..., "content": ...}` dicts. JSON strings, ShareGPT `conversations` blobs,
    bare prompt strings and messages without a role are rejected instead of coerced, so a
    mis-formatted dataset fails during preprocessing instead of quietly producing wrong
    training data.
    """

    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence) or not messages:
        raise TypeError(
            "Chat samples must store messages as a non-empty list of {'role', 'content'} "
            f"dicts, got {type(messages).__name__}."
        )

    normalized: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, Mapping) or not message.get("role"):
            raise TypeError(f"Every chat message must be a dict with a 'role', got {message!r}.")
        normalized.append(dict(message))

    if system_prompt and normalized[0].get("role") != "system":
        normalized.insert(0, {"role": "system", "content": system_prompt})
    return normalized, tools


DEFAULT_VAL_SPLIT_NAME = "test"


def resolve_shuffle_state(data_config: DataConfig) -> bool:
    """Resolve DataLoader shuffle state from data configuration."""

    return bool(data_config.shuffle and not data_config.streaming)


def dataset_column_names(dataset: Dataset | IterableDataset) -> list[str]:
    """Return a dataset's column names, resolving them for a streaming dataset.

    `IterableDataset.column_names` stays `None` until the first batch has been read, so
    every transform that needs the names upfront (renaming, selecting, dropping the
    source columns in `map`) would silently skip its work. `_resolve_features` peeks a
    single example to record the schema without touching the data.
    """

    if isinstance(dataset, IterableDataset) and dataset.column_names is None:
        dataset = dataset._resolve_features()
    return list(dataset.column_names)


def rename_dataset_columns(
    dataset: Dataset | IterableDataset,
    column_mapping: Optional[Mapping[str, str]],
) -> Dataset | IterableDataset:
    """Rename source columns to the canonical names the pipelines expect.

    Datasets on the Hub disagree about what to call the same content (`messages`,
    `message`, `conversations`, ...). Renaming here, at load time, resolves that naming
    question once per dataset while every downstream transform keeps consuming a single
    canonical name -- the row *format* stays strictly validated, only the *label* on the
    column is allowed to differ.

    `column_mapping` maps the dataset's own column name to the canonical one, so it is a
    per-dataset setting: a mixture can freely combine sources that name things
    differently.
    """

    if not column_mapping:
        return dataset

    available = set(dataset_column_names(dataset))
    for source, target in column_mapping.items():
        if source not in available:
            raise ValueError(
                f"column_mapping renames '{source}', but the dataset has no such column. "
                f"Available columns: {sorted(available)}."
            )
        if target in available and target != source:
            raise ValueError(
                f"column_mapping would rename '{source}' to '{target}', but '{target}' "
                "already exists in the dataset."
            )

    for source, target in column_mapping.items():
        dataset = dataset.rename_column(source, target)
    return dataset


def prepare_dataset_split(
    dataset: Dataset | IterableDataset,
    dataset_config: DatasetConfig,
) -> Dataset | IterableDataset:
    """Canonicalise one split's column names, then keep only the configured columns.

    The rename has to happen first: `columns` selects canonical names, so a dataset that
    spells `messages` as `message` would otherwise have the column dropped before the
    rename had a chance to run.
    """

    renamed = rename_dataset_columns(dataset, dataset_config.column_mapping)
    return select_dataset_columns(renamed, dataset_config.columns)


def select_dataset_columns(
    dataset: Dataset | IterableDataset,
    columns: Optional[list[str]],
) -> Dataset | IterableDataset:
    """Keep only the configured columns that the dataset actually provides."""

    if not columns:
        return dataset
    existing = dataset_column_names(dataset)
    selected = [name for name in columns if name in set(existing)]
    if not selected or set(selected) == set(existing):
        return dataset
    return dataset.select_columns(selected)


def load_dataset_from_config(data_config: DataConfig) -> DatasetDict | IterableDatasetDict:
    """Load a dataset or dataset mixture from configuration."""

    def _shuffle_streaming_dataset(dataset: IterableDataset) -> IterableDataset:
        """Apply buffer-based shuffle to a streaming dataset."""
        return dataset.shuffle(seed=data_config.split_seed, buffer_size=data_config.shuffle_buffer_size)

    def _load_single_dataset(dataset_config: DatasetConfig) -> DatasetDict | IterableDatasetDict:
        """Load one dataset from a nested dataset configuration."""
        kwargs: dict[str, Any] = {
            "cache_dir": data_config.cache_dir,
            "streaming": data_config.streaming,
        }
        if dataset_config.data_files is not None:
            kwargs["data_files"] = dataset_config.data_files
        return load_dataset(dataset_config.id, dataset_config.config, **kwargs)

    if data_config.dataset_list is not None:
        datasets_train: list[Dataset | IterableDataset] = []
        datasets_val: list[Dataset | IterableDataset] = []
        weights: list[float] = []

        train_split = data_config.train_split
        val_split = data_config.val_split

        for dataset_config in data_config.dataset_list:
            ds_dict = _load_single_dataset(dataset_config)

            has_train = train_split in ds_dict
            has_val = val_split in ds_dict if val_split else False

            if has_train:
                datasets_train.append(prepare_dataset_split(ds_dict[train_split], dataset_config))
                weights.append(dataset_config.weight if dataset_config.weight is not None else 1.0)

            if has_val:
                datasets_val.append(prepare_dataset_split(ds_dict[val_split], dataset_config))

            # If neither train nor val split matched, fall back to the configured split or first available
            if not has_train and not has_val:
                split_name = dataset_config.split or train_split
                if split_name in ds_dict:
                    ds = ds_dict[split_name]
                else:
                    available = list(ds_dict.keys())
                    ds = ds_dict[available[0]]
                datasets_train.append(prepare_dataset_split(ds, dataset_config))
                weights.append(dataset_config.weight if dataset_config.weight is not None else 1.0)

        # Combine training datasets
        all_default_weights = all(w == 1.0 for w in weights)

        if len(datasets_train) == 0:
            combined_train = None
        elif len(datasets_train) == 1:
            combined_train = datasets_train[0]
        elif all_default_weights:
            combined_train = concatenate_datasets(datasets_train)
        else:
            total_weight = sum(weights)
            probabilities = [w / total_weight for w in weights]
            combined_train = interleave_datasets(
                datasets_train,
                probabilities=probabilities,
                seed=data_config.split_seed,
                stopping_strategy="all_exhausted",
            )

        # Combine validation datasets
        combined_val = None
        if datasets_val:
            combined_val = datasets_val[0] if len(datasets_val) == 1 else concatenate_datasets(datasets_val)

        # Build the final dataset dict
        splits: dict[str, Dataset | IterableDataset] = {}
        if combined_train is not None:
            if data_config.streaming and all_default_weights and data_config.shuffle:
                combined_train = _shuffle_streaming_dataset(combined_train)
            splits[train_split] = combined_train
        if combined_val is not None and val_split:
            splits[val_split] = combined_val

        if data_config.streaming:
            dataset_dict = IterableDatasetDict(splits)
        else:
            dataset_dict = DatasetDict(splits)

    elif data_config.dataset_name:
        dataset_dict = _load_single_dataset(
            DatasetConfig(
                id=data_config.dataset_name,
                config=data_config.dataset_config,
                data_files=data_config.data_files,
            )
        )
        if data_config.train_split in dataset_dict and data_config.streaming and data_config.shuffle:
            dataset_dict[data_config.train_split] = _shuffle_streaming_dataset(
                dataset_dict[data_config.train_split]
            )
    else:
        raise ValueError("Either data.dataset_name or data.dataset_list must be configured.")

    return dataset_dict


SEQ_LENGTHS_COLUMN = "seq_lengths"
"""Column recording the length of every packed document inside a packed row."""


def token_column_features(*names: str) -> Features:
    """Declare token list columns as `int32` in a `Dataset.map` call.

    Declaring the type matters: `pyarrow` infers `int64` for plain Python integer lists,
    which doubles the on-disk footprint, while `int32` covers any realistic vocabulary
    as well as any `ignore_index`.
    """

    return Features({name: SequenceFeature(Value("int32")) for name in names})


def resolve_pad_token_id(tokenizer: Any) -> int:
    """Return the tokenizer padding id, falling back to EOS for pad-less models."""

    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", None)
    if pad_token_id is None:
        raise ValueError(
            f"Tokenizer {type(tokenizer).__name__} defines neither pad_token_id nor "
            "eos_token_id, so batches cannot be padded."
        )
    return int(pad_token_id)


class PackedCausalLMCollator:
    """Pad packed token rows and rebuild the columns that are not cached on disk.

    Cached rows carry ``input_ids``, an optional ``labels``, and -- for the packed BFD
    strategies -- ``seq_lengths``, the per-document lengths of each packed row. Both
    ``attention_mask`` and (when absent) ``labels`` are reconstructed here, which
    removes the redundant all-ones mask column from the Arrow cache without changing
    what the model sees.

    ``labels`` is ignored on padding and -- when ``boundary_loss_mask`` is on -- on the
    first token of every packed document after the first one. That stops the loss from
    being asked to predict the opening token of a different document right after the
    previous document's ``<eos>``.
    """

    def __init__(
        self,
        pad_token_id: int,
        *,
        ignore_index: int = -100,
        boundary_loss_mask: bool = True,
    ) -> None:
        self.pad_token_id = pad_token_id
        self.ignore_index = ignore_index
        self.boundary_loss_mask = boundary_loss_mask

    @staticmethod
    def _pad(sequences: Sequence[Sequence[int]], padding_value: int) -> torch.Tensor:
        """Right-pad a batch of token sequences into a single long tensor.

        ``torch.nn.utils.rnn.pad_sequence`` cannot pad a zero-length sequence, and a
        document that tokenizes to nothing (a tokenizer with neither BOS nor EOS) is
        exactly that, so pad explicitly instead.
        """

        max_length = max((len(sequence) for sequence in sequences), default=0)
        padded = torch.full((len(sequences), max_length), padding_value, dtype=torch.long)
        for row, sequence in enumerate(sequences):
            if sequence:
                padded[row, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        return padded

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """Collate a list of packed tokenized examples."""

        lengths = [len(item["input_ids"]) for item in batch]
        input_ids = self._pad([item["input_ids"] for item in batch], self.pad_token_id)

        # Derive the mask from the recorded lengths instead of from `input_ids`:
        # `pad_token_id` is often the same id as `eos_token_id`, and the real `<eos>`
        # tokens inside a packed row must stay visible to the model.
        attention_mask = torch.zeros_like(input_ids)
        for row, length in enumerate(lengths):
            attention_mask[row, :length] = 1

        if "labels" in batch[0]:
            labels = self._pad([item["labels"] for item in batch], self.ignore_index)
        else:
            labels = input_ids.clone()
            labels[attention_mask == 0] = self.ignore_index

        if self.boundary_loss_mask:
            self._mask_document_boundaries(labels, batch)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def _mask_document_boundaries(self, labels: torch.Tensor, batch: list[dict[str, Any]]) -> None:
        """Ignore the token that starts a new document inside a packed row."""

        for row, item in enumerate(batch):
            # `seq_lengths` is absent when packing is off or used the `wrapped`
            # strategy, in which case the row holds a single, already-masked document.
            offset = 0
            for length in item.get(SEQ_LENGTHS_COLUMN) or ():
                # Offset 0 is never a prediction target after the internal shift, so the
                # first document of a row is already handled.
                if offset > 0:
                    labels[row, offset] = self.ignore_index
                offset += length


class VisionLanguageModelingCollator:
    """Tokenize and process raw multimodal chat rows into a model-ready batch.

    Vision datasets are not preprocessed: caching pixel tensors is expensive and brittle,
    so rows keep their `messages` and images untouched and the processor runs here. This
    mirrors TRL's `DataCollatorForVisionLanguageModeling` for the language-modeling case.
    """

    def __init__(
        self,
        processor: Any,
        *,
        max_length: Optional[int],
        ignore_index: int = -100,
        assistant_only_loss: bool = False,
        messages_column: str = "messages",
        images_column: str = "images",
        tools_column: str = "tools",
        system_prompt: Optional[str] = None,
        add_system_ratio: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.processor = processor
        self.max_length = max_length
        self.ignore_index = ignore_index
        self.assistant_only_loss = assistant_only_loss
        self.messages_column = messages_column
        self.images_column = images_column
        self.tools_column = tools_column
        self.system_prompt = system_prompt
        self.add_system_ratio = add_system_ratio
        self.seed = seed

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        """Prepare one batch of raw multimodal samples."""

        prepared_messages: list[list[dict[str, Any]]] = []
        for sample in batch:
            messages = sample.get(self.messages_column)
            if not messages:
                raise KeyError(
                    f"Sample carries no non-empty '{self.messages_column}' column. "
                    "Multimodal datasets must provide OpenAI messages."
                )
            messages, _ = preprocess_chat_messages(
                messages,
                tools=sample.get(self.tools_column),
                system_prompt=sample_system_prompt(
                    self.system_prompt,
                    self.add_system_ratio,
                    messages,
                    seed=self.seed,
                ),
            )
            images = sample.get(self.images_column)
            if images is None:
                images = sample.get("image")
            if images is None:
                images = []
            elif not isinstance(images, (list, tuple)):
                images = [images]
            prepared_messages.append(prepare_multimodal_messages(messages, images=list(images)))

        return self._collate(prepared_messages)

    def _collate(self, messages: list[list[dict[str, Any]]]) -> dict[str, Any]:
        processor_kwargs = {
            "padding": True,
            "padding_side": "right",
            "truncation": self.max_length is not None,
            "max_length": self.max_length,
            # The chat template already emits the special tokens.
            "add_special_tokens": False,
        }
        # transformers 5.4 moved processor kwargs under `processor_kwargs`.
        if Version(transformers.__version__) >= Version("5.4.0"):
            template_kwargs = {"processor_kwargs": processor_kwargs}
        else:
            template_kwargs = processor_kwargs

        output = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            return_assistant_tokens_mask=self.assistant_only_loss,
            **template_kwargs,
        )

        labels = output["input_ids"].clone()
        labels[output["attention_mask"] == 0] = self.ignore_index
        if self.assistant_only_loss:
            assistant_masks = output.pop("assistant_masks")
            labels[assistant_masks == 0] = self.ignore_index
        output["labels"] = labels
        # Processors return a BatchFeature; a plain dict keeps Lightning's device
        # transfer and the model call simple.
        return dict(output)


class BaseDataModule(LightningDataModule):
    """Reusable base class for dataset-driven Lightning data modules."""

    def __init__(self, data_config: DataConfig) -> None:
        super().__init__()
        self.data_config = data_config
        self.train_dataset: Optional[Dataset | IterableDataset] = None
        self.val_dataset: Optional[Dataset | IterableDataset] = None
        self._sync_group: Optional[Any] = None

    def load_dataset_dict(self) -> DatasetDict | IterableDatasetDict:
        """Load the configured dataset dictionary."""

        return load_dataset_from_config(self.data_config)

    def resolve_val_split_name(self, dataset_dict: DatasetDict | IterableDatasetDict) -> Optional[str]:
        """Resolve the validation split name for the current dataset dictionary."""

        if self.data_config.val_split and self.data_config.val_split in dataset_dict:
            return self.data_config.val_split
        if DEFAULT_VAL_SPLIT_NAME in dataset_dict:
            return DEFAULT_VAL_SPLIT_NAME
        return None

    def map_dataset(
        self,
        dataset: Dataset | IterableDataset,
        preprocess_fn: Callable[..., Any],
        desc: str,
        *,
        features: Optional[Features] = None,
        **kwargs: Any,
    ) -> Dataset | IterableDataset:
        """Apply a shared batched dataset preprocessing transform.

        The transform returns a dict of columns; `remove_columns` drops the source
        columns so each mapped row becomes exactly that dict. A transform may return
        fewer rows than its input batch to skip samples. `features` declares the output
        schema, which also keeps an all-skipped batch from dropping its columns.
        """

        feature_kwargs = {} if features is None else {"features": features}
        if isinstance(dataset, IterableDataset):
            return dataset.map(
                preprocess_fn,
                batched=True,
                batch_size=self.data_config.preprocessing_batch_size,
                remove_columns=dataset_column_names(dataset),
                **feature_kwargs,
                **kwargs,
            )

        def run_map() -> Dataset:
            return dataset.map(
                preprocess_fn,
                batched=True,
                batch_size=self.data_config.preprocessing_batch_size,
                num_proc=self.data_config.num_workers,
                remove_columns=dataset_column_names(dataset),
                load_from_cache_file=self.data_config.preprocessing_use_cache,
                keep_in_memory=self.data_config.preprocessing_keep_in_memory,
                desc=desc,
                **feature_kwargs,
                **kwargs,
            )

        return self._run_with_shared_cache(run_map)

    def pack_dataset(
        self,
        dataset: Dataset | IterableDataset,
        desc: str,
    ) -> Dataset | IterableDataset:
        """Pack tokenized rows into `max_seq_length` rows with the shared packer.

        `data_utils.pack_dataset` is a `Dataset.map` step that changes the row count, so
        it only accepts an in-memory dataset. The `bfd` strategies append
        `seq_lengths`, which the collator turns into the boundary loss mask.
        """

        if isinstance(dataset, IterableDataset):
            if self.data_config.packing_enabled:
                raise ValueError(
                    "data.packing_enabled is not supported with data.streaming=true: "
                    "packing requires an in-memory dataset. Disable streaming or packing."
                )
            return dataset

        if self.data_config.packing_enabled:
            if len(dataset) == 0:
                raise ValueError(
                    "No tokenized rows to pack: every sample was skipped. Check the dataset "
                    "and its column_mapping, or disable data.packing_enabled."
                )
            map_kwargs = {
                "num_proc": self.data_config.num_workers,
                "load_from_cache_file": self.data_config.preprocessing_use_cache,
                "keep_in_memory": self.data_config.preprocessing_keep_in_memory,
                "desc": desc,
            }
            dataset = self._run_with_shared_cache(
                lambda: pack_token_dataset(
                    dataset,
                    seq_length=self.data_config.max_seq_length,
                    strategy=self.data_config.packing_strategy,
                    map_kwargs=map_kwargs,
                )
            )
        return dataset

    def _run_with_shared_cache(self, run: Callable[[], Dataset]) -> Dataset:
        """Run a cached `map` on rank zero and let the other ranks reuse its cache."""

        if not self._shared_cache_across_ranks():
            return run()

        # Created before rank 0 starts working so the group rendezvous is immediate.
        sync_group = self._preprocessing_sync_group()
        mapped = None
        try:
            if self.trainer.is_global_zero:
                mapped = run()
        finally:
            # Rank 0 reaches the barrier too: it is the one the other ranks wait on, and
            # an exception there must still release them instead of hanging the run.
            torch.distributed.barrier(group=sync_group)
        return mapped if mapped is not None else run()

    def _preprocessing_sync_group(self) -> Any:
        """CPU group for the preprocessing barrier; the NCCL watchdog idles out at 30 min."""

        if self._sync_group is None:
            self._sync_group = torch.distributed.new_group(
                backend="gloo",
                timeout=timedelta(seconds=self.data_config.preprocessing_sync_timeout),
            )
        return self._sync_group

    def _shared_cache_across_ranks(self) -> bool:
        """Whether a multi-process run shares one readable `map` cache directory."""

        trainer = self.trainer
        return (
            self.data_config.preprocessing_use_cache
            and not self.data_config.preprocessing_keep_in_memory
            and trainer is not None
            and trainer.world_size > 1
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        )

    def _build_dataloader(
        self,
        dataset: Dataset | IterableDataset,
        batch_size: int,
        collate_fn: Callable[[list[dict[str, Any]]], Any],
        *,
        shuffle: bool,
        drop_last: bool,
    ) -> DataLoader:
        """Build a dataloader with shared worker and memory settings."""

        is_iterable = isinstance(dataset, IterableDataset)
        num_workers = 0 if is_iterable else self.data_config.num_workers
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False if is_iterable else shuffle,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            drop_last=drop_last,
        )


class ChatTemplateDataModule(BaseDataModule):
    """Base class for chat-style pipelines reading OpenAI-style message columns."""

    def __init__(
        self,
        data_config: DataConfig,
        system_prompt: Optional[str] = None,
    ) -> None:
        super().__init__(data_config=data_config)
        self.system_prompt = system_prompt

    def reject_sequence_packing(self, task: str, reason: str) -> None:
        """Fail loudly when a pipeline that cannot pack is configured to pack.

        Packing is a data-level optimisation with a real semantic cost (tokens from
        different samples attend to each other), and for some pipelines it is outright
        incorrect. Raising here turns a silently ignored config key into a clear error.
        """

        if self.data_config.packing_enabled:
            raise ValueError(f"data.packing_enabled is not supported for {task}: {reason}")

    @staticmethod
    def prepare_messages(
        sample: Mapping[str, Any],
        *,
        data_config: DataConfig,
        system_prompt: Optional[str] = None,
    ) -> tuple[list[dict[str, Any]], Any]:
        """Read one dataset row as OpenAI messages plus tool definitions.

        Only the OpenAI shape is supported, so this validates the row and applies the
        system-prompt policy; it never rewrites one format into another.
        """

        messages = sample.get(data_config.messages_column)
        if not messages:
            raise KeyError(
                f"Sample carries no non-empty '{data_config.messages_column}' column. "
                "Chat datasets must provide OpenAI messages: a list of "
                "{'role', 'content'} dicts."
            )
        return preprocess_chat_messages(
            messages,
            tools=sample.get(data_config.tools_column),
            system_prompt=sample_system_prompt(
                system_prompt,
                data_config.add_system_ratio,
                messages,
                seed=data_config.split_seed,
            ),
        )
