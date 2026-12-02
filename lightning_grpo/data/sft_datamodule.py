"""SFT data module and collation utilities for Lightning."""

from __future__ import annotations

from functools import partial
import re
from typing import Any, Callable, Optional

from datasets import Dataset, IterableDataset
from lightning.pytorch.utilities import rank_zero_warn
from packaging.version import Version
import transformers
from transformers import ProcessorMixin

from lightning_grpo.utils.configs.base import ModelConfig, OptimizationConfig
from lightning_grpo.utils.configs.sft import SFTDataConfig
from lightning_grpo.data.base import (
    ChatTemplateDataModule,
    PackedCausalLMCollator,
    VisionLanguageModelingCollator,
    dataset_column_names,
    iter_batch_samples,
    resolve_pad_token_id,
    resolve_shuffle_state,
    token_column_features,
)
from lightning_grpo.utils.data_utils import _tokenize, common_prefix_length, is_conversational
from lightning_grpo.utils.modeling_common import load_processing_class


class SkipSFTSampleError(ValueError):
    """Raised when a malformed or non-trainable SFT sample should be skipped."""


class SFTConfigurationError(RuntimeError):
    """Raised for label-masking misconfiguration instead of silently skipping samples."""


class SFTDataModule(ChatTemplateDataModule):
    """Lightning data module for supervised fine-tuning.

    Text datasets are tokenized into `input_ids`/`labels` rows, packed into max-length
    rows by the shared `data_utils.pack_dataset`, and collated with
    `PackedCausalLMCollator`, which rebuilds the attention mask and the boundary loss
    mask from `seq_lengths`.

    Datasets that carry images are not preprocessed: rows keep their raw messages and
    images, and `VisionLanguageModelingCollator` runs the processor on every batch,
    following TRL's vision-language modeling path.

    Text labels are built on the untruncated conversation and only then cut to
    `max_seq_length`, so truncation never silently drops assistant supervision.
    """

    def __init__(
        self,
        data_config: SFTDataConfig,
        model_config: ModelConfig,
        optimization_config: OptimizationConfig,
        system_prompt: Optional[str] = None,
    ) -> None:
        super().__init__(data_config=data_config, system_prompt=system_prompt)
        self.optimization_config = optimization_config
        self.processing_class = load_processing_class(model_config)
        self.tokenizer = getattr(self.processing_class, "tokenizer", self.processing_class)
        self.is_vlm = isinstance(self.processing_class, ProcessorMixin)
        self.is_vision_dataset = False
        self.collator = None

    def setup(self, stage: Optional[str] = None) -> None:
        """Load and preprocess train and validation datasets."""

        dataset_dict = self.load_dataset_dict()

        train_split = dataset_dict[self.data_config.train_split]
        self.is_vision_dataset = self._is_vision_dataset(train_split)
        self._validate_vision_configuration()
        self._validate_assistant_only_loss_support()
        self.collator = self._build_collator()

        self.train_dataset = self._build_dataset(train_split, desc="SFT dataset")

        self.val_dataset = None
        val_split_name = self.resolve_val_split_name(dataset_dict)
        if val_split_name is not None:
            val_split = dataset_dict[val_split_name]
            if self._is_vision_dataset(val_split) != self.is_vision_dataset:
                raise ValueError(
                    "Train and validation splits must both provide image columns (or neither): a split "
                    "is tokenized ahead of time only when the whole dataset is text-only."
                )
            self.val_dataset = self._build_dataset(
                val_split,
                desc="SFT validation dataset",
            )

    def _validate_assistant_only_loss_support(self) -> None:
        """Fail fast when assistant-only labels cannot be built for this tokenizer/config.

        The assistant mask comes from the chat template's ``{% generation %}`` blocks. Without
        a usable mask every sample raises during preprocessing and is turned into a warning, so
        training would silently run on an empty dataset.
        """

        if not self.data_config.assistant_only_loss:
            return

        has_generation_block = bool(
            re.search(r"\{\%-?\s*generation\s*-?\%\}", getattr(self.tokenizer, "chat_template", None) or "")
        )
        if has_generation_block:
            # A generation block can still yield an all-false mask, so probe one conversation.
            try:
                processed = _tokenize(
                    self.processing_class,
                    [{"role": "user", "content": "ping"}, {"role": "assistant", "content": "pong"}],
                    add_generation_prompt=False,
                    return_assistant_tokens_mask=True,
                )
            except Exception as exc:  # re-raised with configuration guidance
                raise SFTConfigurationError(
                    "data.assistant_only_loss=True could not obtain an assistant token mask from the tokenizer. "
                    f"Tokenizer error: {type(exc).__name__}: {exc}. Fix the tokenizer chat template or set "
                    "data.assistant_only_loss=False."
                ) from exc

            if any(self._extract_assistant_mask(processed)):
                return

        reason = (
            "the tokenizer returned an all-false mask for a minimal chat sample"
            if has_generation_block
            else "the tokenizer chat template has no '{% generation %}' block"
        )
        raise SFTConfigurationError(
            f"data.assistant_only_loss=True needs an assistant token mask, but {reason}. Add "
            "{% generation %}...{% endgeneration %} around the assistant output in the chat template, "
            "or set data.assistant_only_loss=False."
        )

    def _is_vision_dataset(self, dataset: Dataset | IterableDataset) -> bool:
        """Detect image columns and validate that the rows are conversational."""

        columns = set(dataset_column_names(dataset))
        sample = next(iter(dataset))
        messages = sample.get(self.data_config.messages_column)
        if not messages or not is_conversational({"messages": messages}):
            raise ValueError(
                f"SFT datasets must store '{self.data_config.messages_column}' as a non-empty list of "
                "{'role', 'content'} messages, got "
                f"{type(messages).__name__}."
            )
        return self.data_config.images_column in columns or "image" in columns

    def _validate_vision_configuration(self) -> None:
        """Reject configurations the multimodal collator cannot honour."""

        if not self.is_vision_dataset:
            return
        if not self.is_vlm:
            raise ValueError(
                "The dataset carries images, but the model was not loaded as a vision-language model. "
                "Use a VLM checkpoint or set `model.is_multimodal: true`."
            )
        if self.data_config.packing_enabled:
            raise ValueError(
                "data.packing_enabled is not supported for vision datasets: every sample keeps its "
                "own images and is processed by the collator."
            )
        if self.data_config.completion_only_loss:
            raise ValueError(
                "data.completion_only_loss is not supported for vision datasets: the collator trains "
                "on the full rendered conversation."
            )
        if self.data_config.truncation_mode != "keep_start":
            raise ValueError(
                "Vision datasets require data.truncation_mode='keep_start': image tokens live in the "
                "prompt, and keep_end may drop them."
            )
        if (
            self.data_config.assistant_only_loss
            and Version(transformers.__version__) < Version("5.18.0")
        ):
            raise ValueError(
                "assistant-only loss for vision datasets requires transformers>=5.18.0, found "
                f"{transformers.__version__}. Upgrade transformers or set data.assistant_only_loss=False."
            )

    def _build_text_collator(self) -> PackedCausalLMCollator:
        return PackedCausalLMCollator(
            resolve_pad_token_id(self.tokenizer),
            ignore_index=self.data_config.ignore_index,
            boundary_loss_mask=self.data_config.packing_boundary_loss_mask,
        )

    def _build_collator(self):
        """Return the collator matching the detected dataset type."""

        if not self.is_vision_dataset:
            return self._build_text_collator()
        return VisionLanguageModelingCollator(
            self.processing_class,
            max_length=self.data_config.max_seq_length,
            ignore_index=self.data_config.ignore_index,
            assistant_only_loss=self.data_config.assistant_only_loss,
            messages_column=self.data_config.messages_column,
            images_column=self.data_config.images_column,
            tools_column=self.data_config.tools_column,
            system_prompt=self.system_prompt,
            add_system_ratio=self.data_config.add_system_ratio,
            seed=self.data_config.split_seed,
        )

    def _build_dataset(
        self,
        dataset: Dataset | IterableDataset,
        *,
        desc: str,
    ) -> Dataset | IterableDataset:
        """Tokenize chat samples, then pack the token rows into max-length rows."""

        if self.is_vision_dataset:
            # Rows stay raw: the multimodal collator tokenizes and processes images.
            return dataset

        tokenized = self.map_dataset(
            dataset,
            self._build_transform(),
            desc=f"Tokenizing {desc}",
            features=token_column_features("input_ids", "labels"),
        )
        return self.pack_dataset(tokenized, desc=f"Packing {desc}")

    @staticmethod
    def _extract_assistant_mask(processed: dict[str, Any]) -> list[bool]:
        """Read the assistant-token mask emitted by `return_assistant_tokens_mask=True`."""

        return [bool(value) for value in processed.get("assistant_masks") or []]

    @staticmethod
    def _message_has_text(message: dict[str, Any]) -> bool:
        """Return whether a message carries trainable content or a tool call.

        Tool-call-only assistant turns have ``content: None`` but are still trainable: the
        template renders their ``tool_calls`` and ends the turn with EOS.
        """

        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return True
        return bool(message.get("tool_calls"))

    @staticmethod
    def _should_add_generation_prompt(messages: list[dict[str, Any]]) -> bool:
        """Decide whether chat rendering should append a generation prompt."""

        return not messages or messages[-1].get("role") != "assistant"

    def _build_transform(self) -> Callable[[dict[str, list[Any]]], dict[str, list[Any]]]:
        """Build the batch -> tokenized-columns transform."""

        data_config = self.data_config
        processing_class = self.processing_class
        ignore_index = data_config.ignore_index
        assistant_only = data_config.assistant_only_loss
        completion_only = bool(data_config.completion_only_loss)
        keep_end = data_config.truncation_mode == "keep_end"
        max_length = data_config.max_seq_length

        prepare_messages = partial(
            self.prepare_messages,
            data_config=data_config,
            system_prompt=self.system_prompt,
        )

        extract_assistant_mask = self._extract_assistant_mask
        message_has_text = self._message_has_text
        should_add_generation_prompt = self._should_add_generation_prompt

        def tokenize_messages(
            messages: list[dict[str, Any]],
            tools: Any,
            *,
            add_generation_prompt: bool,
            return_assistant_tokens_mask: bool = False,
        ) -> dict[str, Any]:
            # Labels must be built on the full conversation: truncating here cuts the target tail.
            return _tokenize(
                processing_class,
                messages,
                add_generation_prompt=add_generation_prompt,
                tools=tools,
                return_assistant_tokens_mask=return_assistant_tokens_mask,
            )

        def completion_prefix_length(
            messages: list[dict[str, Any]],
            tools: Any,
            full_ids: list[int],
        ) -> int:
            # The completion starts where the tokenized prompt and prompt+completion diverge,
            # which is not always right after the tokenized prompt (see common_prefix_length).
            prompt_messages = messages[:-1] if messages and messages[-1].get("role") == "assistant" else list(messages)
            prompt_processed = tokenize_messages(
                prompt_messages,
                tools,
                add_generation_prompt=should_add_generation_prompt(prompt_messages) and data_config.add_generation_prompt,
            )
            return common_prefix_length(list(prompt_processed["input_ids"]), full_ids)

        def build_labels(
            messages: list[dict[str, Any]],
            tools: Any,
            full_ids: list[int],
            processed: dict[str, Any],
        ) -> list[int]:
            labels = list(full_ids)

            if completion_only:
                prompt_len = completion_prefix_length(messages, tools, full_ids)
                labels = [
                    token_id if index >= prompt_len else ignore_index
                    for index, token_id in enumerate(labels)
                ]

            if assistant_only:
                assistant_mask = extract_assistant_mask(processed)
                if not assistant_mask or not any(assistant_mask):
                    raise SFTConfigurationError(
                        "assistant_only_loss=True requires {% generation %}...{% endgeneration %} blocks around the "
                        "assistant output in the chat template."
                    )
                if len(assistant_mask) != len(full_ids):
                    raise SFTConfigurationError("Assistant token mask length does not match tokenized input length.")
                labels = [label if mask else ignore_index for label, mask in zip(labels, assistant_mask)]

            return labels

        def validate_messages_for_training(messages: list[dict[str, Any]]) -> None:
            if not any(message.get("role") == "user" and message_has_text(message) for message in messages):
                raise SkipSFTSampleError("no user message with text")
            if not any(message.get("role") == "assistant" and message_has_text(message) for message in messages):
                raise SkipSFTSampleError("no assistant message with content or tool_calls")

        def tokenize_sample(sample: dict[str, Any]) -> dict[str, list[int]]:
            messages, tools = prepare_messages(sample)
            validate_messages_for_training(messages)
            add_generation_prompt = should_add_generation_prompt(messages) and data_config.add_generation_prompt

            processed = tokenize_messages(
                messages,
                tools,
                add_generation_prompt=add_generation_prompt,
                return_assistant_tokens_mask=assistant_only,
            )

            input_ids = list(processed["input_ids"])
            labels = build_labels(messages, tools, input_ids, processed)
            if not any(label != ignore_index for label in labels):
                raise SkipSFTSampleError("assistant mask produced no trainable labels")

            if max_length is not None and len(input_ids) > max_length:
                # SFT targets sit at the conversation end. `pack_dataset` truncates from the
                # front too, but doing it here lets `keep_end` keep the target and `keep_start`
                # be an explicit choice.
                window = slice(-max_length, None) if keep_end else slice(None, max_length)
                input_ids = input_ids[window]
                labels = labels[window]
                if not any(label != ignore_index for label in labels):
                    raise SkipSFTSampleError("supervised target cut off by max_seq_length")

            return {"input_ids": input_ids, "labels": labels}

        def preprocess_batch(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
            tokenized_samples: list[dict[str, list[int]]] = []
            skipped: list[str] = []

            for raw_sample in iter_batch_samples(batch):
                try:
                    tokenized_samples.append(tokenize_sample(raw_sample))
                except SFTConfigurationError:
                    # Masking misconfiguration must fail the run, not silently shrink the corpus.
                    raise
                except Exception as exc:
                    skipped.append(f"{type(exc).__name__}: {exc}")

            if skipped:
                rank_zero_warn(f"Skipped {len(skipped)} SFT sample(s): {sorted(set(skipped))}")

            return {
                "input_ids": [sample["input_ids"] for sample in tokenized_samples],
                "labels": [sample["labels"] for sample in tokenized_samples],
            }

        return preprocess_batch

    def train_dataloader(self):
        """Build the training dataloader."""

        if self.train_dataset is None:
            raise RuntimeError("SFT train dataset is not initialized. Call setup() first.")
        return self._build_dataloader(
            self.train_dataset,
            batch_size=self.optimization_config.train_micro_batch_size,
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
            batch_size=self.optimization_config.eval_micro_batch_size,
            collate_fn=self.collator,
            shuffle=False,
            drop_last=False,
        )
