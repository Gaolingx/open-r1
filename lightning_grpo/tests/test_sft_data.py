"""SFT label construction and multimodal collation."""

from __future__ import annotations

import torch

from lightning_grpo.data.base import VisionLanguageModelingCollator
from lightning_grpo.data.sft_datamodule import SFTDataModule
from lightning_grpo.utils.configs.sft import SFTDataConfig


class _FakeChatTokenizer:
    """Render messages to deterministic ids, annotating assistant spans."""

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize,
        return_dict,
        add_generation_prompt=False,
        tools=None,
        return_assistant_tokens_mask=False,
        **kwargs,
    ):
        assert tokenize and return_dict
        input_ids = [10]
        assistant_mask = [False]
        for message in messages:
            is_assistant = message["role"] == "assistant"
            # The role marker is template text, not assistant output.
            input_ids.append(2 if is_assistant else 1)
            assistant_mask.append(False)
            content_ids = [ord(char) % 50 + 3 for char in (message.get("content") or "")]
            input_ids.extend(content_ids)
            assistant_mask.extend([is_assistant] * len(content_ids))
        if add_generation_prompt:
            input_ids.append(2)
            assistant_mask.append(False)
        output = {"input_ids": input_ids}
        if return_assistant_tokens_mask:
            output["assistant_masks"] = assistant_mask
        return output


def _transform(**config_overrides):
    module = object.__new__(SFTDataModule)
    module.data_config = SFTDataConfig(**config_overrides)
    module.system_prompt = None
    module.processing_class = _FakeChatTokenizer()
    return module._build_transform()


def _assistant_sample():
    return {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "abc"},
        ]
    }


def test_assistant_only_masks_every_non_assistant_token():
    transform = _transform(assistant_only_loss=True, max_seq_length=64)

    tokenized = transform({"messages": [_assistant_sample()["messages"]]})
    input_ids = tokenized["input_ids"][0]
    labels = tokenized["labels"][0]

    # The assistant content is everything after the assistant marker.
    assistant_tokens = [ord(char) % 50 + 3 for char in "abc"]
    assert labels[-len(assistant_tokens):] == assistant_tokens
    assert all(label == -100 for label in labels[: -len(assistant_tokens)])
    assert len(labels) == len(input_ids)


def test_completion_only_starts_after_the_common_prefix():
    transform = _transform(completion_only_loss=True, max_seq_length=64)

    tokenized = transform({"messages": [_assistant_sample()["messages"]]})
    input_ids = tokenized["input_ids"][0]
    labels = tokenized["labels"][0]

    assistant_tokens = [ord(char) % 50 + 3 for char in "abc"]
    assert labels[-len(assistant_tokens):] == assistant_tokens
    assert all(label == -100 for label in labels[: -len(assistant_tokens)])


def test_keep_end_truncation_preserves_the_supervised_tail():
    transform = _transform(
        assistant_only_loss=True,
        max_seq_length=6,
        truncation_mode="keep_end",
    )

    tokenized = transform({"messages": [_assistant_sample()["messages"]]})
    labels = tokenized["labels"][0]

    assert len(labels) == 6
    assert labels[-3:] == [ord(char) % 50 + 3 for char in "abc"]


class _RecordingProcessor:
    def __init__(self):
        self.messages = None

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return {
            "input_ids": torch.tensor([[1, 2, 3, 4]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1]]),
            "assistant_masks": torch.tensor([[0, 0, 1, 1]]),
        }


def test_vision_collator_masks_padding_and_prompt_tokens():
    processor = _RecordingProcessor()
    collator = VisionLanguageModelingCollator(
        processor,
        max_length=16,
        ignore_index=-100,
        assistant_only_loss=True,
    )

    batch = collator([_assistant_sample()])

    assert batch["labels"].tolist() == [[-100, -100, 3, 4]]
    assert "assistant_masks" not in batch
    assert processor.messages[0][0]["role"] == "user"


def test_vision_collator_injects_images_into_the_first_user_turn():
    processor = _RecordingProcessor()
    collator = VisionLanguageModelingCollator(processor, max_length=16)

    image = object()
    collator([{**_assistant_sample(), "images": [image]}])

    content = processor.messages[0][0]["content"]
    assert content[0] == {"type": "image", "image": image}
    assert content[1] == {"type": "text", "text": "q"}
