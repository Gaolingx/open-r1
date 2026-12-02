"""Rank-guarded preprocessing cache for the shared Lightning data modules."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset, load_from_disk

from lightning_grpo.data.base import BaseDataModule
from lightning_grpo.utils.configs.base import DataConfig


class StubDataModule(BaseDataModule):
    """A data module whose trainer reports a fixed distributed rank."""

    def __init__(self, data_config: DataConfig, *, is_global_zero: bool, world_size: int) -> None:
        super().__init__(data_config)
        self.trainer = type(
            "StubTrainer",
            (),
            {"is_global_zero": is_global_zero, "world_size": world_size},
        )()


@pytest.fixture
def distributed_stub(monkeypatch):
    """Pretend a process group is initialized and record the synchronization calls."""

    barriers: list[str] = []
    group_calls: list[dict] = []

    def new_group(**kwargs):
        group_calls.append(kwargs)
        return "gloo-group"

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "new_group", new_group)
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: barriers.append(group))
    return SimpleNamespace(barriers=barriers, group_calls=group_calls)


def _make_dataset(tmp_path: Path) -> Dataset:
    Dataset.from_dict({"x": list(range(6))}).save_to_disk(str(tmp_path / "raw"))
    return load_from_disk(str(tmp_path / "raw"))


def _executions(marker: Path) -> int:
    return len(marker.read_text(encoding="utf-8")) if marker.exists() else 0


def _counting_transform(marker: Path):
    """Count executions without exposing the counter to the transform fingerprint.

    `datasets` fingerprints a transform through dill, closure state included, so a
    counter object would change the fingerprint between calls and force a cache miss.
    """

    def transform(batch: dict[str, list[int]]) -> dict[str, list[int]]:
        with marker.open("a", encoding="utf-8") as handle:
            handle.write("b")
        return {"y": batch["x"]}

    return transform


def test_only_rank_zero_writes_the_shared_cache(tmp_path, distributed_stub):
    dataset = _make_dataset(tmp_path)
    config = DataConfig(num_workers=0, preprocessing_batch_size=2, preprocessing_use_cache=True)
    marker = tmp_path / "executions.txt"
    transform = _counting_transform(marker)

    rank_zero = StubDataModule(config, is_global_zero=True, world_size=2)
    other_rank = StubDataModule(config, is_global_zero=False, world_size=2)

    rank_zero.map_dataset(dataset, transform, desc="test")
    after_rank_zero = _executions(marker)
    other_rank.map_dataset(dataset, transform, desc="test")

    assert after_rank_zero > 0
    assert _executions(marker) == after_rank_zero
    assert distributed_stub.barriers == ["gloo-group", "gloo-group"]
    assert {call["backend"] for call in distributed_stub.group_calls} == {"gloo"}
    assert {call["timeout"] for call in distributed_stub.group_calls} == {
        timedelta(seconds=config.preprocessing_sync_timeout)
    }


def test_preprocessing_sync_timeout_comes_from_data_config(tmp_path, distributed_stub):
    dataset = _make_dataset(tmp_path)
    config = DataConfig(num_workers=0, preprocessing_batch_size=2, preprocessing_sync_timeout=600)
    module = StubDataModule(config, is_global_zero=True, world_size=2)

    module.map_dataset(dataset, _counting_transform(tmp_path / "executions.txt"), desc="test")

    assert distributed_stub.group_calls == [{"backend": "gloo", "timeout": timedelta(seconds=600)}]


def test_a_failing_rank_zero_still_releases_the_other_ranks(tmp_path, distributed_stub):
    dataset = _make_dataset(tmp_path)
    config = DataConfig(num_workers=0, preprocessing_batch_size=2)

    def failing(batch: dict[str, list[int]]) -> dict[str, list[int]]:
        raise RuntimeError("bad sample")

    def working(batch: dict[str, list[int]]) -> dict[str, list[int]]:
        return {"y": batch["x"]}

    rank_zero = StubDataModule(config, is_global_zero=True, world_size=2)
    other_rank = StubDataModule(config, is_global_zero=False, world_size=2)

    with pytest.raises(RuntimeError):
        rank_zero.map_dataset(dataset, failing, desc="test")
    other_rank.map_dataset(dataset, working, desc="test")

    assert distributed_stub.barriers == ["gloo-group", "gloo-group"]


def test_without_a_cache_every_rank_computes(tmp_path, distributed_stub):
    dataset = _make_dataset(tmp_path)
    config = DataConfig(num_workers=0, preprocessing_batch_size=2, preprocessing_use_cache=False)
    marker = tmp_path / "executions.txt"
    transform = _counting_transform(marker)

    rank_zero = StubDataModule(config, is_global_zero=True, world_size=2)
    other_rank = StubDataModule(config, is_global_zero=False, world_size=2)

    rank_zero.map_dataset(dataset, transform, desc="test")
    after_rank_zero = _executions(marker)
    other_rank.map_dataset(dataset, transform, desc="test")

    assert after_rank_zero > 0
    assert _executions(marker) == 2 * after_rank_zero
    assert distributed_stub.barriers == []
    assert distributed_stub.group_calls == []
