"""Shared dataclass configuration for the Lightning pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import dacite
from dacite import Config as DaciteConfig

DataFiles = str | list[str] | dict[str, str | list[str]]
TrainerPrecision = Literal["bf16-mixed", "16-mixed", "16-true", "bf16-true", "32-true"]


@dataclass
class PrecisionConfig:
    """Precision and numerics settings for Lightning training."""

    model_param_dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    trainer_precision: TrainerPrecision = "bf16-mixed"
    fsdp_param_dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    fsdp_reduce_dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    tf32: bool = True


@dataclass
class LoRAConfig:
    """PEFT settings for adapter-based fine-tuning."""

    enabled: bool = False
    init_path: Optional[str] = None
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    bias: Literal["none", "all", "lora_only"] = "none"
    target_modules: list[str] | str = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    modules_to_save: list[str] = field(default_factory=list)
    lora_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelConfig:
    """Model loading and architecture adaptation settings."""

    model_name_or_path: str = None
    model_revision: str = "main"
    load_weights: bool = True
    custom_model: bool = False
    tokenizer_name_or_path: Optional[str] = None
    model_generation_config_path: Optional[str] = None
    model_init_kwargs: dict[str, Any] = field(default_factory=dict)
    trust_remote_code: bool = False
    # `None` auto-detects a vision-language checkpoint from its config; set explicitly
    # for custom architectures the detector does not recognize.
    is_multimodal: Optional[bool] = None
    attn_implementation: Optional[str] = "flash_attention_2"
    chat_template: Optional[str] = None
    eos_token: Optional[str] = None
    pad_token: Optional[str] = None
    freeze_embeddings: bool = False
    gradient_checkpointing: bool = True
    gradient_checkpointing_kwargs: dict[str, Any] = field(default_factory=dict)
    use_cache: bool = False
    compile_model: bool = False
    compile_kwargs: dict[str, Any] = field(default_factory=dict)
    save_pth_format: bool = True
    save_safetensors_format: bool = False
    lora: LoRAConfig = field(default_factory=LoRAConfig)


@dataclass
class DatasetConfig:
    """Configuration for a single dataset inside a mixture."""

    id: str
    config: Optional[str] = None
    split: str = "train"
    data_files: Optional[DataFiles] = None
    columns: Optional[list[str]] = None
    column_mapping: Optional[dict[str, str]] = None
    weight: Optional[float] = None


@dataclass
class DataConfig:
    """Dataset loading and preprocessing configuration shared by all tasks."""

    cache_dir: str = "./.cache/huggingface"
    dataset_name: Optional[str] = None
    dataset_config: Optional[str] = None
    data_files: Optional[DataFiles] = None
    dataset_list: Optional[list[DatasetConfig]] = None
    train_split: str = "train"
    val_split: Optional[str] = None
    split_seed: int = 42
    max_seq_length: int = 4096
    num_workers: int = 4
    preprocessing_batch_size: int = 256
    shuffle: bool = True
    shuffle_buffer_size: int = 10000
    streaming: bool = False
    preprocessing_use_cache: bool = True
    preprocessing_keep_in_memory: bool = False
    # Seconds a rank may wait for rank 0's preprocessing cache, mirroring HF's `ddp_timeout`.
    preprocessing_sync_timeout: int = 24 * 60 * 60
    add_system_ratio: float = 0.0

    # sequence packing (requires an in-memory dataset; unsupported with streaming)
    packing_enabled: bool = False
    packing_strategy: Literal["bfd", "bfd_split", "wrapped"] = "bfd"
    # The BFD strategies record `seq_lengths`; `wrapped` cannot mask document boundaries.
    packing_boundary_loss_mask: bool = True


@dataclass
class OptimizerSettings:
    """Nested optimizer settings."""

    type: Literal["adamw", "adam", "adamw8bit", "adam8bit", "sgd"] = "adamw"
    learning_rate: float = 2.0e-5
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1.0e-8
    weight_decay: float = 0.01
    amsgrad: bool = False
    momentum: float = 0.95
    dampening: float = 0.0
    nesterov: bool = True


@dataclass
class SchedulerSettings:
    """Nested scheduler settings."""

    type: Literal[
        "linear",
        "cosine",
        "cosine_with_restarts",
        "polynomial",
        "constant",
        "constant_with_warmup",
        "inverse_sqrt",
        "reduce_lr_on_plateau",
        "cosine_with_min_lr",
        "cosine_warmup_with_min_lr",
        "warmup_stable_decay",
    ] = "cosine"
    warmup_steps: int = 100
    scheduler_specific_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class ResumeOverrideConfig:
    """Resume-time overrides for optimizer and scheduler state."""

    override_lr_on_resume: bool = False
    reset_scheduler_on_resume: bool = False


@dataclass
class OptimizationConfig:
    """Optimizer, scheduler, and gradient update configuration."""

    optimizer: OptimizerSettings = field(default_factory=OptimizerSettings)
    scheduler: SchedulerSettings = field(default_factory=SchedulerSettings)
    resume_override: ResumeOverrideConfig = field(default_factory=ResumeOverrideConfig)
    max_epochs: int = 1
    max_steps: int = -1
    gradient_accumulation_steps: int = 1
    gradient_clip_val: float = 1.0
    train_micro_batch_size: int = 1
    eval_micro_batch_size: int = 1

    router_bias_enabled: bool = True
    router_bias_update_rate: float = 1.0e-3
    router_bias_freeze_at_end_fraction: float = 0.0


@dataclass
class LoggingConfig:
    """Experiment logging and sample inspection configuration."""

    project: str = "open-r1-lightning"
    run_name: str = "experiment"
    log_every_n_steps: int = 10
    enable_wandb: bool = False
    enable_csv: bool = True
    sample_prompts: list[str] = field(default_factory=list)
    sample_every_n_steps: int = 0
    sample_max_token: int = 128


@dataclass
class CheckpointConfig:
    """Model checkpointing configuration."""

    dirpath: str = "outputs"
    monitor: str = "train/loss"
    mode: Literal["min", "max"] = "min"
    save_top_k: int = 3
    save_last: bool = True
    every_n_train_steps: Optional[int] = 500
    save_pt_format: bool = True


@dataclass
class EarlyStoppingConfig:
    """Early stopping behavior for monitored metrics."""

    enabled: bool = False
    monitor: Optional[str] = None
    mode: Optional[Literal["min", "max"]] = None
    patience: int = 3
    min_delta: float = 0.0
    check_finite: bool = True
    stopping_threshold: Optional[float] = None
    divergence_threshold: Optional[float] = None
    verbose: bool = False


@dataclass
class TensorParallelConfig:
    """Tensor parallel plan configuration for PyTorch DTensor parallel APIs."""

    enabled: bool = False
    plan: Literal["auto", "none", "default", "config"] = "auto"
    sequence_parallel: bool = False
    loss_parallel: bool = False
    plan_overrides: dict[str, str] = field(default_factory=dict)


@dataclass
class ExpertParallelConfig:
    """Expert parallel plan configuration for MoE models."""

    plan: Literal["auto", "none", "default", "config"] = "auto"
    plan_overrides: dict[str, str] = field(default_factory=dict)
    implementation: str = "auto"


@dataclass
class DistributedConfig:
    """Distributed strategy configuration for Lightning."""

    strategy: Literal["auto", "ddp", "fsdp2", "model_parallel"] = "auto"
    devices: list[int] | str | int = "auto"
    num_nodes: int = 1
    accelerator: Literal["auto", "gpu", "cpu"] = "auto"
    sync_batchnorm: bool = False
    data_parallel_size: int | str = "auto"
    data_parallel_replicate_size: int = 1
    tensor_parallel_size: int | str = "auto"
    expert_parallel_size: int = 1
    find_unused_parameters: bool = False
    gradient_as_bucket_view: bool = True
    fsdp_cpu_offload: bool = False
    fsdp_reshard_after_forward: Literal["always", "never", "default"] = "default"
    fsdp_forward_prefetch: bool = True
    fsdp_backward_prefetch: bool = True
    fsdp_fully_shard_kwargs: dict[str, Any] = field(default_factory=dict)
    tensor_parallel: TensorParallelConfig = field(default_factory=TensorParallelConfig)
    expert_parallel: ExpertParallelConfig = field(default_factory=ExpertParallelConfig)
    model_parallel_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class LigerConfig:
    """Liger kernel configuration."""

    enabled: bool = False
    enable_patch_model: bool = True
    enable_liger_ce: bool = True
    enable_liger_dpo: bool = True
    enable_liger_grpo: bool = True
    compiled: bool = True
    kernel_config: dict[str, Any] = field(default_factory=dict)

    def patch_model_enabled(self) -> bool:
        return self.enabled and self.enable_patch_model

    def liger_ce_enabled(self) -> bool:
        return self.enabled and self.enable_liger_ce

    def liger_dpo_enabled(self) -> bool:
        return self.enabled and self.enable_liger_dpo

    def liger_grpo_enabled(self) -> bool:
        return self.enabled and self.enable_liger_grpo


@dataclass
class TrainingBaseConfig:
    """Top-level configuration consumed by Lightning entrypoints."""

    seed: int = 42
    val_check_interval: int = 500
    task: Literal["sft", "grpo", "pretrain", "dpo"] = "sft"
    output_dir: str = "outputs/default"
    liger_kernel: LigerConfig = field(default_factory=LigerConfig)
    precision: PrecisionConfig = field(default_factory=PrecisionConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)

    def to_dict(self) -> dict[str, Any]:
        """Convert nested dataclasses to a serializable dictionary."""

        return asdict(self)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainingBaseConfig":
        """Load configuration from a YAML file."""

        from lightning_grpo.utils.config import load_yaml_config
        raw_config = load_yaml_config(path)

        return dacite.from_dict(
            data_class=cls,
            data=raw_config,
            config=DaciteConfig(
                cast=[tuple],
                strict=False,
            )
        )
