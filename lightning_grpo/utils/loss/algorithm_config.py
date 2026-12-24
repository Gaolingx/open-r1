from dataclasses import dataclass, field
from typing import Any


@dataclass
class PolicyLossSubConfig:
    dro_beta: float = 0.1
    clip_cov_ratio: float = 2.0e-4
    clip_cov_lb: float = 1.0
    clip_cov_ub: float = 5.0
    kl_cov_ratio: float = 2.0e-4
    ppo_kl_coef: float = 1.0


@dataclass
class ActorConfig:
    clip_ratio: float = 0.2
    clip_ratio_low: float | None = None
    clip_ratio_high: float | None = None
    clip_ratio_c: float = 3.0
    gamma: float = 1.0
    tau_pos: float = 1.0
    tau_neg: float = 1.0
    global_batch_info: dict[str, Any] = field(default_factory=dict)
    policy_loss: PolicyLossSubConfig = field(default_factory=PolicyLossSubConfig)
    extra: dict[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        value = self.extra.get(key, getattr(self, key, None))
        return default if value is None else value
