from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any, Optional
import torch.nn as nn
import torch

class BaseArchitectureHandler(ABC):
    # abstract base class for MoE architecture handlers
    def __init__(self):
        self.config = None

    def set_config(self, config):
        self.config = config

    @abstractmethod
    def can_handle(self, module_name: str, module: nn.Module) -> bool:
        pass

    @abstractmethod
    def get_num_experts(self) -> int:
        pass

    @abstractmethod
    def get_hidden_dim(self, module: nn.Module) -> int:
        pass

    @abstractmethod
    def get_expert_dim(self, module: nn.Module) -> int:
        pass

    @abstractmethod
    def get_default_top_k(self) -> int:
        pass

    @abstractmethod
    def parse_router_output(self, output: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        pass

    @abstractmethod
    def compute_confidence(self, output: Any, routing_weights: torch.Tensor) -> float:
        pass

    @abstractmethod
    def get_wrapper_type(self) -> str:
        pass

    @abstractmethod
    def get_specs(self) -> Dict[str, Any]:
        pass