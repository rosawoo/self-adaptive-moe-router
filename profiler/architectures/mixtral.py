import torch
import torch.nn as nn
from typing import Tuple, Dict, Any
from .base import BaseArchitectureHandler

class MixtralHandler(BaseArchitectureHandler):
    def __init__(self):
        super().__init__()
        self.num_experts_default = 8
        self.default_top_k_default = 2
        self.hidden_dim_default = 4096
        self.expert_dim_default = 14336
        self.expert_dim_multiplier = 3.5

    def can_handle(self, module_name: str, module: nn.Module) -> bool:
        # detect Mixtral architecture
        module_type = type(module).__name__

        if 'mixtral' in module_type.lower():
            if hasattr(module, 'gate') and hasattr(module, 'experts'):
                return True

        if 'block_sparse_moe' in module_name.lower():
            if module_name.endswith('block_sparse_moe'):
                if hasattr(module, 'gate') and hasattr(module, 'experts'):
                    return True

        return False

    def get_num_experts(self) -> int:
        if self.config is not None and hasattr(self.config, 'num_local_experts'):
            return self.config.num_local_experts
        return self.num_experts_default

    def get_hidden_dim(self, module: nn.Module) -> int:
        if self.config is not None and hasattr(self.config, 'hidden_size'):
            return self.config.hidden_size
        if hasattr(module, 'in_features'):
            return module.in_features
        if hasattr(module, 'weight'):
            return module.weight.shape[1]
        return self.hidden_dim_default

    def get_expert_dim(self, module: nn.Module) -> int:
        if self.config is not None and hasattr(self.config, 'intermediate_size'):
            return self.config.intermediate_size
        hidden_dim = self.get_hidden_dim(module)
        if hidden_dim != self.hidden_dim_default:
            return int(hidden_dim * self.expert_dim_multiplier)
        return self.expert_dim_default

    def get_default_top_k(self) -> int:
        if self.config is not None and hasattr(self.config, 'num_experts_per_tok'):
            return self.config.num_experts_per_tok
        return self.default_top_k_default

    def parse_router_output(self, output: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        # parse Mixtral gate output (logits only)
        if isinstance(output, tuple):
            return output[0], output[1]

        router_logits = output
        routing_probs = torch.nn.functional.softmax(router_logits, dim=-1)

        top_k = self.get_default_top_k()
        routing_weights, expert_indices = torch.topk(
            routing_probs, top_k, dim=-1
        )

        return routing_weights, expert_indices

    def compute_confidence(self, output: Any, routing_weights: torch.Tensor) -> float:
        # compute routing confidence based on entropy
        if isinstance(output, tuple):
            router_logits = output[0]
        else:
            router_logits = output

        routing_probs = torch.nn.functional.softmax(router_logits, dim=-1)
        entropy = -(routing_probs * torch.log(routing_probs + 1e-10)).sum(dim=-1).mean()
        max_entropy = torch.log(torch.tensor(float(self.get_num_experts())))
        confidence = float(1.0 - (entropy / max_entropy).item())

        return confidence

    def get_wrapper_type(self) -> str:
        return 'block'

    def get_specs(self) -> Dict[str, Any]:
        return {
            'architecture': 'mixtral',
            'num_experts': self.get_num_experts(),
            'default_top_k': self.get_default_top_k(),
            'wrapper_type': 'block',
            'gate_output_format': 'logits',
            'hidden_dim_default': self.hidden_dim_default,
            'expert_dim_default': self.expert_dim_default,
            'expert_dim_multiplier': self.expert_dim_multiplier,
        }