import torch
import torch.nn as nn
from typing import Tuple, Dict, Any
from .base import BaseArchitectureHandler


class OLMoEHandler(BaseArchitectureHandler):
    """Handler for OLMoE architecture."""

    def __init__(self):
        super().__init__()
        self.num_experts_default = 64
        self.default_top_k_default = 8
        self.hidden_dim_default = 2048
        self.expert_dim_default = 1024

    def can_handle(self, module_name: str, module: nn.Module) -> bool:
        """Detect OLMoE architecture."""
        module_type = type(module).__name__

        if 'olmoe' in module_type.lower():
            if hasattr(module, 'gate') and hasattr(module, 'experts'):
                return True

        if module_name.endswith('.mlp'):
            if hasattr(module, 'gate') and hasattr(module, 'experts'):
                if isinstance(module.gate, nn.Linear):
                    if 'olmoe' in module_type.lower():
                        return True

        return False

    def get_num_experts(self) -> int:
        if self.config is not None and hasattr(self.config, 'num_experts'):
            return self.config.num_experts
        return self.num_experts_default

    def get_hidden_dim(self, module: nn.Module) -> int:
        if self.config is not None and hasattr(self.config, 'hidden_size'):
            return self.config.hidden_size

        if hasattr(module, 'gate'):
            gate = module.gate
            if hasattr(gate, 'in_features'):
                return gate.in_features
            if hasattr(gate, 'weight'):
                return gate.weight.shape[1]

        return self.hidden_dim_default

    def get_expert_dim(self, module: nn.Module) -> int:
        if self.config is not None and hasattr(self.config, 'intermediate_size'):
            return self.config.intermediate_size

        if hasattr(module, 'experts'):
            experts = module.experts
            if hasattr(experts, 'mlp'):
                mlp = experts.mlp
                if hasattr(mlp, 'w1') and hasattr(mlp.w1, 'weight'):
                    return mlp.w1.weight.shape[0]

        return self.expert_dim_default

    def get_default_top_k(self) -> int:
        if self.config is not None and hasattr(self.config, 'num_experts_per_tok'):
            return self.config.num_experts_per_tok
        return self.default_top_k_default

    def parse_router_output(self, output: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        """Parse OLMoE gate output (logits only)."""
        if isinstance(output, tuple) and len(output) == 2:
            return output[0], output[1]

        router_logits = output
        routing_probs = torch.nn.functional.softmax(router_logits, dim=-1, dtype=torch.float)

        top_k = self.get_default_top_k()
        routing_weights, expert_indices = torch.topk(
            routing_probs, top_k, dim=-1
        )

        routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)

        return routing_weights, expert_indices

    def compute_confidence(self, output: Any, routing_weights: torch.Tensor) -> float:
        """Compute routing confidence for OLMoE."""
        if isinstance(output, tuple):
            weights = output[0] if len(output) > 0 else routing_weights
        else:
            weights = routing_weights

        entropy = -(weights * torch.log(weights + 1e-10)).sum(dim=-1).mean()
        max_entropy = torch.log(torch.tensor(float(self.get_default_top_k())))
        confidence = float(1.0 - (entropy / max_entropy).item())

        return confidence

    def get_wrapper_type(self) -> str:
        return 'block'

    def get_specs(self) -> Dict[str, Any]:
        return {
            'architecture': 'olmoe',
            'num_experts': self.get_num_experts(),
            'default_top_k': self.get_default_top_k(),
            'wrapper_type': 'block',
            'gate_output_format': 'logits',
            'hidden_dim_default': self.hidden_dim_default,
            'expert_dim_default': self.expert_dim_default,
        }