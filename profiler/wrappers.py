import torch
import torch.nn as nn
import time
from typing import Optional, Callable, Tuple, Any
from .metrics import Metrics
from .architectures.base import BaseArchitectureHandler

class RouterWrapper(nn.Module):
    # router wrapper that adapts to different MoE architectures
    def __init__(
        self,
        module: nn.Module,
        handler: BaseArchitectureHandler,
        selection_fn: Optional[Callable] = None,
        warmup_steps: int = 5,
        sampling_rate: int = 1,
        name: Optional[str] = None,
    ):
        super().__init__()
        self.wrapped_module = module
        self.handler = handler
        self.selection_fn = selection_fn
        self.warmup_steps = warmup_steps
        self.sampling_rate = sampling_rate
        self.name = name

        self.wrapper_type = handler.get_wrapper_type()
        self.num_experts = handler.get_num_experts()
        self.hidden_dim = handler.get_hidden_dim(module)
        self.expert_dim = handler.get_expert_dim(module)
        self.default_top_k = handler.get_default_top_k()

        self.metrics = Metrics()
        self.metrics.initialize_expert_loads(self.num_experts)
        self.enabled = True
        self.current_step = 0

        try:
            module_device = next(module.parameters()).device
            self.metrics.set_device(module_device)
        except StopIteration:
            self.metrics.set_device('cuda:0')

        self.use_cuda_events = torch.cuda.is_available()
        if self.use_cuda_events:
            self.start_event = torch.cuda.Event(enable_timing=True)
            self.end_event = torch.cuda.Event(enable_timing=True)

        self.save_logits = False
        self.raw_logits = []

        if self.wrapper_type == 'block':
            self._cache_expert_modules()

    def _cache_expert_modules(self):
        # cache references to expert modules for block-level wrapping
        if hasattr(self.wrapped_module, 'experts'):
            self.experts = self.wrapped_module.experts
        else:
            self.experts = None

        if hasattr(self.wrapped_module, 'gate'):
            self.gate = self.wrapped_module.gate
        else:
            self.gate = None

    def forward(self, hidden_states, *args, **kwargs):
        # forward pass with profiling
        if not self.enabled:
            return self.wrapped_module(hidden_states, *args, **kwargs)

        self.current_step += 1
        should_profile = (self.current_step % self.sampling_rate == 0)

        if not should_profile:
            return self.wrapped_module(hidden_states, *args, **kwargs)

        if self.use_cuda_events:
            self.start_event.record()
        start_time = time.perf_counter()

        if self.wrapper_type == 'gate':
            output = self._forward_gate(hidden_states, *args, **kwargs)
        else:
            output = self._forward_block(hidden_states, *args, **kwargs)

        if self.use_cuda_events:
            self.end_event.record()
            torch.cuda.synchronize()
            latency = self.start_event.elapsed_time(self.end_event)
        else:
            latency = (time.perf_counter() - start_time) * 1000

        self.metrics.latency_ms.append(latency)
        self.metrics.timestamps.append(time.time())

        if torch.cuda.is_available():
            memory_mb = torch.cuda.memory_allocated() / 1024 / 1024
            self.metrics.memory_mb.append(memory_mb)

        return output

    def _forward_gate(self, hidden_states, *args, **kwargs):
        # forward pass for gate-only wrapping
        gate_output = self.wrapped_module(hidden_states, *args, **kwargs)

        if self.save_logits:
            if isinstance(gate_output, tuple):
                logits = gate_output[0]
            else:
                logits = gate_output

            self.raw_logits.append({
                'logits': logits.detach().cpu(),
                'shape': tuple(hidden_states.shape),
                'step': self.current_step
            })

        routing_weights, expert_indices = self.handler.parse_router_output(gate_output)

        if self.selection_fn is not None:
            try:
                if isinstance(gate_output, tuple):
                    routing_probs = routing_weights
                else:
                    routing_probs = torch.nn.functional.softmax(gate_output, dim=-1)

                custom_weights, custom_indices = self.selection_fn(
                    routing_probs, expert_indices, hidden_states, self
                )

                if custom_weights is not None and custom_indices is not None:
                    routing_weights = custom_weights
                    expert_indices = custom_indices
            except Exception as e:
                print(f"Warning: Custom selector failed: {e}. Using default routing.")

        self._collect_metrics(hidden_states, routing_weights, expert_indices, gate_output)
        return gate_output

    def _forward_block(self, hidden_states, *args, **kwargs):
        # forward pass for full block wrapping
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_flat = hidden_states.view(-1, hidden_dim)

        gate_logits = self.gate(hidden_flat)

        if self.save_logits:
            self.raw_logits.append({
                'logits': gate_logits.detach().cpu(),
                'shape': tuple(hidden_states.shape),
                'step': self.current_step
            })

        routing_weights, expert_indices = self.handler.parse_router_output(gate_logits)

        if self.selection_fn is None:
            self._collect_metrics(hidden_flat, routing_weights, expert_indices, gate_logits)
            return self.wrapped_module(hidden_states, *args, **kwargs)

        try:
            routing_probs = torch.nn.functional.softmax(gate_logits, dim=-1)
            custom_weights, custom_indices = self.selection_fn(
                routing_probs, expert_indices, hidden_flat, self
            )

            if custom_weights is not None and custom_indices is not None:
                routing_weights = custom_weights
                expert_indices = custom_indices
        except Exception as e:
            print(f"Warning: Custom selector failed: {e}. Using default routing.")

        self._collect_metrics(hidden_flat, routing_weights, expert_indices, gate_logits)

        num_tokens = hidden_flat.shape[0]
        final_hidden_states = torch.zeros(
            (num_tokens, hidden_dim),
            dtype=hidden_flat.dtype,
            device=hidden_flat.device
        )

        for expert_idx in range(self.num_experts):
            expert_mask = (expert_indices == expert_idx)
            token_positions, k_indices = torch.where(expert_mask)

            if len(token_positions) == 0:
                continue

            expert_input = hidden_flat[token_positions]
            expert_weights = routing_weights[token_positions, k_indices]
            expert_output = self.experts[expert_idx](expert_input)
            weighted_output = expert_output * expert_weights[:, None]
            final_hidden_states.index_add_(0, token_positions, weighted_output.to(hidden_flat.dtype))

        output = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)
        router_logits = gate_logits.view(batch_size, sequence_length, -1)

        return output, router_logits

    def _collect_metrics(
        self,
        hidden_states: torch.Tensor,
        routing_weights: torch.Tensor,
        expert_indices: torch.Tensor,
        gate_output: Any
    ):
        expert_indices_flat = expert_indices.reshape(-1, expert_indices.shape[-1])
        k_per_token_list = []
        for token_experts in expert_indices_flat:
            active_k = (token_experts >= 0).sum().item()
            k_per_token_list.append(active_k)

        self.metrics.k_distribution.append(k_per_token_list)
        avg_k = sum(k_per_token_list) / len(k_per_token_list) if len(k_per_token_list) > 0 else 0
        self.metrics.k_per_token.append(avg_k)

        num_tokens = hidden_states.shape[0]
        router_flops = 2 * num_tokens * self.hidden_dim * self.num_experts
        expert_flops = sum(
            k * (2 * self.hidden_dim * self.expert_dim + 2 * self.expert_dim * self.hidden_dim)
            for k in k_per_token_list
        )
        total_flops = router_flops + expert_flops

        self.metrics.flops_per_token.append(total_flops / num_tokens)
        self.metrics.router_flops_per_token.append(router_flops / num_tokens)
        self.metrics.expert_flops_per_token.append(expert_flops / num_tokens)

        for token_experts in expert_indices_flat:
            for expert_id in token_experts:
                expert_id = int(expert_id.item())
                if expert_id >= 0:
                    if expert_id not in self.metrics.expert_loads:
                        self.metrics.expert_loads[expert_id] = 0
                    self.metrics.expert_loads[expert_id] += 1

        active_experts = len(set(
            int(idx.item()) for idx in expert_indices_flat.flatten() if idx >= 0
        ))
        self.metrics.active_experts.append(active_experts)

        confidence = self.handler.compute_confidence(gate_output, routing_weights)
        self.metrics.router_confidence.append(confidence)

        self.metrics.step_count += 1

    def get_metrics_df(self):
        return self.metrics.to_df()

    def reset_metrics(self):
        old_device = self.metrics.device
        self.metrics = Metrics()
        self.metrics.initialize_expert_loads(self.num_experts)
        self.metrics.set_device(old_device)
        self.current_step = 0

    def enable(self):
        self.enabled = True

    def disable(self):
        self.enabled = False