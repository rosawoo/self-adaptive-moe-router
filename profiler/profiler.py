import torch
import torch.nn as nn
import pandas as pd
from typing import Optional, Callable, List
from .architectures import detect_architecture
from .wrappers import RouterWrapper
from .metrics import get_metrics_summary


class MOEProfiler:
    """Main profiler for MoE models with architecture auto-detection."""

    def __init__(
        self,
        model: nn.Module,
        selection_fn: Optional[Callable] = None,
        warmup_steps: int = 5,
        sampling_rate: int = 1,
        use_cuda_events: bool = True,
        enable_multi_gpu: bool = True,
    ):
        self.model = model
        self.selection_fn = selection_fn
        self.warmup_steps = warmup_steps
        self.sampling_rate = sampling_rate
        self.use_cuda_events = use_cuda_events
        self.enable_multi_gpu = enable_multi_gpu

        self.wrappers: List[RouterWrapper] = []
        self.architecture_info = {}
        self.device_map = {}

        self._detect_device_map()
        self._wrap_moe_modules()

    def _detect_device_map(self):
        """Detect which devices modules are on for multi-GPU support."""
        if not self.enable_multi_gpu:
            return

        unique_devices = set()
        for name, module in self.model.named_modules():
            try:
                device = next(module.parameters()).device
                self.device_map[name] = device
                unique_devices.add(str(device))
            except StopIteration:
                continue

        if len(unique_devices) > 1:
            print(f"Multi-GPU setup detected: {len(unique_devices)} devices")
            print(f"Devices: {sorted(unique_devices)}")
            for device_str in sorted(unique_devices):
                modules_on_device = [name for name, dev in self.device_map.items() 
                                    if str(dev) == device_str]
                print(f"  {device_str}: {len(modules_on_device)} modules")

    def _wrap_moe_modules(self):
        """Scan model and wrap MoE modules with appropriate wrappers."""
        print("Scanning model for MoE modules...")

        for name, module in list(self.model.named_modules()):
            if name == '':
                continue

            if isinstance(module, RouterWrapper):
                continue

            try:
                model_config = getattr(self.model, 'config', None)
                handler = detect_architecture(name, module, model_config)

                print(f"Found MoE module: {name}")
                print(f"  Type: {type(module).__name__}")
                print(f"  Architecture: {handler.get_specs()['architecture']}")
                print(f"  Wrapper type: {handler.get_wrapper_type()}")
                print(f"  Num experts: {handler.get_num_experts()}")
                print(f"  Hidden dim: {handler.get_hidden_dim(module)}")
                print(f"  Expert dim: {handler.get_expert_dim(module)}")
                print(f"  Default top-k: {handler.get_default_top_k()}")

                wrapper = RouterWrapper(
                    module=module,
                    handler=handler,
                    selection_fn=self.selection_fn,
                    warmup_steps=self.warmup_steps,
                    sampling_rate=self.sampling_rate,
                    name=name,
                )

                parent_name = '.'.join(name.split('.')[:-1])
                child_name = name.split('.')[-1]

                if parent_name:
                    parent = self.model.get_submodule(parent_name)
                else:
                    parent = self.model

                setattr(parent, child_name, wrapper)

                try:
                    if self.enable_multi_gpu and name in self.device_map:
                        module_device = self.device_map[name]
                    else:
                        module_device = next(self.model.parameters()).device
                    wrapper.to(module_device)
                except Exception:
                    pass

                self.wrappers.append(wrapper)
                self.architecture_info[name] = handler.get_specs()

            except ValueError:
                continue

        if len(self.wrappers) == 0:
            print("Warning: No MoE modules found in model!")
        else:
            print(f"\nSuccessfully wrapped {len(self.wrappers)} MoE modules")

    def get_metrics_df(self) -> pd.DataFrame:
        """Get combined metrics from all wrappers as a DataFrame."""
        all_dfs = []

        for i, wrapper in enumerate(self.wrappers):
            df = wrapper.get_metrics_df()
            if len(df) > 0:
                df['layer'] = i
                df['layer_name'] = wrapper.name
                all_dfs.append(df)

        if len(all_dfs) == 0:
            return pd.DataFrame()

        combined_df = pd.concat(all_dfs, ignore_index=True)
        return combined_df

    def get_summary(self) -> dict:
        """Get comprehensive summary statistics across all layers."""
        df = self.get_metrics_df()

        if len(df) == 0:
            return {"error": "No metrics collected yet"}

        summary = {}
        summary['flops_total_mean'] = df['flops_total'].mean()
        summary['flops_total_std'] = df['flops_total'].std()
        summary['flops_total_p50'] = df['flops_total'].median()
        summary['flops_total_p95'] = df['flops_total'].quantile(0.95)
        summary['flops_total_p99'] = df['flops_total'].quantile(0.99)

        summary['latency_mean_ms'] = df['latency_ms'].mean()
        summary['latency_std_ms'] = df['latency_ms'].std()
        summary['latency_p50_ms'] = df['latency_ms'].median()
        summary['latency_p95_ms'] = df['latency_ms'].quantile(0.95)
        summary['latency_p99_ms'] = df['latency_ms'].quantile(0.99)

        summary['k_mean'] = df['k_avg'].mean()
        summary['k_std'] = df['k_avg'].std()
        summary['k_min'] = df['k_avg'].min()
        summary['k_max'] = df['k_avg'].max()

        summary['active_experts_mean'] = df['active_experts'].mean()
        summary['active_experts_std'] = df['active_experts'].std()

        summary['router_confidence_mean'] = df['router_conf'].mean()
        summary['router_confidence_std'] = df['router_conf'].std()

        summary['total_layers'] = df['layer'].nunique()
        summary['total_steps'] = len(df)

        return summary

    def generate_report(self) -> str:
        """Generate a human-readable profiling report."""
        summary = self.get_summary()

        if 'error' in summary:
            return summary['error']

        report = []
        report.append("=" * 80)
        report.append("MoE Profiling Report")
        report.append("=" * 80)
        report.append("")

        report.append("Architecture Information:")
        for layer_name, info in self.architecture_info.items():
            report.append(f"  {layer_name}:")
            report.append(f"    Type: {info['architecture']}")
            report.append(f"    Experts: {info['num_experts']}")
            report.append(f"    Default top-k: {info['default_top_k']}")
            report.append(f"    Wrapper: {info['wrapper_type']}")
        report.append("")

        report.append("Performance Metrics:")
        report.append(f"  Total layers profiled: {summary['total_layers']}")
        report.append(f"  Total steps: {summary['total_steps']}")
        report.append("")

        report.append("FLOPs Statistics:")
        report.append(f"  Mean: {summary['flops_total_mean']:.2e}")
        report.append(f"  Std:  {summary['flops_total_std']:.2e}")
        report.append(f"  P50:  {summary['flops_total_p50']:.2e}")
        report.append(f"  P95:  {summary['flops_total_p95']:.2e}")
        report.append(f"  P99:  {summary['flops_total_p99']:.2e}")
        report.append("")

        report.append("Latency Statistics (ms):")
        report.append(f"  Mean: {summary['latency_mean_ms']:.2f}")
        report.append(f"  Std:  {summary['latency_std_ms']:.2f}")
        report.append(f"  P50:  {summary['latency_p50_ms']:.2f}")
        report.append(f"  P95:  {summary['latency_p95_ms']:.2f}")
        report.append(f"  P99:  {summary['latency_p99_ms']:.2f}")
        report.append("")

        report.append("Dynamic k Statistics:")
        report.append(f"  Mean k: {summary['k_mean']:.2f}")
        report.append(f"  Std k:  {summary['k_std']:.2f}")
        report.append(f"  Min k:  {summary['k_min']:.2f}")
        report.append(f"  Max k:  {summary['k_max']:.2f}")
        report.append("")

        report.append("Expert Utilization:")
        report.append(f"  Mean active experts per layer: {summary['active_experts_mean']:.2f}")
        report.append(f"  Std active experts:  {summary['active_experts_std']:.2f}")
        report.append("")

        report.append("Routing Confidence:")
        report.append(f"  Mean: {summary['router_confidence_mean']:.3f}")
        report.append(f"  Std:  {summary['router_confidence_std']:.3f}")
        report.append("")

        report.append("=" * 80)

        return "\n".join(report)

    def reset_metrics(self):
        """Reset metrics for all wrappers."""
        for wrapper in self.wrappers:
            wrapper.reset_metrics()

    def enable(self):
        """Enable profiling for all wrappers."""
        for wrapper in self.wrappers:
            wrapper.enable()

    def disable(self):
        """Disable profiling for all wrappers."""
        for wrapper in self.wrappers:
            wrapper.disable()

    def set_selection_fn(self, selection_fn: Callable):
        """Apply a selection function to all existing wrappers."""
        for wrapper in self.wrappers:
            wrapper.selection_fn = selection_fn
        self.selection_fn = selection_fn
        print(f"Applied selection function to {len(self.wrappers)} wrappers")

    def remove_selection_fn(self):
        # remove selection function from all wrappers
        for wrapper in self.wrappers:
            wrapper.selection_fn = None
        self.selection_fn = None
        print(f"Removed selection function from {len(self.wrappers)} wrappers")
