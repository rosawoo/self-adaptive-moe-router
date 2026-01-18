import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from profiler_v2 import MOEProfiler, selectors

def run_with_selector(model, tokenizer, prompt, selector_fn, selector_name):
    profiler = MOEProfiler(model, selection_fn=selector_fn, use_cuda_events=True)
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=50)
    
    summary = profiler.get_summary()
    return {
        'selector': selector_name,
        'k_mean': summary.get('k_mean', 0),
        'flops_mean': summary.get('flops_total_mean', 0),
        'latency_mean': summary.get('latency_mean_ms', 0),
    }

def main():
    model_name = "allenai/OLMoE-1B-7B-0924-Instruct"
    
    print(f"Loading {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    prompt = "What is machine learning?"
    
    selectors_to_test = [
        (None, "Default (top-8)"),
        (selectors.kneedle_selector, "Kneedle"),
        (lambda *args, **kwargs: selectors.topk_selector(*args, k=4, **kwargs), "Top-4"),
        (lambda *args, **kwargs: selectors.cumsum_selector(*args, mass_threshold=0.9, **kwargs), "Cumsum-0.9"),
    ]
    
    results = []
    for selector_fn, name in selectors_to_test:
        print(f"\nTesting {name}...")
        result = run_with_selector(model, tokenizer, prompt, selector_fn, name)
        results.append(result)
        print(f" k_mean: {result['k_mean']:.2f}")
        print(f" FLOPs: {result['flops_mean']:.2e}")
        print(f" Latency: {result['latency_mean']:.2f}ms")
    
    print("Comparison Summary:")
    for r in results:
        print(f"{r['selector']:15s} | k={r['k_mean']:.2f} | "
              f"FLOPs={r['flops_mean']:.2e} | Latency={r['latency_mean']:.2f}ms")

if __name__ == "__main__":
    main()