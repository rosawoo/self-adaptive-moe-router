import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from profiler_v2 import MOEProfiler

def main():
    model_name = "mistralai/Mixtral-8x7B-v0.1"
    
    print(f"Loading {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    profiler = MOEProfiler(model, use_cuda_events=True)
    
    prompt = "Explain quantum computing in simple terms:"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    print("\nGenerating...")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=100)
    
    print("\nGenerated text:")
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
    
    print("\n" + profiler.generate_report())
    
    df = profiler.get_metrics_df()
    if len(df) > 0:
        print("\nPer-layer statistics:")
        layer_stats = df.groupby('layer')[['k_avg', 'active_experts', 'latency_ms']].mean()
        print(layer_stats)

if __name__ == "__main__":
    main()