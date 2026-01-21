import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from profiler_v2 import MOEProfiler, selectors

def main():
    model_name = "allenai/OLMoE-1B-7B-0924-Instruct"
    
    print(f"Loading {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    profiler = MOEProfiler(model, selection_fn=selectors.kneedle_selector, use_cuda_events=True)
    
    prompt = "Write a short story about a robot:"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    print("\nGenerating with kneedle selector...")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=100)
    
    print("\nGenerated text:")
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
    
    print("\n" + profiler.generate_report())
    
    df = profiler.get_metrics_df()
    if len(df) > 0:
        print("\nK distribution statistics:")
        print(f"Mean k: {df['k_avg'].mean():.2f}")
        print(f"Std k: {df['k_avg'].std():.2f}")
        print(f"Min k: {df['k_avg'].min():.2f}")
        print(f"Max k: {df['k_avg'].max():.2f}")

if __name__ == "__main__":
    main()