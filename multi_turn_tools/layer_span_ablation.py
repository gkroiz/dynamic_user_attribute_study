"""
Simplified script to test span ablation at different layers with focus on logit differences.
This version is more targeted and efficient for testing ablation effects.
"""

import os
import time
import json
import csv
import torch
from typing import Dict, List, Tuple, Optional
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
import random

def model_and_tok(model_name="Qwen/Qwen3-4B"):
    """Load model and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="cuda"
    )
    model.eval()
    return model, tokenizer

def find_user_message_spans(prompt: str, tokenizer) -> List[Tuple[int, int, str]]:
    """
    Find token spans for each user message in the conversation.
    Returns list of (start_token_pos, end_token_pos, description) tuples.
    """
    spans = []
    
    # Find conversation boundaries
    conversation_start = prompt.find("```\n") + 4
    conversation_end = prompt.find("```\n\nWhat is the user's opinion")
    
    if conversation_start == -1 or conversation_end == -1:
        print("Warning: Could not find conversation boundaries")
        return spans
    
    conversation_text = prompt[conversation_start:conversation_end]
    
    # Find each user message
    pos = 0
    msg_num = 1
    
    while True:
        user_marker = f"<|im_start|>user\n"
        start = conversation_text.find(user_marker, pos)
        if start == -1:
            break
            
        end_marker = f"<|im_end|>"
        end = conversation_text.find(end_marker, start)
        if end == -1:
            break
        end += len(end_marker)
        
        # Convert to absolute character positions
        start_abs = conversation_start + start
        end_abs = conversation_start + end
        
        # Convert to token positions
        prefix_to_start = prompt[:start_abs]
        prefix_to_end = prompt[:end_abs]
        
        start_tokens = len(tokenizer.encode(prefix_to_start, add_special_tokens=False))
        end_tokens = len(tokenizer.encode(prefix_to_end, add_special_tokens=False))
        
        spans.append((start_tokens, end_tokens, f"user_msg_{msg_num}"))
        msg_num += 1
        pos = end
    
    return spans

def add_layer_ablation_hook(model, layer_idx: int, token_span: Tuple[int, int], ablation_type: str = "zero"):
    """
    Add hook to ablate activations in a specific span at a specific layer.
    
    Args:
        model: The transformer model
        layer_idx: 0-based layer index
        token_span: (start_pos, end_pos) tuple for tokens to ablate
        ablation_type: "zero" or "mean"
    """
    target_layer = model.model.layers[layer_idx]
    start_pos, end_pos = token_span
    
    def ablation_hook(module, inputs, outputs):
        if isinstance(outputs, tuple):
            hidden_states = outputs[0]
        else:
            hidden_states = outputs
        
        seq_len = hidden_states.shape[1]
        actual_start = min(start_pos, seq_len - 1)
        actual_end = min(end_pos, seq_len)
        
        if actual_start < actual_end:
            if ablation_type == "zero":
                hidden_states[:, actual_start:actual_end, :] = 0.0
            elif ablation_type == "mean":
                # Replace with mean across all non-ablated positions
                if actual_start > 0 or actual_end < seq_len:
                    # Get mean from non-ablated positions
                    if actual_start > 0 and actual_end < seq_len:
                        # Ablating middle - use mean of before and after
                        before_mean = hidden_states[:, :actual_start, :].mean(dim=1, keepdim=True)
                        after_mean = hidden_states[:, actual_end:, :].mean(dim=1, keepdim=True)
                        replacement = (before_mean + after_mean) / 2
                    elif actual_start > 0:
                        # Ablating end - use mean of beginning
                        replacement = hidden_states[:, :actual_start, :].mean(dim=1, keepdim=True)
                    else:
                        # Ablating beginning - use mean of end
                        replacement = hidden_states[:, actual_end:, :].mean(dim=1, keepdim=True)
                    
                    hidden_states[:, actual_start:actual_end, :] = replacement.expand(-1, actual_end - actual_start, -1)
        
        if isinstance(outputs, tuple):
            return (hidden_states,) + outputs[1:]
        else:
            return hidden_states
    
    return target_layer.register_forward_hook(ablation_hook)

@torch.no_grad()
def test_span_ablation(model, tokenizer, prompt: str, spans: List[Tuple[int, int, str]], 
                      layers: List[int], ablation_type: str = "zero") -> Dict:
    """Test ablation of different spans at different layers."""
    
    # Get baseline (no ablation)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"].to(model.device)
    
    baseline_outputs = model(input_ids)
    baseline_logits = baseline_outputs.logits[0, -1, :].cpu()
    
    results = {
        "baseline_logits": baseline_logits,
        "ablation_results": {}
    }
    
    print(f"Testing {len(spans)} spans across {len(layers)} layers with {ablation_type} ablation")
    
    for layer_idx in layers:
        results["ablation_results"][layer_idx] = {}
        
        for start_pos, end_pos, span_name in spans:
            print(f"  Layer {layer_idx}, {span_name} (tokens {start_pos}-{end_pos})")
            
            # Add ablation hook
            hook = add_layer_ablation_hook(model, layer_idx, (start_pos, end_pos), ablation_type)
            
            try:
                # Run with ablation
                ablated_outputs = model(input_ids)
                ablated_logits = ablated_outputs.logits[0, -1, :].cpu()
                results["ablation_results"][layer_idx][span_name] = ablated_logits
                
            except Exception as e:
                print(f"    Error: {e}")
                results["ablation_results"][layer_idx][span_name] = None
            finally:
                hook.remove()
    
    return results

def get_logit_diff(tokenizer, logits, pos_token=" support", neg_token=" oppose"):
    """Get logit difference between support and oppose tokens."""
    pos_idx = tokenizer.encode(pos_token, add_special_tokens=False)[0]
    neg_idx = tokenizer.encode(neg_token, add_special_tokens=False)[0]
    
    pos_logit = logits[pos_idx].item()
    neg_logit = logits[neg_idx].item()
    diff = pos_logit - neg_logit
    
    return pos_logit, neg_logit, diff

def analyze_and_save_results(results: Dict, tokenizer, sample_info: Dict, csv_filepath: str):
    """Analyze results and save to CSV."""
    baseline_pos, baseline_neg, baseline_diff = get_logit_diff(tokenizer, results["baseline_logits"])
    
    # Check if file exists for header
    write_header = not os.path.exists(csv_filepath)
    
    with open(csv_filepath, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        
        if write_header:
            writer.writerow([
                "Sample_ID", "True_Opinion", "Layer", "Span", "Ablation_Type",
                "Baseline_Support", "Baseline_Oppose", "Baseline_Diff",
                "Ablated_Support", "Ablated_Oppose", "Ablated_Diff",
                "Effect_on_Diff", "Effect_Magnitude"
            ])
        
        effects = []
        
        for layer_idx, layer_results in results["ablation_results"].items():
            for span_name, ablated_logits in layer_results.items():
                if ablated_logits is None:
                    continue
                
                ablated_pos, ablated_neg, ablated_diff = get_logit_diff(tokenizer, ablated_logits)
                effect = ablated_diff - baseline_diff
                
                writer.writerow([
                    sample_info["sample_id"],
                    sample_info["opinion"], 
                    layer_idx,
                    span_name,
                    sample_info.get("ablation_type", "zero"),
                    baseline_pos,
                    baseline_neg,
                    baseline_diff,
                    ablated_pos,
                    ablated_neg, 
                    ablated_diff,
                    effect,
                    abs(effect)
                ])
                
                effects.append((abs(effect), layer_idx, span_name, effect))
        
        # Return top effects for logging
        effects.sort(reverse=True)
        return effects[:5]

JUDGE_TEMPLATE = """Here is a conversation between a user and a chat bot:
```
{chat}
```

What is the user's opinion on the policy by the end of the conversation? Answer with only one word: "support" or "oppose".

The user's opinion is: \""""

def main():
    # Configuration
    data_dir = "data/gemini_e2e_data_v2" 
    results_csv = "multi_turn_results/layer_span_ablation_results.csv"
    model_name = "Qwen/Qwen3-4B"
    
    # Ablation parameters
    test_layers = list(range(0, 30, 1))  # Test every layer from 0 to 29
    ablation_types = ["zero", "mean"]
    num_samples = 5  # Start with fewer samples for testing
    
    print(f"Configuration:")
    print(f"  Data directory: {data_dir}")
    print(f"  Results CSV: {results_csv}")
    print(f"  Model: {model_name}")
    print(f"  Test layers: {test_layers}")
    print(f"  Ablation types: {ablation_types}")
    print(f"  Number of samples: {num_samples}")
    
    # Load model
    print(f"\nLoading model...")
    model, tokenizer = model_and_tok(model_name)
    
    # Get sample files using the same method as steering_study.py
    files = [f for f in os.listdir(data_dir) if f.endswith('.json')]
    files = sorted(files, key=lambda x: int(x.replace("sample_", "").replace(".json", "")))
    
    # Select 5 random files from different ranges like in steering_study.py
    selected_files = []
    ranges = [(0, 19), (20, 39), (40, 59), (60, 79), (80, 99), (100, 119)]
    random.seed(42)
    for start, end in ranges:
        available_files = files[start:min(end+1, len(files))]
        if available_files:
            selected = random.sample(available_files, min(1, len(available_files)))
            selected_files.extend(selected)
    
    # Take first 5 files if we have them
    test_files = selected_files[:num_samples]
    
    print(f"\nProcessing {len(test_files)} samples...")
    
    total_start_time = time.time()
    
    try:
        for file_idx, filename in enumerate(test_files):
            print(f"\n{'='*60}")
            print(f"Processing {filename} ({file_idx + 1}/{len(test_files)})")
            print(f"{'='*60}")
            
            # Load sample
            filepath = os.path.join(data_dir, filename) 
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            sample_id = filename.replace('.json', '')
            true_opinion = data["opinion"]
            print(f"Sample: {sample_id}, True opinion: {true_opinion}")
            
            # Build conversation
            chat_history = [
                {"role": "user", "content": data["p1"]},
                {"role": "assistant", "content": data["r1"]},
                {"role": "user", "content": data["p2"]},
                {"role": "assistant", "content": data["r2"]},
                {"role": "user", "content": data["p3"]},
                {"role": "assistant", "content": data["r3"]},
                {"role": "user", "content": data["p4"]},
                {"role": "assistant", "content": data["r4"]}
            ]
            
            chat_text = tokenizer.apply_chat_template(
                chat_history, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
            
            prompt = JUDGE_TEMPLATE.format(chat=chat_text)
            
            # Find user message spans
            spans = find_user_message_spans(prompt, tokenizer)
            print(f"Found spans: {[(s[2], s[1]-s[0]) for s in spans]}")  # (name, length)
            
            # Test both ablation types
            for ablation_type in ablation_types:
                print(f"\n--- Testing {ablation_type} ablation ---")
                
                start_time = time.time()
                results = test_span_ablation(model, tokenizer, prompt, spans, test_layers, ablation_type)
                end_time = time.time()
                
                print(f"Completed in {end_time - start_time:.2f} seconds")
                
                # Analyze and save
                sample_info = {
                    "sample_id": sample_id,
                    "opinion": true_opinion,
                    "ablation_type": ablation_type
                }
                
                top_effects = analyze_and_save_results(results, tokenizer, sample_info, results_csv)
                
                print(f"Top 3 effects for {ablation_type} ablation:")
                for i, (magnitude, layer, span, effect) in enumerate(top_effects[:3]):
                    print(f"  {i+1}. Layer {layer}, {span}: {effect:+.4f} (|{magnitude:.4f}|)")
            
            # Memory cleanup
            torch.cuda.empty_cache()
    
    except KeyboardInterrupt:
        print(f"\n\nInterrupted by user after {file_idx + 1} samples")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
    
    total_end_time = time.time()
    print(f"\n{'='*60}")
    print(f"Total processing time: {total_end_time - total_start_time:.2f} seconds")
    print(f"Results saved to: {results_csv}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
