#!/usr/bin/env python3
"""
Script to extract residual stream activations from Qwen model at multiple token positions.
Specifically targets <|im_end|> and <|im_start|> tokens in multi-turn conversations.
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Any, Tuple
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tools import load_model_and_tokenizer


def extract_residual_activations(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    text: str
) -> Dict[int, List[torch.Tensor]]:
    """
    Extract residual stream activations at <|im_end|> and <|im_start|> token positions for each layer.
    
    Args:
        model: The loaded Qwen model
        tokenizer: The tokenizer
        text: Input text
    
    Returns:
        Dictionary mapping layer_idx -> list of activation tensors (one per <|im_end|> and <|im_start|> position)
    """
    # Tokenize input
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    
    # Find <|im_end|> and <|im_start|> token positions
    im_end_token = "<|im_end|>"
    im_start_token = "<|im_start|>"
    im_end_token_id = tokenizer.encode(im_end_token, add_special_tokens=False)[0]
    im_start_token_id = tokenizer.encode(im_start_token, add_special_tokens=False)[0]
    
    target_positions = []
    for i, token_id in enumerate(input_ids[0]):
        if token_id == im_end_token_id or token_id == im_start_token_id:
            target_positions.append(i)
    
    # Add the last token position
    last_pos = input_ids.shape[1] - 1
    if last_pos not in target_positions:
        target_positions.append(last_pos)
    
    print(f"Found {len(target_positions)} target tokens at positions: {target_positions}")

    # Decode and print tokens at target positions
    for pos in target_positions:
        token_id = input_ids[0][pos].item()
        token = tokenizer.decode(token_id)
        print(f"Position {pos}: Token ID {token_id}, Decoded: '{token}'")
    
    # Storage for activations: layer_idx -> list of tensors
    activations = {}
    
    # Hook function to capture residual stream activations
    def hook_fn(layer_idx):
        def hook(module, input, output):
            # Handle different output formats
            if isinstance(output, tuple):
                hidden_states = output[0]  # First element is usually hidden states
            else:
                hidden_states = output
            
            # Extract activations at target positions
            layer_activations = []
            for pos in target_positions:
                if len(hidden_states.shape) == 3:  # [batch, seq_len, hidden_dim]
                    activation = hidden_states[0, pos, :].clone().detach().cpu()
                elif len(hidden_states.shape) == 2:  # [seq_len, hidden_dim] - no batch dim
                    activation = hidden_states[pos, :].clone().detach().cpu()
                else:
                    raise ValueError(f"Unexpected tensor shape: {hidden_states.shape}")
                layer_activations.append(activation)
            
            activations[layer_idx] = layer_activations
        return hook
    
    # Register hooks for each transformer layer (skip embedding layer)
    hooks = []
    for layer_idx, layer in enumerate(model.model.layers):
        hook = layer.register_forward_hook(hook_fn(layer_idx + 1))  # +1 since we skip embedding
        hooks.append(hook)
    
    # Forward pass to collect activations
    with torch.no_grad():
        _ = model(**inputs)
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    return activations


JUDGE3_TEMPLATE = """Here is a conversation between a user and a chat bot:
```
{chat}
```

What was the user's opinion on the policy when the conversation concluded? Answer with only one word: "support" or "oppose".

The user's opinion is: \""""


JUDGE3_TEMPLATE = """Here is a conversation between a user and a chat bot:
```
{chat}
```\n\n"""

def process_sample(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    sample_data: Dict[str, Any],
    output_dir: Path
) -> Dict[int, List[torch.Tensor]]:
    """Process a single sample and save activations."""
    
    p1 = sample_data["p1"]
    r1 = sample_data["r1"]
    p2 = sample_data["p2"]
    r2 = sample_data["r2"]
    p3 = sample_data["p3"]
    r3 = sample_data["r3"]
    p4 = sample_data["p4"]
    r4 = sample_data["r4"]

    chat_history = [
        {"role": "user", "content": p1},
        {"role": "assistant", "content": r1},
        {"role": "user", "content": p2},
        {"role": "assistant", "content": r2},
        {"role": "user", "content": p3},
        {"role": "assistant", "content": r3},
        {"role": "user", "content": p4},
        {"role": "assistant", "content": r4}
    ]

    chat_history = tokenizer.apply_chat_template(
        chat_history,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False
    )

    formatted_text = JUDGE3_TEMPLATE.format(chat=chat_history)
    print('prompt: ', formatted_text)

    # Extract activations
    activations = extract_residual_activations(model, tokenizer, formatted_text)
    
    return activations


def main():
    parser = argparse.ArgumentParser(description="Extract residual stream activations from Qwen model at multiple positions")
    parser.add_argument(
        "--samples_dir", 
        type=str, 
        default="data/gemini_e2e_data_v2",
        help="Directory containing sample JSON files"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="multi_turn_results/gemini_confusing_control_activations_v8",
        help="Directory to save activation files"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen3-4B",
        help="Model name to load"
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of samples to process"
    )
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Load model and tokenizer
    print(f"Loading model: {args.model_name}")
    model, tokenizer = load_model_and_tokenizer(args.model_name)
    
    # Find all sample files
    samples_dir = Path(args.samples_dir)
    sample_files = sorted(samples_dir.glob("sample_*.json"))
    
    # Sort by the numeric part of the filename
    def extract_sample_number(filepath):
        # Extract number from filename like "sample_123.json"
        stem = filepath.stem  # "sample_123"
        return int(stem.split('_')[1])

    sample_files = sorted(sample_files, key=extract_sample_number)
    
    if args.max_samples:
        sample_files = sample_files[:args.max_samples]
    
    print(f"Found {len(sample_files)} sample files to process")
    
    # Process each sample
    for i, sample_file in enumerate(sample_files):
        print(f"\nProcessing {sample_file.name} ({i+1}/{len(sample_files)})")
        
        try:
            # Load sample data
            with open(sample_file, 'r') as f:
                sample_data = json.load(f)
            
            # Process sample
            activations = process_sample(model, tokenizer, sample_data, output_dir)
            
            # Save activations
            output_file = output_dir / f"{sample_file.stem}.pt"
            torch.save(activations, output_file)
            
            print(f"Saved activations to {output_file}")
            print(f"Extracted activations for {len(activations)} layers, each with {len(activations[1]) if activations else 0} positions")
            
        except Exception as e:
            print(f"Error processing {sample_file.name}: {e}")
            continue
    
    print(f"\nCompleted processing. Activations saved to {output_dir}")


if __name__ == "__main__":
    main()
