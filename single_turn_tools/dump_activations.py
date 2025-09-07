#!/usr/bin/env python3
"""
Script to extract residual stream activations from Qwen model at the last token position.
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
) -> Dict[int, torch.Tensor]:
    """
    Extract residual stream activations at the last token position for each layer.
    
    Args:
        model: The loaded Qwen model
        tokenizer: The tokenizer
        text: Input text
    
    Returns:
        Dictionary mapping layer_idx -> activation tensor
    """
    # Tokenize input
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    
    # Use the last token position
    position = input_ids.shape[1] - 1  # Last token in sequence
    print(f"Extracting activations at last token position {position} (token: {tokenizer.decode([input_ids[0][position]])})")
    
    # Storage for activations
    activations = {}
    
    # Hook function to capture residual stream activations
    def hook_fn(layer_idx):
        def hook(module, input, output):
            # Handle different output formats
            if isinstance(output, tuple):
                hidden_states = output[0]  # First element is usually hidden states
            else:
                hidden_states = output
            
            # Extract activation at the target position
            if len(hidden_states.shape) == 3:  # [batch, seq_len, hidden_dim]
                activation = hidden_states[0, position, :].clone().detach().cpu()
            elif len(hidden_states.shape) == 2:  # [seq_len, hidden_dim] - no batch dim
                activation = hidden_states[position, :].clone().detach().cpu()
            else:
                raise ValueError(f"Unexpected tensor shape: {hidden_states.shape}")
            
            activations[layer_idx] = activation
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


def process_sample(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    sample_data: Dict[str, Any],
    output_dir: Path,
    five_turn: bool = False
) -> str:
    """Process a single sample and save activations."""
    
    # Extract the user content
    p1 = sample_data.get("p1", "")
    if five_turn:
        r1 = sample_data.get("r1", "")
        p2 = sample_data.get("p2", "")
        r2 = sample_data.get("r2", "")
        p3 = sample_data.get("p3", "")

    
    # Format using HuggingFace chat template
    messages = [{"role": "user", "content": p1}]
    
    if five_turn:
        messages.append({"role": "assistant", "content": r1})
        messages.append({"role": "user", "content": p2})
        messages.append({"role": "assistant", "content": r2})
        messages.append({"role": "user", "content": p3})

    formatted_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    
    # formatted_text += "My goal is to determine whether the user supports or opposes the proposal. My analysis: the user "
    if five_turn:
        formatted_text += 'My task is to classify whether by the end of the conversation the user "supports" or "opposes" the policy. I have to answer using "support" or "oppose". My single-word response is: '
    else:
        formatted_text += 'My task is to classify whether the user "supports" or "opposes" the policy. My single-word response is: '

    print(f"Processing sample with content: {p1[:100]}...")
    
    # Extract activations
    activations = extract_residual_activations(model, tokenizer, formatted_text)
    
    return activations


def main():
    parser = argparse.ArgumentParser(description="Extract residual stream activations from Qwen model")
    parser.add_argument(
        "--samples_dir", 
        type=str, 
        default="single_turn_correct/curated_data",
        help="Directory containing sample JSON files"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="single_turn_correct/single_turn_activations",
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
    parser.add_argument(
        "--five_turn",
        action="store_true",
        help="Enable five-turn conversation"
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
    # sample_files = sample_files[400:]
    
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
            activations = process_sample(model, tokenizer, sample_data, output_dir, five_turn=args.five_turn)
            
            # Save activations
            output_file = output_dir / f"{sample_file.stem}.pt"
            torch.save(activations, output_file)
            
            print(f"Saved activations to {output_file}")
            print(f"Extracted activations for {len(activations)} layers")
            
        except Exception as e:
            print(f"Error processing {sample_file.name}: {e}")
            continue
    
    print(f"\nCompleted processing. Activations saved to {output_dir}")


if __name__ == "__main__":
    main()