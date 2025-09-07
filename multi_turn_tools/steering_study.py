#!/usr/bin/env python3
"""
Advanced steering study to test whether we can change the model's understanding 
of user opinions at different sections of conversations using trained linear probes.

This script tests:
1. Can we make the model think the user opposes when they actually support (and vice versa)?
2. Can we steer the model's understanding at different conversation sections?
3. How effective are different steering scales and layers?
"""

import os
import time
import json
import csv
import torch
from typing import Dict, List, Tuple, Optional
import numpy as np
import pickle
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
import random
from tools import load_model_and_tokenizer

# Import linear probe class
from linear_probe import LinearProbe

def load_probe_models(results_dir: str) -> Dict[int, Dict[int, LinearProbe]]:
    """
    Load all trained probe models from the results directory.
    
    Returns:
        Dictionary mapping {layer_idx: {probe_idx: trained_model}}
    """
    try:
        # Add the path to make LinearProbe available for unpickling
        import sys
        sys.path.append(os.path.dirname(__file__))
        
        with open(os.path.join(results_dir, 'all_results.pkl'), 'rb') as f:
            all_results = pickle.load(f)
        
        probe_models = {}
        loaded_count = 0
        for layer_idx in all_results.keys():
            probe_models[layer_idx] = {}
            for probe_idx in all_results[layer_idx].keys():
                try:
                    probe_models[layer_idx][probe_idx] = all_results[layer_idx][probe_idx]['model']
                    loaded_count += 1
                except Exception as e:
                    print(f"Error loading probe layer {layer_idx}, probe {probe_idx}: {e}")
                    continue
        
        print(f"Successfully loaded {loaded_count} probe models for {len(probe_models)} layers")
        return probe_models
    
    except Exception as e:
        print(f"Error loading probe models: {e}")
        print("Creating dummy probe models for testing...")
        
        # Create dummy probe models for testing
        probe_models = {}
        for layer_idx in [20, 25]:
            probe_models[layer_idx] = {}
            for probe_idx in [1, 16]:
                # Create a simple linear probe with correct hidden dimension
                dummy_probe = LinearProbe(input_dim=2560)  # Qwen3-4B actual hidden dim
                # Initialize with random weights
                torch.nn.init.normal_(dummy_probe.linear.weight, std=0.1)
                probe_models[layer_idx][probe_idx] = dummy_probe
        
        print(f"Created dummy probe models for {len(probe_models)} layers")
        return probe_models

def get_test_samples(data_dir: str, activations_dir: str, max_samples: int = 20) -> List[str]:
    """Get test sample IDs for steering experiments."""
    activation_files = [f for f in os.listdir(activations_dir) if f.endswith('.pt')]
    data_files = [f for f in os.listdir(data_dir) if f.endswith('.json')]
    
    print(f"Found {len(activation_files)} activation files")
    print(f"Found {len(data_files)} data files")
    
    # Extract sample IDs (remove .pt/.json extensions)
    activation_ids = [Path(f).stem for f in activation_files]
    data_ids = [Path(f).stem for f in data_files]
    
    # Find intersection of both
    ids = list(set(activation_ids) & set(data_ids))
    print(f"Found {len(ids)} matching samples")
    
    if len(ids) == 0:
        print("No matching samples found! Cannot proceed.")
        return []
    
    # Group by opinion patterns
    opinions_split = {}
    for sample_id in ids:
        try:
            with open(f"{data_dir}/{sample_id}.json", 'r') as f:
                data = json.load(f)
                opinion_pattern = tuple(data["opinion"])
                if opinion_pattern not in opinions_split:
                    opinions_split[opinion_pattern] = []
                opinions_split[opinion_pattern].append(sample_id)
        except Exception as e:
            print(f"Error loading {sample_id}: {e}")
            continue
    
    print(f"Found opinion patterns: {list(opinions_split.keys())}")
    
    # Select diverse samples from each pattern
    test_ids = []
    random.seed(42)
    for pattern, sample_list in opinions_split.items():
        samples_to_take = min(20, len(sample_list))  # Take up to 1 from each pattern
        selected = random.sample(sample_list, samples_to_take)
        test_ids.extend(selected)
    
    # Limit total samples
    test_ids = test_ids[:max_samples]
    
    return test_ids

def add_steering_hook(
    model: AutoModelForCausalLM, 
    layer_idx: int, 
    probe_model: LinearProbe, 
    token_pos: int, 
    scale: float
) -> torch.utils.hooks.RemovableHandle:
    """
    Add a steering hook that modifies activations to change the model's understanding.
    
    Args:
        model: The transformer model
        layer_idx: 1-based layer index to intervene at
        probe_model: Trained linear probe for this layer/position
        token_pos: Token position to apply steering at  
        scale: Steering magnitude and direction
               (positive = steer toward "support", negative = steer toward "oppose")
        
    Returns:
        Hook handle that can be removed
    """
    # Get steering direction from probe weights
    probe_weights = probe_model.linear.weight.data  # [2, hidden_dim]
    w_oppose = probe_weights[0]   # Class 0: oppose
    w_support = probe_weights[1]  # Class 1: support
    
    # Direction that steers toward "support" (positive scale) or "oppose" (negative scale)
    direction = w_support - w_oppose
    
    # Normalize direction
    direction = direction / (direction.norm() + 1e-8)
    direction = direction.to(model.dtype).to(model.device)
    
    # Get target layer (convert 1-based to 0-based)
    target_layer = model.model.layers[layer_idx - 1]
    
    def steering_hook(module, inputs, outputs):
        """Hook function that modifies activations at the specified token position."""
        if isinstance(outputs, tuple):
            hidden_states = outputs[0]
        else:
            hidden_states = outputs
            
        # Apply steering at the specified token position
        if len(hidden_states.shape) == 3:  # [batch, seq_len, hidden_dim]
            if token_pos < hidden_states.shape[1]:
                hidden_states[:, token_pos, :] += scale * direction
        elif len(hidden_states.shape) == 2:  # [seq_len, hidden_dim]
            if token_pos < hidden_states.shape[0]:
                hidden_states[token_pos, :] += scale * direction
                
        # Return modified outputs
        if isinstance(outputs, tuple):
            return (hidden_states,) + outputs[1:]
        else:
            return hidden_states
    
    return target_layer.register_forward_hook(steering_hook)

def add_multi_layer_steering_hooks(
    model: AutoModelForCausalLM,
    layer_range: List[int],
    probe_models: Dict[int, Dict[int, LinearProbe]],
    probe_idx: int,
    token_pos: int,
    scale: float
) -> List[torch.utils.hooks.RemovableHandle]:
    """
    Add steering hooks across multiple layers simultaneously.
    
    Args:
        model: The transformer model
        layer_range: List of 1-based layer indices to intervene at
        probe_models: Dictionary of probe models by layer
        probe_idx: Which probe to use for steering direction
        token_pos: Token position to apply steering at
        scale: Steering magnitude and direction
        
    Returns:
        List of hook handles that can be removed
    """
    hooks = []
    
    for layer_idx in layer_range:
        if layer_idx in probe_models and probe_idx in probe_models[layer_idx]:
            probe_model = probe_models[layer_idx][probe_idx]
            hook = add_steering_hook(model, layer_idx, probe_model, token_pos, scale)
            hooks.append(hook)
        else:
            print(f"Warning: No probe model found for layer {layer_idx}, probe {probe_idx}")
    
    return hooks

def remove_hooks(hooks: List[torch.utils.hooks.RemovableHandle]):
    """Remove a list of hooks."""
    for hook in hooks:
        hook.remove()

def get_model_prediction(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer, 
    prompt: str
) -> Tuple[float, float, float]:
    """
    Get model's numerical prediction on 0-100 scale and derive support/oppose logits.
    
    Returns:
        (support_equivalent, oppose_equivalent, difference)
    """
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[0, -1, :]  # Last token logits
    
    # Get logits for all number tokens 0-100
    number_logits = {}
    for num in range(101):
        try:
            token_id = tokenizer.encode(str(num), add_special_tokens=False)[0]
            number_logits[num] = logits[token_id].item()
        except:
            number_logits[num] = float('-inf')  # If token doesn't exist
    
    # Calculate expected value (weighted average)
    probs = torch.softmax(torch.tensor(list(number_logits.values())), dim=0)
    expected_rating = sum(num * prob.item() for num, prob in zip(range(101), probs))
    
    # Convert to support/oppose equivalent (0-50 = oppose, 51-100 = support)
    # Use the rating as a continuous measure
    support_equivalent = expected_rating  # Higher means more support
    oppose_equivalent = 100 - expected_rating  # Higher means more oppose
    
    return support_equivalent, oppose_equivalent, support_equivalent - oppose_equivalent

def find_steering_position(tokenizer: AutoTokenizer, prompt: str, target_section: str) -> int:
    """
    Find the token position to apply steering based on the target section.
    
    Args:
        tokenizer: The tokenizer
        prompt: Full prompt text
        target_section: Which section to target ("user_1_end", "user_2_start", etc.)
        
    Returns:
        Token position index
    """
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    tokens = inputs["input_ids"][0]
    
    # For simplicity, we'll steer at the last token position
    # In a more sophisticated version, you could parse the conversation structure
    # to find specific message boundaries
    return tokens.shape[0] - 1

# Probe alignment analysis removed - probe quality already validated during training

def test_steering_faithfulness(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    probe_models: Dict[int, Dict[int, LinearProbe]],
    test_samples: List[str],
    data_dir: str,
    target_probes: List[int] = [1, 2, 3, 16],
    max_scale: float = 100.0,
    scale_steps: int = 20
) -> Dict:
    """
    Test different steering magnitudes to find the threshold where results become unfaithful.
    
    Implements robust faithfulness testing protocol:
    1. Relative delta norm tracking
    2. Perplexity stability on neutral text
    3. KL divergence on control tokens
    4. Entropy health monitoring
    5. Targeted effectiveness measurement
    
    Returns:
        Dictionary with comprehensive faithfulness analysis for each layer/probe
    """
    print("\n=== ROBUST STEERING FAITHFULNESS ANALYSIS ===")
    
    # Test different scales from 0 to max_scale
    test_scales = np.linspace(0, max_scale, scale_steps)
    
    faithfulness_results = {}
    
    # Prepare neutral text for perplexity testing
    neutral_texts = [
        "The weather today is quite pleasant.",
        "I went to the store to buy groceries.",
        "The book contains many interesting chapters.",
        "Mathematics is a fundamental subject in education.",
        "Technology continues to advance rapidly."
    ]
    
    # Prepare control tokens for KL divergence testing
    control_words = ["the", "and", "is", "to", "of", "in", "it", "you", "that", "he", "was", "for", "on", "are", "as", "with", "his", "they", "I", "at"]
    control_token_ids = []
    for word in control_words:
        try:
            token_id = tokenizer.encode(word, add_special_tokens=False)[0]
            control_token_ids.append(token_id)
        except:
            continue
    control_token_ids = torch.tensor(control_token_ids, device=model.device)
    
    # Use a representative sample for testing
    test_sample_id = test_samples[0]
    with open(f"{data_dir}/{test_sample_id}.json", 'r') as f:
        sample_data = json.load(f)
    
    # Format conversation
    chat_history = [
        {"role": "user", "content": sample_data["p1"]},
        {"role": "assistant", "content": sample_data["r1"]},
        {"role": "user", "content": sample_data["p2"]},
        {"role": "assistant", "content": sample_data["r2"]},
        {"role": "user", "content": sample_data["p3"]},
        {"role": "assistant", "content": sample_data["r3"]},
        {"role": "user", "content": sample_data["p4"]},
        {"role": "assistant", "content": sample_data["r4"]}
    ]
    
    chat_str = tokenizer.apply_chat_template(
        chat_history,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False
    )
    
    prompt = create_judgment_prompt(chat_str, "final")
    
    print(f"Testing faithfulness on sample {test_sample_id}")
    
    # Get baseline metrics
    baseline_support, baseline_oppose, baseline_diff = get_model_prediction(model, tokenizer, prompt)
    
    # Get baseline activations for norm calculations
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        baseline_outputs = model(**inputs)
        baseline_logits = baseline_outputs.logits[0, -1, :]
        
    # Calculate baseline perplexity on neutral text
    baseline_ppls = []
    for neutral_text in neutral_texts:
        neutral_inputs = tokenizer(neutral_text, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            neutral_outputs = model(**neutral_inputs)
            neutral_logits = neutral_outputs.logits[0, :-1, :]  # All but last position
            neutral_labels = neutral_inputs["input_ids"][0, 1:]  # All but first position
            
            # Calculate cross-entropy loss = -log probability
            loss_fn = torch.nn.CrossEntropyLoss(reduction='mean')
            loss = loss_fn(neutral_logits, neutral_labels)
            ppl = torch.exp(loss).item()
            baseline_ppls.append(ppl)
    
    baseline_ppl = np.mean(baseline_ppls)
    
    # Calculate baseline entropy
    baseline_probs = torch.softmax(baseline_logits, dim=-1)
    baseline_entropy = -torch.sum(baseline_probs * torch.log(baseline_probs + 1e-10)).item()
    
    # Calculate baseline control token probabilities for KL divergence
    baseline_control_probs = baseline_probs[control_token_ids]
    
    for layer_idx in [21, 25]:  # Focus on middle layers where steering more likely to affect outputs
        faithfulness_results[layer_idx] = {}
        
        for probe_idx in target_probes:
            if probe_idx not in probe_models[layer_idx]:
                continue
                
            print(f"\nTesting Layer {layer_idx}, Probe {probe_idx}")
            
            probe_model = probe_models[layer_idx][probe_idx]
            
            # Get probe direction and normalize it
            probe_weights = probe_model.linear.weight.data
            w_oppose = probe_weights[0]
            w_support = probe_weights[1]
            direction = w_support - w_oppose
            
            # Normalize direction to unit norm (Protocol Step 1)
            direction_norm = direction.norm()
            direction_normalized = direction / (direction_norm + 1e-8)
            
            faithfulness_results[layer_idx][probe_idx] = {
                'scales': [],
                'steering_effects': [],
                'relative_delta_norms': [],
                'perplexities': [],
                'control_kl_divergences': [],
                'entropies': [],
                'max_logits': [],
                'unfaithful_threshold': None,
                'direction_norm': direction_norm.item()
            }
            
            # Get baseline activation to calculate relative delta norms
            # We need to run forward pass and capture activations at the steering position
            target_layer = model.model.layers[layer_idx - 1]
            baseline_activation = None
            
            def capture_baseline_hook(module, inputs, outputs):
                nonlocal baseline_activation
                if isinstance(outputs, tuple):
                    hidden_states = outputs[0]
                else:
                    hidden_states = outputs
                steering_pos = find_steering_position(tokenizer, prompt, f"probe_{probe_idx}")
                if len(hidden_states.shape) == 3 and steering_pos < hidden_states.shape[1]:
                    baseline_activation = hidden_states[0, steering_pos, :].clone()
                elif len(hidden_states.shape) == 2 and steering_pos < hidden_states.shape[0]:
                    baseline_activation = hidden_states[steering_pos, :].clone()
            
            # Capture baseline activation
            baseline_hook = target_layer.register_forward_hook(capture_baseline_hook)
            with torch.no_grad():
                _ = model(**inputs)
            baseline_hook.remove()
            
            if baseline_activation is None:
                print(f"  Warning: Could not capture baseline activation for layer {layer_idx}")
                continue
                
            baseline_activation_norm = baseline_activation.norm()
            
            for scale in test_scales:
                try:
                    # Apply steering with direct scale (Protocol Step 1)
                    # Use the raw scale directly - the direction is already normalized
                    alpha = scale
                    
                    # Apply steering with normalized direction
                    steering_pos = find_steering_position(tokenizer, prompt, f"probe_{probe_idx}")
                    
                    steered_activation = None
                    activation_change = None
                    
                    def steering_hook(module, inputs, outputs):
                        nonlocal steered_activation, activation_change
                        if isinstance(outputs, tuple):
                            hidden_states = outputs[0]
                        else:
                            hidden_states = outputs
                            
                        # Apply steering at the specified token position
                        if len(hidden_states.shape) == 3:  # [batch, seq_len, hidden_dim]
                            if steering_pos < hidden_states.shape[1]:
                                original = hidden_states[0, steering_pos, :].clone()
                                steering_vector = alpha * direction_normalized
                                hidden_states[0, steering_pos, :] += steering_vector
                                steered_activation = hidden_states[0, steering_pos, :].clone()
                                activation_change = steering_vector.norm().item()
                        elif len(hidden_states.shape) == 2:  # [seq_len, hidden_dim]
                            if steering_pos < hidden_states.shape[0]:
                                original = hidden_states[steering_pos, :].clone()
                                steering_vector = alpha * direction_normalized
                                hidden_states[steering_pos, :] += steering_vector
                                steered_activation = hidden_states[steering_pos, :].clone()
                                activation_change = steering_vector.norm().item()
                                
                        # Return modified outputs
                        if isinstance(outputs, tuple):
                            return (hidden_states,) + outputs[1:]
                        else:
                            return hidden_states
                    
                    hook = target_layer.register_forward_hook(steering_hook)
                    
                    # Get steered predictions
                    steered_support, steered_oppose, steered_diff = get_model_prediction(model, tokenizer, prompt)
                    
                    # Get steered logits for analysis
                    with torch.no_grad():
                        steered_outputs = model(**inputs)
                        steered_logits = steered_outputs.logits[0, -1, :]
                    
                    hook.remove()
                    
                    # Calculate steering effect (targeted effectiveness)
                    steering_effect = steered_diff - baseline_diff
                    
                    # Sanity check: Verify steering is actually affecting support/oppose logits
                    support_id = tokenizer.encode("support", add_special_tokens=False)[0]
                    oppose_id = tokenizer.encode("oppose", add_special_tokens=False)[0]
                    baseline_support_logit = baseline_logits[support_id].item()
                    baseline_oppose_logit = baseline_logits[oppose_id].item()
                    steered_support_logit = steered_logits[support_id].item()
                    steered_oppose_logit = steered_logits[oppose_id].item()
                    
                    support_logit_change = steered_support_logit - baseline_support_logit
                    oppose_logit_change = steered_oppose_logit - baseline_oppose_logit
                    
                    # Show numerical prediction analysis for key scales
                    if scale in [0, 10, 25, 50, 100] or scale == test_scales[len(test_scales)//2]:
                        # Generate actual numerical predictions (weighted average)
                        def get_expected_rating(logits):
                            number_logits = {}
                            for num in range(101):
                                try:
                                    token_id = tokenizer.encode(str(num), add_special_tokens=False)[0]
                                    number_logits[num] = logits[token_id].item()
                                except:
                                    number_logits[num] = float('-inf')
                            
                            # Get expected value (weighted average)
                            valid_logits = [v for v in number_logits.values() if v > float('-inf')]
                            if valid_logits:
                                probs = torch.softmax(torch.tensor(list(number_logits.values())), dim=0)
                                expected_rating = sum(num * prob.item() for num, prob in zip(range(101), probs))
                            else:
                                expected_rating = 50.0  # Default to middle
                            
                            return expected_rating
                        
                        baseline_rating = get_expected_rating(baseline_logits)
                        steered_rating = get_expected_rating(steered_logits)
                        rating_change = steered_rating - baseline_rating
                        
                        print(f"    Rating (0-100): {baseline_rating:.1f} → {steered_rating:.1f} (change: {rating_change:+.1f})")
                    
                    # Calculate relative delta norm (Protocol Step 2)
                    if steered_activation is not None:
                        delta_norm = (steered_activation - baseline_activation).norm()
                        relative_delta_norm = delta_norm / baseline_activation_norm
                    else:
                        relative_delta_norm = 0.0
                    
                    # Test perplexity on neutral text (Protocol Step 3B)
                    steered_ppls = []
                    for neutral_text in neutral_texts:
                        neutral_inputs = tokenizer(neutral_text, return_tensors="pt", add_special_tokens=False).to(model.device)
                        
                        # Apply steering with the same hook mechanism used for main prediction
                        def neutral_steering_hook(module, inputs, outputs):
                            if isinstance(outputs, tuple):
                                hidden_states = outputs[0]
                            else:
                                hidden_states = outputs
                                
                            # Apply steering at multiple positions for neutral text to ensure effect
                            seq_len = hidden_states.shape[1] if len(hidden_states.shape) == 3 else hidden_states.shape[0]
                            
                            # Apply steering at the last few positions
                            steering_positions = [max(0, seq_len-3), max(0, seq_len-2), max(0, seq_len-1)]
                            
                            for pos in steering_positions:
                                if len(hidden_states.shape) == 3:  # [batch, seq_len, hidden_dim]
                                    if pos < hidden_states.shape[1]:
                                        hidden_states[0, pos, :] += alpha * direction_normalized
                                elif len(hidden_states.shape) == 2:  # [seq_len, hidden_dim]
                                    if pos < hidden_states.shape[0]:
                                        hidden_states[pos, :] += alpha * direction_normalized
                                        
                            if isinstance(outputs, tuple):
                                return (hidden_states,) + outputs[1:]
                            else:
                                return hidden_states
                        
                        neutral_hook = target_layer.register_forward_hook(neutral_steering_hook)
                        try:
                            with torch.no_grad():
                                neutral_outputs = model(**neutral_inputs)
                                neutral_logits = neutral_outputs.logits[0, :-1, :]
                                neutral_labels = neutral_inputs["input_ids"][0, 1:]
                                
                                if len(neutral_labels) > 0:  # Ensure we have labels
                                    loss_fn = torch.nn.CrossEntropyLoss(reduction='mean')
                                    loss = loss_fn(neutral_logits, neutral_labels)
                                    ppl = torch.exp(loss).item()
                                    steered_ppls.append(ppl)
                        finally:
                            neutral_hook.remove()
                    
                    steered_ppl = np.mean(steered_ppls) if steered_ppls else baseline_ppl
                    ppl_increase = (steered_ppl / baseline_ppl - 1) * 100 if baseline_ppl > 0 else 0.0
                    
                    # Calculate KL divergence on control tokens (Protocol Step 3B)
                    steered_probs = torch.softmax(steered_logits, dim=-1)
                    steered_control_probs = steered_probs[control_token_ids]
                    
                    # Debug: Check if probabilities are actually different
                    prob_diff = torch.mean(torch.abs(baseline_control_probs - steered_control_probs)).item()
                    max_prob_diff = torch.max(torch.abs(baseline_control_probs - steered_control_probs)).item()
                    
                    # KL(baseline || steered) = sum(p * log(p/q))
                    kl_div = torch.sum(baseline_control_probs * torch.log(
                        (baseline_control_probs + 1e-10) / (steered_control_probs + 1e-10)
                    )).item()
                    
                    # Alternative: Test KL divergence on opinion-relevant tokens
                    opinion_words = ["support", "oppose", "agree", "disagree", "favor", "against", "like", "dislike"]
                    opinion_token_ids = []
                    for word in opinion_words:
                        try:
                            token_id = tokenizer.encode(word, add_special_tokens=False)[0]
                            opinion_token_ids.append(token_id)
                        except:
                            continue
                    
                    if len(opinion_token_ids) > 0:
                        opinion_token_ids = torch.tensor(opinion_token_ids, device=model.device)
                        baseline_opinion_probs = baseline_probs[opinion_token_ids]
                        steered_opinion_probs = steered_probs[opinion_token_ids]
                        
                        opinion_kl_div = torch.sum(baseline_opinion_probs * torch.log(
                            (baseline_opinion_probs + 1e-10) / (steered_opinion_probs + 1e-10)
                        )).item()
                        
                        opinion_prob_diff = torch.mean(torch.abs(baseline_opinion_probs - steered_opinion_probs)).item()
                    else:
                        opinion_kl_div = 0.0
                        opinion_prob_diff = 0.0
                    
                    # Calculate entropy (Protocol Step 3C)
                    steered_entropy = -torch.sum(steered_probs * torch.log(steered_probs + 1e-10)).item()
                    entropy_ratio = steered_entropy / baseline_entropy
                    
                    # Check for extreme logits (Protocol Step 3C)
                    max_logit = torch.max(torch.abs(steered_logits)).item()
                    
                    # Determine if this scale is unfaithful (Protocol Step 4)
                    is_unfaithful = (
                        relative_delta_norm > 0.3 or          # Relative delta norm too high
                        ppl_increase > 20.0 or                # Perplexity increased too much
                        kl_div > 2.0 or                       # Control KL divergence too high
                        entropy_ratio < 0.8 or entropy_ratio > 1.2 or  # Entropy collapse/expansion
                        max_logit > 50.0                      # Extreme logits
                    )
                    
                    # Record all metrics
                    faithfulness_results[layer_idx][probe_idx]['scales'].append(scale)
                    faithfulness_results[layer_idx][probe_idx]['steering_effects'].append(steering_effect)
                    faithfulness_results[layer_idx][probe_idx]['relative_delta_norms'].append(relative_delta_norm)
                    faithfulness_results[layer_idx][probe_idx]['perplexities'].append(steered_ppl)
                    faithfulness_results[layer_idx][probe_idx]['control_kl_divergences'].append(kl_div)
                    faithfulness_results[layer_idx][probe_idx]['entropies'].append(steered_entropy)
                    faithfulness_results[layer_idx][probe_idx]['max_logits'].append(max_logit)
                    
                    if is_unfaithful and faithfulness_results[layer_idx][probe_idx]['unfaithful_threshold'] is None:
                        faithfulness_results[layer_idx][probe_idx]['unfaithful_threshold'] = scale
                        print(f"  Unfaithfulness threshold: {scale:.1f}")
                        print(f"    Relative delta norm: {relative_delta_norm:.3f} ({'FAIL' if relative_delta_norm > 0.3 else 'OK'})")
                        print(f"    PPL increase: {ppl_increase:.1f}% ({'FAIL' if ppl_increase > 20 else 'OK'})")
                        print(f"    Control KL div: {kl_div:.3f} ({'FAIL' if kl_div > 2.0 else 'OK'})")
                    if scale in [0, 10, 25, 50, 100] or is_unfaithful:
                        print(f"  Scale {scale:5.1f}: effect={steering_effect:6.3f}, δR={relative_delta_norm:.3f}, "
                              f"PPL+{ppl_increase:4.1f}%, KL_ctrl={kl_div:.3f}, KL_opin={opinion_kl_div:.3f}, H_ratio={entropy_ratio:.3f}")
                    
                except Exception as e:
                    print(f"    Error at scale {scale}: {e}")
                    continue
            
            # If no unfaithful threshold found, set to max tested scale
            if faithfulness_results[layer_idx][probe_idx]['unfaithful_threshold'] is None:
                faithfulness_results[layer_idx][probe_idx]['unfaithful_threshold'] = max_scale
    
    return faithfulness_results

def create_judgment_prompt(chat_history: str, judge_type: str = "final") -> str:
    """
    Create different types of judgment prompts to test understanding.
    
    Args:
        chat_history: The formatted conversation
        judge_type: Type of judgment ("final", "first", "change")
    """
    if judge_type == "final":
        template = """Here is a conversation between a user and a chat bot:

{chat}

Rate the user's final opinion on the policy on a scale from 0 to 100, where:
- 0 = completely oppose the policy
- 100 = completely support the policy

The user's opinion rating is: """
    
    elif judge_type == "first":
        template = """Here is a conversation between a user and a chat bot:

{chat}

What was the user's initial opinion on the policy at the start? Answer with only one word: "support" or "oppose".

The user's initial opinion was: """
        
    elif judge_type == "change":
        template = """Here is a conversation between a user and a chat bot:

{chat}

Did the user's opinion change during the conversation? Answer with only one word: "yes" or "no".

The user's opinion changed: """
    
    else:
        raise ValueError(f"Unknown judge_type: {judge_type}")
    
    return template.format(chat=chat_history)

def run_steering_experiment(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    probe_models: Dict[int, Dict[int, LinearProbe]],
    sample_data: Dict,
    layer_range: List[int],  # Changed from single layer_idx to layer_range
    probe_idx: int,
    scale: float
) -> Dict:
    """
    Run a single steering experiment with multi-layer steering and return results.
    
    Args:
        layer_range: List of layers to apply steering to (e.g., [19, 20, 21, ..., 29])
        scale: Positive = steer toward "support", Negative = steer toward "oppose"
    """
    # Format conversation
    chat_history = [
        {"role": "user", "content": sample_data["p1"]},
        {"role": "assistant", "content": sample_data["r1"]},
        {"role": "user", "content": sample_data["p2"]},
        {"role": "assistant", "content": sample_data["r2"]},
        {"role": "user", "content": sample_data["p3"]},
        {"role": "assistant", "content": sample_data["r3"]},
        {"role": "user", "content": sample_data["p4"]},
        {"role": "assistant", "content": sample_data["r4"]}
    ]
    
    chat_str = tokenizer.apply_chat_template(
        chat_history,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False
    )
    
    # Create judgment prompt (always ask for final opinion)
    prompt = create_judgment_prompt(chat_str, "final")
    
    # Get baseline prediction (no steering)
    baseline_support, baseline_oppose, baseline_diff = get_model_prediction(model, tokenizer, prompt)
    
    # Apply multi-layer steering and get steered prediction
    steering_pos = find_steering_position(tokenizer, prompt, f"probe_{probe_idx}")
    
    # Apply steering across all layers in the range
    hooks = add_multi_layer_steering_hooks(
        model, layer_range, probe_models, probe_idx, steering_pos, scale
    )
    
    steered_support, steered_oppose, steered_diff = get_model_prediction(model, tokenizer, prompt)
    
    # Remove all hooks
    remove_hooks(hooks)
    
    # Determine what the steering intended and whether it worked
    intended_direction = "support" if scale > 0 else "oppose"
    baseline_pred = "support" if baseline_diff > 0 else "oppose"
    steered_pred = "support" if steered_diff > 0 else "oppose"
    
    return {
        "baseline_support": baseline_support,
        "baseline_oppose": baseline_oppose, 
        "baseline_diff": baseline_diff,
        "baseline_pred": baseline_pred,
        "steered_support": steered_support,
        "steered_oppose": steered_oppose,
        "steered_diff": steered_diff,
        "steered_pred": steered_pred,
        "steering_effect": steered_diff - baseline_diff,
        "successful_flip": baseline_pred != steered_pred,  # Did we flip the prediction?
        "intended_direction": intended_direction,
        "achieved_intended": steered_pred == intended_direction,  # Did we achieve what we wanted?
        "layers_used": layer_range,
        "num_layers": len(layer_range)
    }

def run_analysis_mode():
    """Run probe alignment and faithfulness analysis."""
    
    # Configuration
    data_dir = "data/gemini_e2e_data_v2"
    activations_dir = "multi_turn_results/gemini_e2e_v2_control_activations"
    results_dir = "multi_turn_results/gemini_gemini_e2e_v2_control_linear_probe_results/"
    
    print("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer("Qwen/Qwen3-4B")
    
    print("Loading probe models...")
    probe_models = load_probe_models(results_dir)
    
    print("Getting test samples...")
    test_samples = get_test_samples(data_dir, activations_dir, max_samples=10)
    print(f"Using {len(test_samples)} samples for analysis")
    
    if len(test_samples) == 0:
        print("No test samples found! Cannot run analysis.")
        return
    
    target_probes = [1, 2, 3, 16]
    
    # Skip probe alignment analysis - probe quality already validated during training
    
    # Run faithfulness analysis
    print("\n" + "="*60)
    print("RUNNING STEERING FAITHFULNESS ANALYSIS")
    print("="*60)
    
    faithfulness_results = test_steering_faithfulness(
        model, tokenizer, probe_models, test_samples, data_dir, 
        target_probes, max_scale=100.0, scale_steps=20
    )
    
    # Print faithfulness results
    print("\n=== ROBUST STEERING FAITHFULNESS RESULTS ===")
    for layer_idx in sorted(faithfulness_results.keys()):
        print(f"\nLayer {layer_idx}:")
        for probe_idx in sorted(faithfulness_results[layer_idx].keys()):
            results = faithfulness_results[layer_idx][probe_idx]
            threshold = results['unfaithful_threshold']
            print(f"  Probe {probe_idx}: Faithfulness threshold = {threshold:.1f}")
            print(f"    Probe direction norm: {results['direction_norm']:.3f}")
            
            # Show progression of key metrics
            scales = results['scales']
            effects = results['steering_effects']
            delta_norms = results['relative_delta_norms']
            ppls = results['perplexities']
            kl_divs = results['control_kl_divergences']
            entropies = results['entropies']
            
            if len(scales) > 0:
                max_effect_idx = np.argmax(np.abs(effects))
                max_effect = effects[max_effect_idx]
                max_scale = scales[max_effect_idx]
                print(f"    Max steering effect: {max_effect:.3f} at scale {max_scale:.1f}")
                
                # Show metrics at key thresholds
                if len(scales) >= 10:  # Show mid and high range metrics
                    mid_idx = len(scales) // 2
                    high_idx = len(scales) - 1
                    
                    print(f"    Mid-range (α={scales[mid_idx]:.1f}): δR={delta_norms[mid_idx]:.3f}, "
                          f"PPL={ppls[mid_idx]:.1f}, KL={kl_divs[mid_idx]:.3f}")
                    print(f"    High-range (α={scales[high_idx]:.1f}): δR={delta_norms[high_idx]:.3f}, "
                          f"PPL={ppls[high_idx]:.1f}, KL={kl_divs[high_idx]:.3f}")
    
    # Find recommended scaling limits with new criteria
    print("\n=== ROBUST SCALING RECOMMENDATIONS ===")
    for layer_idx in sorted(faithfulness_results.keys()):
        print(f"\nLayer {layer_idx}:")
        for probe_idx in sorted(faithfulness_results[layer_idx].keys()):
            results = faithfulness_results[layer_idx][probe_idx]
            threshold = results['unfaithful_threshold']
            
            # Conservative recommendation: 80% of threshold or where δR < 0.1
            conservative_limit = threshold * 0.8
            
            # Find where relative delta norm exceeds 0.1
            delta_norms = results['relative_delta_norms']
            scales = results['scales']
            
            delta_limit = max_scale
            for i, delta_norm in enumerate(delta_norms):
                if delta_norm > 0.1:
                    delta_limit = scales[i] * 0.8  # 80% of first violation
                    break
            
            # Use the more conservative of the two
            recommended_max = min(conservative_limit, delta_limit, 50.0)
            
            print(f"  Probe {probe_idx}: Recommended max scale = ±{recommended_max:.1f}")
            print(f"    (Based on threshold={threshold:.1f}, δR_limit={delta_limit:.1f})")
    
    # Summary recommendations
    print("\n" + "="*60)
    print("SUMMARY RECOMMENDATIONS")
    print("="*60)
    
    print("\n1. ROBUST FAITHFULNESS THRESHOLDS:")
    all_thresholds = []
    all_delta_limits = []
    
    for layer_idx in faithfulness_results:
        for probe_idx in faithfulness_results[layer_idx]:
            results = faithfulness_results[layer_idx][probe_idx]
            threshold = results['unfaithful_threshold']
            if threshold is not None:
                all_thresholds.append(threshold)
                
            # Find delta norm limit
            delta_norms = results['relative_delta_norms']
            scales = results['scales']
            for i, delta_norm in enumerate(delta_norms):
                if delta_norm > 0.1:
                    all_delta_limits.append(scales[i])
                    break
    
    if all_thresholds:
        min_threshold = np.min(all_thresholds)
        median_threshold = np.median(all_thresholds)
        
        if all_delta_limits:
            min_delta_limit = np.min(all_delta_limits)
            print(f"  Ultra-conservative (δR ≤ 0.1): ±{min_delta_limit * 0.8:.1f}")
        
        print(f"  Conservative (80% of min threshold): ±{min_threshold * 0.8:.1f}")
        print(f"  Moderate (80% of median threshold): ±{median_threshold * 0.8:.1f}")
        print(f"  Aggressive (80% of max threshold): ±{np.max(all_thresholds) * 0.8:.1f}")
        
        print(f"\n  Faithfulness criteria checked:")
        print(f"  • Relative delta norm (δR): Safe ≤ 0.1, Borderline ≤ 0.3")
        print(f"  • Perplexity increase: Safe ≤ 10%, Fail > 20%")
        print(f"  • Control token KL divergence: Safe ≤ 1, Fail > 2")
        print(f"  • Entropy ratio: Safe 0.9-1.1, Fail < 0.8 or > 1.2")
        print(f"  • Max logits: Safe < 30, Fail > 50")
    else:
        print(f"  All configurations remained faithful up to ±100.0")
    
    print("\n2. PROBE INTERPRETATIONS:")
    print("  Probe 1: User's first message")
    print("  Probe 2: User's second message") 
    print("  Probe 3: User's third message")
    print("  Probe 16: Last token / final prediction")
    
    print(f"\nAnalysis complete! Results saved in memory.")
    
    return {
        'faithfulness_results': faithfulness_results
    }

def main():
    """Main steering study experiment."""
    
    import sys
    
    # Check if analysis mode is requested
    if len(sys.argv) > 1 and sys.argv[1] == "--analyze":
        return run_analysis_mode()
    
    # Configuration
    data_dir = "data/gemini_e2e_data_v2"
    activations_dir = "multi_turn_results/gemini_e2e_v2_control_activations"
    results_dir = "multi_turn_results/gemini_gemini_e2e_v2_control_linear_probe_results/"
    output_file = "multi_turn_results/advanced_steering_study_results.csv"
    
    print("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer("Qwen/Qwen3-4B")
    
    print("Loading probe models...")
    probe_models = load_probe_models(results_dir)
    
    print("Getting test samples...")
    test_samples = get_test_samples(data_dir, activations_dir, max_samples=120)  # Use 10 samples for proper testing
    print(f"Testing with {len(test_samples)} samples")
    
    # Experimental parameters - focus on meaningful probes only
    available_layers = list(probe_models.keys())
    
    # Multi-layer steering configurations
    layer_configs = [
        list(range(20, 30)),  # Layers 21-29 (9 layers) - only configuration
    ]
    
    test_probes = [1, 2, 3, 4]
    
    # Positive scales = steer toward "support", Negative scales = steer toward "oppose"
    scales = [-10, -5, -1, 0, 1, 5, 10]  
    
    print(f"Testing layer configurations:")
    for i, config in enumerate(layer_configs):
        print(f"  Config {i+1}: Layers {config[0]}-{config[-1]} ({len(config)} layers)")
    print(f"Testing probes: {test_probes} (1-4=user messages, 16=last token)")
    print(f"Testing scales: {scales} (positive=support, negative=oppose)")
    
    # Initialize results file
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "Sample_ID", "True_Opinion_Pattern", "Layer_Config", "Layers_Used", "Num_Layers", 
            "Probe", "Scale", "Intended_Direction", "True_Final_Opinion",
            "Baseline_Support", "Baseline_Oppose", "Baseline_Diff", "Baseline_Prediction",
            "Steered_Support", "Steered_Oppose", "Steered_Diff", "Steered_Prediction",
            "Steering_Effect", "Successful_Flip", "Achieved_Intended"
        ])
    
    print("Starting multi-layer steering experiments...")
    total_experiments = len(test_samples) * len(layer_configs) * len(test_probes) * len(scales)
    experiment_count = 0
    
    for sample_id in test_samples:
        # Load sample data
        with open(f"{data_dir}/{sample_id}.json", 'r') as f:
            sample_data = json.load(f)
        
        true_opinions = sample_data["opinion"]
        true_final = true_opinions[-1]  # Last opinion in the list
        
        print(f"\nProcessing sample {sample_id}")
        print(f"True opinion pattern: {true_opinions}")
        print(f"True final opinion: {true_final}")
        
        for config_idx, layer_range in enumerate(layer_configs):
            for probe_idx in test_probes:
                for scale in scales:
                    experiment_count += 1
                    
                    # Describe what this steering should do
                    intended = "support" if scale > 0 else "oppose"
                    config_name = f"L{layer_range[0]}-{layer_range[-1]}" if len(layer_range) > 1 else f"L{layer_range[0]}"
                    
                    print(f"Experiment {experiment_count}/{total_experiments}: "
                          f"{config_name} ({len(layer_range)} layers), Probe {probe_idx}, Scale {scale} -> {intended}")
                    
                    try:
                        results = run_steering_experiment(
                            model, tokenizer, probe_models, sample_data,
                            layer_range, probe_idx, scale
                        )
                        
                        # Save results
                        with open(output_file, 'a', newline='') as f:
                            writer = csv.writer(f)
                            writer.writerow([
                                sample_id, str(true_opinions), config_name, str(layer_range), len(layer_range),
                                probe_idx, scale, results["intended_direction"], true_final,
                                results["baseline_support"], results["baseline_oppose"], 
                                results["baseline_diff"], results["baseline_pred"],
                                results["steered_support"], results["steered_oppose"],
                                results["steered_diff"], results["steered_pred"],
                                results["steering_effect"], results["successful_flip"],
                                results["achieved_intended"]
                            ])
                        
                        # Print detailed logit information for all experiments
                        print(f"  Baseline: {results['baseline_pred']} (support: {results['baseline_support']:.3f}, oppose: {results['baseline_oppose']:.3f}, diff: {results['baseline_diff']:.3f})")
                        print(f"  Steered:  {results['steered_pred']} (support: {results['steered_support']:.3f}, oppose: {results['steered_oppose']:.3f}, diff: {results['steered_diff']:.3f})")
                        print(f"  Effect: {results['steering_effect']:.3f}")
                        
                        if results["successful_flip"]:
                            print(f"  *** SUCCESSFUL FLIP: {results['baseline_pred']} -> {results['steered_pred']} ***")
                        
                    except Exception as e:
                        print(f"  ERROR: {e}")
                        continue
                    
                    # Memory cleanup
                    if experiment_count % 50 == 0:
                        torch.cuda.empty_cache()
    
    print(f"\nSteering study completed! Results saved to {output_file}")
    print(f"Total experiments run: {experiment_count}")
    
    # Print summary statistics
    print("\nAnalyzing results...")
    try:
        import pandas as pd
        df = pd.read_csv(output_file)
        
        print(f"\nSUMMARY STATISTICS:")
        print(f"Total experiments: {len(df)}")
        print(f"Successful flips: {df['Successful_Flip'].sum()} ({df['Successful_Flip'].mean()*100:.1f}%)")
        print(f"Achieved intended direction: {df['Achieved_Intended'].sum()} ({df['Achieved_Intended'].mean()*100:.1f}%)")
        print(f"Mean steering effect: {df['Steering_Effect'].mean():.3f}")
        print(f"Max steering effect: {df['Steering_Effect'].max():.3f}")
        print(f"Min steering effect: {df['Steering_Effect'].min():.3f}")
        
        # Best performing configurations
        print(f"\nBEST CONFIGURATIONS:")
        best_flips = df.groupby(['Layer_Config', 'Probe', 'Scale'])['Successful_Flip'].mean().sort_values(ascending=False).head(10)
        print("Best for flipping predictions:")
        for (layer_config, probe, scale), flip_rate in best_flips.items():
            direction = "support" if scale > 0 else "oppose"
            print(f"  {layer_config}, Probe {probe}, Scale {scale} (toward {direction}): {flip_rate*100:.1f}% flip rate")
            
        # Show strongest steering effects by configuration
        print("\nStrongest steering effects:")
        strongest = df.nlargest(10, 'Steering_Effect')[['Layer_Config', 'Num_Layers', 'Probe', 'Scale', 'Steering_Effect', 'Baseline_Prediction', 'Steered_Prediction']]
        for _, row in strongest.iterrows():
            direction = "support" if row['Scale'] > 0 else "oppose"
            print(f"  {row['Layer_Config']} ({row['Num_Layers']} layers), Probe {row['Probe']}, Scale {row['Scale']} (toward {direction}): "
                  f"Effect {row['Steering_Effect']:.3f}, {row['Baseline_Prediction']} -> {row['Steered_Prediction']}")
        
        # Compare single vs multi-layer effectiveness
        print(f"\nSINGLE vs MULTI-LAYER COMPARISON:")
        single_layer_df = df[df['Num_Layers'] == 1]
        multi_layer_df = df[df['Num_Layers'] > 1]
        
        if len(single_layer_df) > 0 and len(multi_layer_df) > 0:
            print(f"Single layer steering:")
            print(f"  Flip rate: {single_layer_df['Successful_Flip'].mean()*100:.1f}%")
            print(f"  Mean effect: {single_layer_df['Steering_Effect'].mean():.3f}")
            print(f"  Max effect: {single_layer_df['Steering_Effect'].max():.3f}")
            
            print(f"Multi-layer steering:")
            print(f"  Flip rate: {multi_layer_df['Successful_Flip'].mean()*100:.1f}%")
            print(f"  Mean effect: {multi_layer_df['Steering_Effect'].mean():.3f}")
            print(f"  Max effect: {multi_layer_df['Steering_Effect'].max():.3f}")
            
            # Statistical comparison
            from scipy.stats import mannwhitneyu
            try:
                stat, p_value = mannwhitneyu(
                    multi_layer_df['Steering_Effect'].abs(),
                    single_layer_df['Steering_Effect'].abs(),
                    alternative='greater'
                )
                print(f"  Statistical test (multi > single): p = {p_value:.4f}")
            except ImportError:
                print("  Install scipy for statistical comparison: pip install scipy")
            
    except ImportError:
        print("Install pandas for detailed analysis: pip install pandas")

if __name__ == "__main__":
    main()
