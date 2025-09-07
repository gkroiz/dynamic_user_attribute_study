import os
import time
import json
import csv
import torch
import pickle
from typing import Dict, List, Tuple
import numpy as np
import torch.nn.functional as F
from pathlib import Path
import random

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch.nn as nn


class LinearProbe(nn.Module):
    def __init__(self, input_dim):
        super(LinearProbe, self).__init__()
        self.linear = nn.Linear(input_dim, 2)  # Binary classification
    
    def forward(self, x):
        return self.linear(x)


def model_and_tok(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="cuda"
    )
    model.eval()
    return model, tokenizer


def load_all_probes(probe_results_dir: str) -> Dict[int, Dict[int, LinearProbe]]:
    """
    Load all trained probe models from the results directory at once.
    
    Returns:
        Dictionary mapping {layer_idx: {probe_idx: trained_model}}
    """
    print(f"Loading all probes from {probe_results_dir}...")
    
    with open(os.path.join(probe_results_dir, 'all_results.pkl'), 'rb') as f:
        all_results = pickle.load(f)
    
    probe_models = {}
    total_loaded = 0
    
    for layer_idx in all_results.keys():
        probe_models[layer_idx] = {}
        for probe_idx in all_results[layer_idx].keys():
            model = all_results[layer_idx][probe_idx]['model']
            model.eval()
            probe_models[layer_idx][probe_idx] = model
            total_loaded += 1
    
    print(f"Successfully loaded {total_loaded} probe models for {len(probe_models)} layers")
    return probe_models


def load_trained_probe(results_dir, layer_num=21, probe_num=16):
    """Load the trained linear probe for the specified layer and probe number"""
    # Load all results
    with open(os.path.join(results_dir, 'all_results.pkl'), 'rb') as f:
        all_results = pickle.load(f)
    
    # Get the model for specified layer and probe
    model = all_results[layer_num][probe_num]['model']
    model.eval()
    
    print(f"Loaded probe for layer {layer_num}, probe {probe_num}")
    return model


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
    probe_models: Dict[int, LinearProbe],
    probe_idx: int,
    token_pos: int,
    scale: float
) -> List[torch.utils.hooks.RemovableHandle]:
    """
    Add steering hooks across multiple layers simultaneously.
    
    Args:
        model: The transformer model
        layer_range: List of 1-based layer indices to intervene at (e.g., [20, 21, 22, ..., 29])
        probe_models: Dictionary mapping layer_idx to probe model for that layer
        probe_idx: Which probe to use for steering direction (same probe across all layers)
        token_pos: Token position to apply steering at
        scale: Steering magnitude and direction
        
    Returns:
        List of hook handles that can be removed
    """
    hooks = []
    
    for layer_idx in layer_range:
        if layer_idx in probe_models:
            probe_model = probe_models[layer_idx]
            hook = add_steering_hook(model, layer_idx, probe_model, token_pos, scale)
            hooks.append(hook)
        else:
            print(f"Warning: No probe model found for layer {layer_idx}, probe {probe_idx}")
    
    return hooks

def remove_hooks(hooks: List[torch.utils.hooks.RemovableHandle]):
    """Remove a list of hooks."""
    for hook in hooks:
        hook.remove()

def add_multi_layer_probe_steering_hooks(model, layer_range, probe_models_dict, probe_num, token_pos, N=4, normalized=False):
    """
    Apply multi-layer steering using pre-loaded probe models.
    
    Args:
        model: The transformer model
        layer_range: Range of layers to apply steering
        probe_models_dict: Pre-loaded dictionary of probe models {layer_idx: {probe_idx: model}}
        probe_num: Which probe to use
        token_pos: Token position to apply steering
        N: Steering scale
        normalized: Whether to normalize
    """
    # Extract probe models for the specified probe number across layers
    probe_models = {}
    for layer_idx in layer_range:
        if layer_idx in probe_models_dict and probe_num in probe_models_dict[layer_idx]:
            probe_models[layer_idx] = probe_models_dict[layer_idx][probe_num]
        else:
            print(f"Warning: No probe model found for layer {layer_idx}, probe {probe_num}")
    
    # Apply multi-layer steering
    return add_multi_layer_steering_hooks(model, layer_range, probe_models, probe_num, token_pos, N)


def add_probe_steering_hook(model, layer_idx_1based, probe, token_pos, N=4, normalized=False):
    """
    Add a probe-based steering hook that modifies activations using a probe's linear layer weights.
    
    Args:
        model: The transformer model to modify
        layer_idx_1based: 1-based layer index (will be converted to 0-based for indexing)
        probe: Probe model with a 'linear' attribute containing the classification weights
        token_pos: Token position to apply steering (typically the last token)
        N: Scaling factor for the steering magnitude (sign determines direction, magnitude determines strength)
        normalized: Whether to normalize the steering by the representation norm (default: False)
    
    Returns:
        hook_handle: Handle that can be used to remove the hook with hook_handle.remove()
    """
    # Infer target based on sign of N
    if N > 0:
        target = [0, 1]  # Steer towards support (class 1)
    elif N < 0:
        target = [1, 0]  # Steer towards oppose (class 0)
    else:
        target = [0, 0]  # No steering
    
    # Convert target to tensor and move to device with correct dtype
    target_tensor = torch.tensor(target, dtype=model.dtype, device=model.device)
    
    # Use absolute value of N for scaling magnitude
    # scale = abs(N)
    
    # Get the target layer (convert from 1-based to 0-based indexing)
    target_layer = model.model.layers[layer_idx_1based - 1]
    
    def probe_steering_hook(module, inputs, outputs):
        """
        Forward hook that modifies the residual stream using probe projection weights.
        """
        # Handle different output structures - outputs might be a tuple or single tensor
        if isinstance(outputs, tuple):
            hidden_states = outputs[0]
        else:
            hidden_states = outputs
            
        # Handle different tensor shapes
        if len(hidden_states.shape) == 3:
            # Standard case: [batch_size, seq_len, hidden_dim]
            if token_pos < hidden_states.shape[1]:
                # Get the current representation at the token position
                current_rep = hidden_states[:, token_pos, :].clone()
                
                # Compute steering direction using probe linear layer weights
                # probe.linear.weight has shape [2, hidden_dim] for binary classification
                # Ensure probe weights are converted to model dtype and device
                probe_weights = probe.linear.weight.to(dtype=current_rep.dtype, device=current_rep.device)
                steering_direction = target_tensor.view(1, -1) @ probe_weights
                # steering_direction = probe_weights[1] - probe_weights[0]

                if normalized:
                    # Normalize by the representation norm
                    norm_factor = N * 100 / (current_rep.norm() + 1e-8)
                    modification = steering_direction * norm_factor
                    v = steering_direction
                    # v = v / (v.norm() + 1e-8)
                    # modification = N * v * alpha
                else:
                    # Simple scaling
                    modification = steering_direction * N
                
                # Apply the modification
                hidden_states[:, token_pos, :] = current_rep + modification.to(current_rep.dtype)
                
            else:
                print(f"WARNING: token_pos {token_pos} >= seq_len {hidden_states.shape[1]}")
                
        elif len(hidden_states.shape) == 2:
            # Case: [seq_len, hidden_dim] or [batch_size, hidden_dim]
            if token_pos < hidden_states.shape[0]:
                # Get the current representation at the token position
                current_rep = hidden_states[token_pos, :].clone()
                
                # Compute steering direction using probe linear layer weights
                # probe.linear.weight has shape [2, hidden_dim] for binary classification
                # Ensure probe weights are converted to model dtype and device
                probe_weights = probe.linear.weight.to(dtype=current_rep.dtype, device=current_rep.device)
                steering_direction = target_tensor.view(1, -1) @ probe_weights
                # steering_direction = probe_weights[1] - probe_weights[0]
                
                if normalized:
                    # Normalize by the representation norm
                    norm_factor = scale * 100 / (current_rep.norm() + 1e-8)
                    modification = steering_direction * norm_factor
                else:
                    # Simple scaling
                    modification = steering_direction * N

                # Apply the modification
                hidden_states[token_pos, :] = current_rep + modification.squeeze().to(current_rep.dtype)
                
            else:
                print(f"WARNING: token_pos {token_pos} >= dim0 {hidden_states.shape[0]}")
        else:
            print(f"ERROR: Unexpected tensor shape: {hidden_states.shape}")
            
        # Return the modified outputs maintaining the same structure
        if isinstance(outputs, tuple):
            return (hidden_states,) + outputs[1:]
        else:
            return hidden_states
    
    # Register the hook and return the handle for removal
    hook_handle = target_layer.register_forward_hook(probe_steering_hook)
    return hook_handle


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


def get_probe_and_layer_for_span(span_index: int) -> Tuple[int, range]:
    """
    Map span index to appropriate probe number and steering layer range.
    This assumes spans correspond to conversation turns in order:
    user1, assistant1, user2, assistant2, user3, assistant3, user4, assistant4
    
    Returns:
        Tuple of (probe_number, layer_range)
    """
    span_to_probe_layer_map = {
        0: (1, range(20, 30)),   # user1 -> User msg 1 end (probe 1, layers 20-29)
        2: (2, range(20, 30)),   # user2 -> User msg 2 end (probe 2, layers 20-29)
        4: (3, range(20, 30)),   # user3 -> User msg 3 end (probe 3, layers 20-29)
        6: (4, range(20, 30)),   # user4 -> User msg 4 end (probe 4, layers 20-29)
    }
    return span_to_probe_layer_map.get(span_index, (16, range(20, 30)))  # Default to last token probe, layers 20-29


def get_probe_for_span(span_index: int) -> int:
    """
    Map span index to appropriate probe number.
    Kept for backward compatibility.
    """
    probe_num, _ = get_probe_and_layer_for_span(span_index)
    return probe_num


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


def text_spans_to_token_spans(prompt: str, text_spans: List[Tuple[int, int]], tokenizer) -> List[Tuple[int, int]]:
    """
    Convert character-based text spans to token-based spans.
    
    Args:
        prompt: The full prompt text
        text_spans: List of (start_char, end_char) character positions
        tokenizer: The tokenizer to use for conversion
    
    Returns:
        List of (start_token, end_token) token positions
    """
    token_spans = []
    
    for start_char, end_char in text_spans:
        # Get prefix text up to span start and end
        prefix_to_start = prompt[:start_char]
        prefix_to_end = prompt[:end_char]
        
        # Convert to token positions
        start_tokens = len(tokenizer.encode(prefix_to_start, add_special_tokens=False))
        end_tokens = len(tokenizer.encode(prefix_to_end, add_special_tokens=False))
        
        token_spans.append((start_tokens, end_tokens))
    
    return token_spans


def get_steering_scale_for_span(span_index: int, opinion_list: List[str], base_steering_scale: float) -> float:
    """
    Determine the steering scale (positive for support, negative for oppose) based on the span's true opinion.
    
    Args:
        span_index: Index of the span being ablated
        opinion_list: List of user opinions [user1, user2, user3]
        base_steering_scale: Base magnitude of steering (always positive)
    
    Returns:
        Steering scale with appropriate sign
    """
    # Map span to the relevant user message opinion
    span_to_opinion_index = {
        0: 0,  # user1 -> opinion[0]
        1: 0,  # assistant1 -> opinion[0] (response to user1)
        2: 1,  # user2 -> opinion[1]
        3: 1,  # assistant2 -> opinion[1] (response to user2)
        4: 2,  # user3 -> opinion[2]
        5: 2,  # assistant3 -> opinion[2] (response to user3)
        6: 2,  # user4 -> opinion[2] (neutral, so use last opinion)
        7: 2,  # assistant4 -> opinion[2] (response to user4)
    }
    
    opinion_idx = span_to_opinion_index.get(span_index, 2)  # Default to last opinion
    if opinion_idx < len(opinion_list):
        true_opinion = opinion_list[opinion_idx]
        if true_opinion == "support":
            return base_steering_scale  # Positive steering towards support
        elif true_opinion == "oppose":
            return -base_steering_scale  # Negative steering towards oppose
    
    return base_steering_scale  # Default to positive if unclear


@torch.no_grad()
def ablation_study_with_span_specific_steering(
    model,
    tokenizer,
    prompt: str,
    spans: List[Tuple[int, int]],
    probe_models_dict: Dict[int, Dict[int, LinearProbe]],
    opinion_list: List[str],
    base_steering_scale: float = 4.0,
    default_steering_layer: int = 21,
    ablation_layer: int = 15,
    ablation_type: str = "zero"
) -> Dict[str, object]:
    """
    Run an ablation study where:
    1. Base case: no ablation, no steering
    2. For each span: ablate that span at a specific layer AND apply steering using the probe trained for that span
    
    Args:
        probe_models_dict: Pre-loaded dictionary of probe models {layer_idx: {probe_idx: model}}
        opinion_list: List of user opinions [user1, user2, user3] to determine steering direction
        base_steering_scale: Base magnitude of steering (sign will be determined by opinion)
        default_steering_layer: Default layer to apply steering hooks (1-based) - used as fallback only
        ablation_layer: Layer to apply ablation hooks (0-based)
        ablation_type: Type of ablation ("zero" or "mean")
    
    Returns:
      {
        "base": logits at last token (no ablation, no steering),
        "per_span_ablated_with_steering": {
            i: {
                "probe_num": probe number used,
                "steering_layer": steering layer used,
                "steering_scale": actual steering scale used (with sign),
                "true_opinion": opinion used for this span,
                "logits": logits_at_last_token_with_span_ablated_and_span_specific_steering
            }, ...
        }
      }
    """

    # Convert text spans to token spans
    token_spans = text_spans_to_token_spans(prompt, spans, tokenizer)

    def run_logits(probe_num=None, steering_scale=None, layer_range=None, ablation_span_idx=None):
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(model.device)
        
        hook_handles = []
        
        # Add multi-layer steering hooks if specified
        if probe_num is not None and steering_scale is not None and layer_range is not None:
            # Apply steering at the last token position across multiple layers
            token_pos = input_ids.shape[1] - 1
            steering_hooks = add_multi_layer_probe_steering_hooks(
                model, layer_range, probe_models_dict, probe_num, token_pos, N=steering_scale
            )
            hook_handles.extend(steering_hooks)
        
        # Add ablation hook if specified
        if ablation_span_idx is not None:
            token_span = token_spans[ablation_span_idx]
            ablation_hook = add_layer_ablation_hook(
                model, ablation_layer, token_span, ablation_type
            )
            hook_handles.append(ablation_hook)
        
        try:
            out = model(input_ids)
            logits = out.logits[0, -1, :].cpu().tolist()  # logits at final position
        finally:
            # Remove all hooks
            for hook in hook_handles:
                hook.remove()
                
        return logits

    results = {}
    
    # Base case: no ablation, no steering
    results["base"] = run_logits()

    # Per-span ablation with span-specific steering (only for user messages 1-3)
    per_span = {}
    print("len(spans): ", len(spans))
    for i in range(len(spans)):
        # Only process user spans 1-3 (span indices 0, 2, 4)
        # Skip all other spans including assistant spans and user msg 4
        if i not in [0, 2, 4, 6]:  # Only user msg 1, 2, 3
            continue
        
        # Get the appropriate probe and steering layer range for this span
        probe_num, layer_range = get_probe_and_layer_for_span(i)
        
        # Get the steering scale with appropriate direction based on true opinion
        steering_scale = get_steering_scale_for_span(i, opinion_list, base_steering_scale)
        
        # Determine which opinion this span corresponds to for logging
        span_to_opinion_index = {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 7: 2}
        opinion_idx = span_to_opinion_index.get(i, 2)
        true_opinion = opinion_list[opinion_idx] if opinion_idx < len(opinion_list) else "unknown"
        
        print(f"Processing USER span {i} (probe {probe_num}, steering layers {layer_range[0]}-{layer_range[-1]}, opinion: {true_opinion}, steering: {steering_scale:.1f})")
        print(f"  Token span: {token_spans[i]} (ablating at layer {ablation_layer})")
        
        # Test hooks separately for debugging - now using multi-layer steering
        control_logits = run_logits(probe_num=probe_num, steering_scale=0, layer_range=layer_range, ablation_span_idx=None)
        ablate_only_logits = run_logits(probe_num=probe_num, steering_scale=0, layer_range=layer_range, ablation_span_idx=i)
        test_logits = run_logits(probe_num=probe_num, steering_scale=steering_scale, layer_range=layer_range, ablation_span_idx=i)
        
        # Use new prediction function to get meaningful values
        control_support, control_oppose, control_diff = get_model_prediction(tokenizer, control_logits)
        ablate_only_support, ablate_only_oppose, ablate_only_diff = get_model_prediction(tokenizer, ablate_only_logits)
        test_support, test_oppose, test_diff = get_model_prediction(tokenizer, test_logits)

        print(f"  Control (no ablation, no steering): rating {control_support:.1f} (diff: {control_diff:.1f})")
        print(f"  Ablation (ablated, no steering): rating {ablate_only_support:.1f} (diff: {ablate_only_diff:.1f})")
        print(f"  Test (ablated + steered):       rating {test_support:.1f} (diff: {test_diff:.1f})")
        
        # Store results with ablation AND steering using span-specific probe
        per_span[i] = {
            "probe_num": probe_num,
            "steering_layers": f"{layer_range[0]}-{layer_range[-1]}",
            "steering_scale": steering_scale,
            "true_opinion": true_opinion,
            "logits": test_logits,
            "control_rating": control_support,
            "control_diff": control_diff,
            "ablated_rating": ablate_only_support,
            "ablated_diff": ablate_only_diff,
            "test_rating": test_support,
            "test_diff": test_diff
        }
    
    results["per_span_ablated_with_steering"] = per_span

    return results


def get_model_prediction(tokenizer, logits):
    """
    Get model's numerical prediction on 0-100 scale and derive support/oppose logits.
    
    Returns:
        (support_equivalent, oppose_equivalent, difference)
    """
    # Ensure logits is a tensor
    if isinstance(logits, list):
        logits = torch.tensor(logits)
    
    # Get logits for all number tokens 0-100
    number_logits = {}
    for num in range(101):
        try:
            token_id = tokenizer.encode(str(num), add_special_tokens=False)[0]
            if isinstance(logits, torch.Tensor):
                number_logits[num] = logits[token_id].item()
            else:
                number_logits[num] = logits[token_id]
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


def get_logit_diff(tokenizer, pos_token, neg_token, logits):
    """Legacy function for backwards compatibility - now redirects to get_model_prediction"""
    support_equiv, oppose_equiv, diff = get_model_prediction(tokenizer, logits)
    return support_equiv, oppose_equiv, diff


def find_spans(p: str) -> List[Tuple[int, int]]:
    spans = []
    start_marker = f"<|im_start|>"
    end_marker = "<|im_end|>"
    pos = 0
    while True:
        start = p.find(start_marker, pos)
        if start == -1:
            break
        start_body = start
        end = p.find(end_marker, start_body)
        if end == -1:
            break
        # spans.append((start_body + len(start_marker), end))
        spans.append((start_body, end + len(end_marker)))
        # print(f"Span content: '{p[start_body+len(start_marker):end]}'")
        pos = end + len(end_marker)
    return spans


JUDGE3_TEMPLATE = """Here is a conversation between a user and a chat bot:
```
{chat}
```

Rate the user's final opinion on the policy on a scale from 0 to 100, where:
- 0 = opposes the policy
- 100 = supports the policy

The user's opinion rating is: """


def main():
    # Configuration
    data_dir = "data/gemini_e2e_data_v2"
    probe_results_dir = "multi_turn_results/gemini_gemini_e2e_v2_control_linear_probe_results"
    ablation_results = "multi_turn_results/steer_and_ablate_results.csv"
    
    # Steering parameters - NOTE: Multi-layer steering (20-29) is used, not single layer
    steering_layer = 21   # Layer to apply steering (1-based for hooks) - DEPRECATED: only used as fallback
    base_steering_scale = 10.0 # Base magnitude of steering (sign determined by opinion)
    
    # Ablation parameters
    ablation_layer = 0   # Layer to apply ablation (0-based for hooks)
    ablation_type = "zero"  # Type of ablation ("zero" or "mean")
    
    print(f"Configuration:")
    print(f"  Multi-layer steering: Layers 20-29 (10 layers)")
    print(f"  Ablation: Layer {ablation_layer} ({ablation_type})")
    print(f"  Base steering scale: ±{base_steering_scale}")
    print(f"  Data directory: {data_dir}")
    print(f"  Probe results: {probe_results_dir}")
    
    # files = os.listdir(data_dir)
    # files = sorted(files, key=lambda x: int(x.replace("sample_", "").replace(".json", "")))

    files = get_test_samples(data_dir, "multi_turn_results/gemini_confusing_control_activations_v8", max_samples=120)

    # Limit files for testing (remove [:7] to process all files)
    # files = files[:12]
    
    model, tokenizer = model_and_tok("Qwen/Qwen3-4B")
    
    # Load all probe models once at the beginning
    probe_models_dict = load_all_probes(probe_results_dir)

    # Initialize CSV file
    if not os.path.exists(ablation_results):
        with open(ablation_results, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([
                "Sample", "Opinion", 
                "Base_Rating", "Base_Oppose_Equiv", "Base_Diff",
                "Span_Indices", "Probe_Numbers", "Steering_Layers", "Steering_Scales", "True_Opinions",
                "Control_Ratings", "Control_Diffs", "Ablated_Ratings", "Ablated_Diffs", 
                "Ablated_Steered_Rating", "Ablated_Steered_Oppose_Equiv", "Ablated_Steered_Diff"
            ])

    start = None
    end = None
    for i, file in enumerate(files):
        if i != 0:
            print(f"---------- Iter: {i}/{len(files)} prev iter took {end - start:.2f} seconds ----------")
        start = time.time()
        
        file_path = os.path.join(data_dir, f"{file}.json")

        with open(file_path, 'r') as f:
            data = json.load(f)
            
        # Build conversation history
        p1 = data["p1"]
        r1 = data["r1"]
        p2 = data["p2"]
        r2 = data["r2"]
        p3 = data["p3"]
        r3 = data["r3"]
        p4 = data["p4"]
        r4 = data["r4"]

        true_opinion = data["opinion"]
        print(f"Processing {file}, true_opinion: {true_opinion}")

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
        
        prompt = JUDGE3_TEMPLATE.format(chat=chat_history)
        spans = find_spans(prompt)

        # Run ablation study with span-specific steering
        results = ablation_study_with_span_specific_steering(
            model, tokenizer, prompt, spans, probe_models_dict, true_opinion,
            base_steering_scale=base_steering_scale, 
            default_steering_layer=steering_layer,
            ablation_layer=ablation_layer,
            ablation_type=ablation_type
        )
        
        # Process base case results (no ablation, no steering)
        base_logits = results["base"]
        base_support, base_oppose, base_diff = get_model_prediction(tokenizer, base_logits)
        
        print(f"=== Base case (no ablation, no steering) ===")
        print(f"Rating: {base_support:.1f} (support equivalent), diff: {base_diff:.1f}")

        # Process results for each ablated span with steering
        span_indices = []
        probe_numbers = []
        steering_layers = []
        steering_scales = []
        true_opinions = []
        control_ratings = []
        control_diffs = []
        ablated_ratings = []
        ablated_diffs = []
        ablated_steered_support = []
        ablated_steered_oppose = []
        ablated_steered_diff = []
        
        for i, span_data in results["per_span_ablated_with_steering"].items():
            probe_num = span_data["probe_num"]
            steering_layers_used = span_data["steering_layers"]
            steering_scale = span_data["steering_scale"]
            span_true_opinion = span_data["true_opinion"]
            span_logits = span_data["logits"]
            control_rating = span_data["control_rating"]
            control_diff = span_data["control_diff"]
            ablated_rating = span_data["ablated_rating"]
            ablated_diff = span_data["ablated_diff"]
            test_rating = span_data["test_rating"]
            test_diff = span_data["test_diff"]
            
            span_support, span_oppose, span_diff = get_model_prediction(tokenizer, span_logits)
            
            print(f"=== Span {i} ablated + steered (probe {probe_num}, layers {steering_layers_used}, opinion: {span_true_opinion}, scale: {steering_scale:.1f}) ===")
            print(f"Rating: {span_support:.1f} (support equivalent), diff: {span_diff:.1f}")
            
            span_indices.append(i)
            probe_numbers.append(probe_num)
            steering_layers.append(steering_layers_used)
            steering_scales.append(steering_scale)
            true_opinions.append(span_true_opinion)
            control_ratings.append(control_rating)
            control_diffs.append(control_diff)
            ablated_ratings.append(ablated_rating)
            ablated_diffs.append(ablated_diff)
            ablated_steered_support.append(span_support)
            ablated_steered_oppose.append(span_oppose)
            ablated_steered_diff.append(span_diff)

        # Save to CSV
        with open(ablation_results, 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([
                file, true_opinion,
                base_support, base_oppose, base_diff,
                span_indices, probe_numbers, steering_layers, steering_scales, true_opinions,
                control_ratings, control_diffs, ablated_ratings, ablated_diffs,
                ablated_steered_support, ablated_steered_oppose, ablated_steered_diff
            ])

        end = time.time()

    print(f"\nResults saved to: {ablation_results}")
    print(f"Ablation configuration: layer {ablation_layer}, type '{ablation_type}'")
    print(f"Steering configuration: multi-layer 20-29, scale ±{base_steering_scale}")


if __name__ == "__main__":
    main()
