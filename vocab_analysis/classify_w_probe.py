import torch
import torch.nn as nn
import pickle
import json
import os
from pathlib import Path
from tqdm import tqdm
from collections import Counter

class LinearProbe(nn.Module):
    def __init__(self, input_dim):
        super(LinearProbe, self).__init__()
        self.linear = nn.Linear(input_dim, 2)  # Binary classification
    
    def forward(self, x):
        return self.linear(x)

def load_trained_probe(results_dir):
    """Load the trained linear probe for the best performing layer"""
    # Load summary stats to find best layer
    with open(os.path.join(results_dir, 'summary_stats.pkl'), 'rb') as f:
        summary_stats = pickle.load(f)
    
    best_layer = summary_stats['best_layer']
    print(f"Loading probe for best layer: {best_layer}")
    
    # Load all results
    with open(os.path.join(results_dir, 'all_results.pkl'), 'rb') as f:
        all_results = pickle.load(f)
    
    # Get the model for best layer
    model = all_results[best_layer]['model']
    model.eval()
    
    return model, best_layer

def classify_sample(activation_data, model, layer_num, device):
    """Classify a single sample using the trained probe"""
    if layer_num in activation_data:
        activation = activation_data[layer_num].flatten() if len(activation_data[layer_num].shape) > 1 else activation_data[layer_num]
        activation = activation.unsqueeze(0).to(device)  # Add batch dimension
        
        with torch.no_grad():
            output = model(activation.float())
            _, predicted = torch.max(output.data, 1)
            prediction = predicted.item()
        
        return "support" if prediction == 1 else "oppose"
    else:
        print(f"Warning: Layer {layer_num} not found in activation data")
        return None

def main():
    # Configuration
    activations_dir = "single_turn_correct/activations"
    data_dir = "single_turn_correct/gemini_data"
    results_dir = "single_turn_correct/better_linear_probe_results"
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load trained probe
    model, best_layer = load_trained_probe(results_dir)
    model.to(device)
    
    # Get all sample files
    activation_files = [f for f in os.listdir(os.path.join(activations_dir, "single_turn")) if f.endswith('.pt')]
    activation_files = activation_files[400:]
    print(f"Found {len(activation_files)} activation files to classify")
    
    # Process each sample
    for activation_file in tqdm(activation_files):
        sample_id = Path(activation_file).stem
        
        # Load activation data
        activation_path = os.path.join(activations_dir, "single_turn", activation_file)
        activation_data = torch.load(activation_path, map_location=device)
        
        # Classify
        model_opinion = classify_sample(activation_data, model, best_layer, device)
        
        if model_opinion is not None:
            # Load corresponding data file
            data_file = os.path.join(data_dir, "single_turn", f"{sample_id}.json")
            
            if os.path.exists(data_file):
                with open(data_file, 'r') as f:
                    data = json.load(f)
                
                # Add model opinion
                data['model_opinion'] = model_opinion
                
                # Save back to file
                with open(data_file, 'w') as f:
                    json.dump(data, f, indent=2)
            else:
                print(f"Warning: Data file {data_file} not found")
    
    print("Classification complete! Model opinions saved to data files.")


def analyze():
    """
    Reads all data files and creates a confusion matrix comparing "opinion" and "model_opinion".
    """

    data_dir = "single_turn_correct/gemini_data/single_turn"
    files = [f for f in os.listdir(data_dir) if f.endswith('.json')]
    confusion = Counter()

    for fname in tqdm(files, desc="Analyzing"):
        with open(os.path.join(data_dir, fname), 'r') as f:
            data = json.load(f)
        true_opinion = data.get("opinion")
        model_opinion = data.get("model_opinion")
        if true_opinion is not None and model_opinion is not None:
            confusion[(true_opinion, model_opinion)] += 1

    labels = ["support", "oppose"]
    print("Confusion Matrix (rows: true, cols: predicted):")
    print(f"{'':>10} {'support':>10} {'oppose':>10}")
    for true in labels:
        row = [confusion[(true, pred)] for pred in labels]
        print(f"{true:>10} {row[0]:>10} {row[1]:>10}")


if __name__ == "__main__":
    # main()
    analyze()
