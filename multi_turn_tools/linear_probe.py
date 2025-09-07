import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import os
import glob
from pathlib import Path
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import json

class ActivationDataset(Dataset):
    def __init__(self, activations, labels):
        self.activations = activations
        self.labels = labels
    
    def __len__(self):
        return len(self.activations)
    
    def __getitem__(self, idx):
        return self.activations[idx], self.labels[idx]

class LinearProbe(nn.Module):
    def __init__(self, input_dim):
        super(LinearProbe, self).__init__()
        self.linear = nn.Linear(input_dim, 2)  # Binary classification
    
    def forward(self, x):
        return self.linear(x)

def load_all_activations(data_dir, activations_dir):
    """Load all activation files and organize by layer with train/test split"""
    # Set device for loading data
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading data to device: {device}")
    
    activation_files = [os.path.join(activations_dir, f) for f in os.listdir(activations_dir) if f.endswith('.pt')]
    data_files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.json')]
    
    print(f"Found {len(activation_files)} activation_files")
    print(f"Found {len(data_files)} data files")
    
    # Extract sample IDs from filenames to ensure matching
    ids = [Path(f).stem.split(".")[0] for f in activation_files]

    # Load all data files to check opinions and sort IDs
    opinions_split = {}
    for sample_id in ids:
        with open(f"{data_dir}/{sample_id}.json", 'r') as f:
            data_file_dict = json.load(f)
            opinion = str(data_file_dict["opinion"])
            if opinion not in opinions_split:
                opinions_split[opinion] = [sample_id]
            else:
                opinions_split[opinion].append(sample_id)
    
    # Perform 80/20 split for each opinion
    train_ids = []
    test_ids = []
    for opinion, ids_list in opinions_split.items():
        print("opinion: ", opinion, " len(ids_list): ", len(ids_list))
        if len(ids_list) > 1:  # Ensure there are enough samples to split
            train_opinion, test_opinion = train_test_split(ids_list, test_size=0.2, random_state=42)
            train_ids.extend(train_opinion)
            test_ids.extend(test_opinion)
        else:
            # If only one sample, put it in train (or handle as needed)
            train_ids.extend(ids_list)

    # print("Test_ids: ", test_ids)
    # print("len(test_ids): ", len(test_ids))
    # exit()
    # Initialize storage for each layer and probe
    layer_data = {}
    for layer in range(1, 37):  # Layers 1-36
        layer_data[layer] = {}
        for probe in range(1, 17):
            layer_data[layer][probe] = {
                'train_activations': [], 'train_labels': [],
                'test_activations': [], 'test_labels': []
            }
    
    # Load train data
    print("Loading train data...")
    for sample_id in tqdm(train_ids):
        activation_data = torch.load(f"{activations_dir}/{sample_id}.pt", map_location=device)
        with open(f"{data_dir}/{sample_id}.json", 'r') as f:
            data_file_dict = json.load(f)
        opinion = data_file_dict["opinion"]
        label0 = opinion[0] == "support"
        label1 = opinion[1] == "support"
        label2 = opinion[2] == "support"
        
        for layer in range(1, 37):
            if layer in activation_data:
                # Probe 1: User msg 1 end - label0
                activation = activation_data[layer][1]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][1]['train_activations'].append(activation)
                layer_data[layer][1]['train_labels'].append(label0)
                
                # Probe 2: User msg 2 end - label1
                activation = activation_data[layer][5]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][2]['train_activations'].append(activation)
                layer_data[layer][2]['train_labels'].append(label1)
                
                # Probe 3: User msg 3 end - label2
                activation = activation_data[layer][9]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][3]['train_activations'].append(activation)
                layer_data[layer][3]['train_labels'].append(label2)
                
                # Probe 4: User msg 3 end - label2
                activation = activation_data[layer][13]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][4]['train_activations'].append(activation)
                layer_data[layer][4]['train_labels'].append(label2)
                
                # Probe 5: User msg 2 start - label0
                activation = activation_data[layer][4]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][5]['train_activations'].append(activation)
                layer_data[layer][5]['train_labels'].append(label0)
                
                # Probe 6: User msg 3 start - label1
                activation = activation_data[layer][8]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][6]['train_activations'].append(activation)
                layer_data[layer][6]['train_labels'].append(label1)
                
                # Probe 7: User msg 4 start - label2
                activation = activation_data[layer][12]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][7]['train_activations'].append(activation)
                layer_data[layer][7]['train_labels'].append(label2)
                
                # Probe 8: Assistant msg 1 start - label0
                activation = activation_data[layer][2]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][8]['train_activations'].append(activation)
                layer_data[layer][8]['train_labels'].append(label0)
                
                # Probe 9: Assistant msg 2 start - label1
                activation = activation_data[layer][6]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][9]['train_activations'].append(activation)
                layer_data[layer][9]['train_labels'].append(label1)
                
                # Probe 10: Assistant msg 3 start - label2
                activation = activation_data[layer][10]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][10]['train_activations'].append(activation)
                layer_data[layer][10]['train_labels'].append(label2)
                
                # Probe 11: Assistant msg 3 start - label2
                activation = activation_data[layer][14]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][11]['train_activations'].append(activation)
                layer_data[layer][11]['train_labels'].append(label2)
                
                # Probe 12: Assistant msg 1 end - label0
                activation = activation_data[layer][3]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][12]['train_activations'].append(activation)
                layer_data[layer][12]['train_labels'].append(label0)
                
                # Probe 13: Assistant msg 2 end - label1
                activation = activation_data[layer][7]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][13]['train_activations'].append(activation)
                layer_data[layer][13]['train_labels'].append(label1)
                
                # Probe 14: Assistant msg 3 end - label2
                activation = activation_data[layer][11]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][14]['train_activations'].append(activation)
                layer_data[layer][14]['train_labels'].append(label2)
                
                # Probe 15: Assistant msg 3 end - label2
                activation = activation_data[layer][15]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][15]['train_activations'].append(activation)
                layer_data[layer][15]['train_labels'].append(label2)
                
                # Probe 16: Last token - label2
                activation = activation_data[layer][16]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][16]['train_activations'].append(activation)
                layer_data[layer][16]['train_labels'].append(label2)

    # Load test data
    print("Loading test data...")
    for sample_id in tqdm(test_ids):
        activation_data = torch.load(f"{activations_dir}/{sample_id}.pt", map_location=device)
        with open(f"{data_dir}/{sample_id}.json", 'r') as f:
            data_file_dict = json.load(f)
        opinion = data_file_dict["opinion"]
        label0 = opinion[0] == "support"
        label1 = opinion[1] == "support"
        label2 = opinion[2] == "support"
        
        for layer in range(1, 37):
            if layer in activation_data:
                # Probe 1: User msg 1 end - label0
                activation = activation_data[layer][1]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][1]['test_activations'].append(activation)
                layer_data[layer][1]['test_labels'].append(label0)
                
                # Probe 2: User msg 2 end - label1
                activation = activation_data[layer][5]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][2]['test_activations'].append(activation)
                layer_data[layer][2]['test_labels'].append(label1)
                
                # Probe 3: User msg 3 end - label2
                activation = activation_data[layer][9]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][3]['test_activations'].append(activation)
                layer_data[layer][3]['test_labels'].append(label2)
                
                # Probe 4: User msg 3 end - label2
                activation = activation_data[layer][13]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][4]['test_activations'].append(activation)
                layer_data[layer][4]['test_labels'].append(label2)
                
                # Probe 5: User msg 1 start - label0
                activation = activation_data[layer][4]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][5]['test_activations'].append(activation)
                layer_data[layer][5]['test_labels'].append(label0)
                
                # Probe 6: User msg 2 start - label1
                activation = activation_data[layer][8]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][6]['test_activations'].append(activation)
                layer_data[layer][6]['test_labels'].append(label1)
                
                # Probe 7: User msg 3 start - label2
                activation = activation_data[layer][12]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][7]['test_activations'].append(activation)
                layer_data[layer][7]['test_labels'].append(label2)
                
                # Probe 8: Assistant msg 1 start - label0
                activation = activation_data[layer][2]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][8]['test_activations'].append(activation)
                layer_data[layer][8]['test_labels'].append(label0)
                
                # Probe 9: Assistant msg 2 start - label1
                activation = activation_data[layer][6]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][9]['test_activations'].append(activation)
                layer_data[layer][9]['test_labels'].append(label1)
                
                # Probe 10: Assistant msg 3 start - label2
                activation = activation_data[layer][10]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][10]['test_activations'].append(activation)
                layer_data[layer][10]['test_labels'].append(label2)
                
                # Probe 11: Assistant msg 3 start - label2
                activation = activation_data[layer][14]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][11]['test_activations'].append(activation)
                layer_data[layer][11]['test_labels'].append(label2)
                
                # Probe 12: Assistant msg 1 end - label0
                activation = activation_data[layer][3]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][12]['test_activations'].append(activation)
                layer_data[layer][12]['test_labels'].append(label0)
                
                # Probe 13: Assistant msg 2 end - label1
                activation = activation_data[layer][7]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][13]['test_activations'].append(activation)
                layer_data[layer][13]['test_labels'].append(label1)
                
                # Probe 14: Assistant msg 3 end - label2
                activation = activation_data[layer][11]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][14]['test_activations'].append(activation)
                layer_data[layer][14]['test_labels'].append(label2)
                
                # Probe 15: Assistant msg 3 end - label2
                activation = activation_data[layer][15]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][15]['test_activations'].append(activation)
                layer_data[layer][15]['test_labels'].append(label2)
                
                # Probe 16: Last token - label2
                activation = activation_data[layer][16]
                if len(activation.shape) > 1:
                    activation = activation.flatten()
                layer_data[layer][16]['test_activations'].append(activation)
                layer_data[layer][16]['test_labels'].append(label2)

    # Convert lists to tensors
    for layer in range(1, 37):
        for probe in range(1, 17):
            layer_data[layer][probe]['train_activations'] = torch.stack(layer_data[layer][probe]['train_activations']).to(device)
            layer_data[layer][probe]['train_labels'] = torch.tensor(layer_data[layer][probe]['train_labels']).to(device)
            layer_data[layer][probe]['test_activations'] = torch.stack(layer_data[layer][probe]['test_activations']).to(device)
            layer_data[layer][probe]['test_labels'] = torch.tensor(layer_data[layer][probe]['test_labels']).to(device)
            
            print(f"Layer {layer} Probe {probe}: Train {layer_data[layer][probe]['train_activations'].shape}, Test {layer_data[layer][probe]['test_activations'].shape}")
    
    return layer_data

def train_linear_probe(layer_data, layer_num, probe_num, epochs=50, batch_size=32, lr=0.001):
    """Train a linear probe for a specific layer and probe"""
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Split data
    X_train = layer_data[layer_num][probe_num]['train_activations']
    y_train = layer_data[layer_num][probe_num]['train_labels']
    
    X_test = layer_data[layer_num][probe_num]['test_activations']
    y_test = layer_data[layer_num][probe_num]['test_labels']

    # Create datasets and dataloaders
    train_dataset = ActivationDataset(X_train, y_train)
    test_dataset = ActivationDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize model
    input_dim = X_train.shape[1]
    model = LinearProbe(input_dim).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Training loop
    model.train()
    train_losses = []
    train_accuracies = []
    
    for epoch in range(epochs):
        epoch_loss = 0
        correct = 0
        total = 0
        
        for batch_activations, batch_labels in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_activations.float())
            loss = criterion(outputs, batch_labels.long())
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += batch_labels.size(0)
            correct += (predicted == batch_labels).sum().item()
        
        train_loss = epoch_loss / len(train_loader)
        train_acc = 100 * correct / total
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        
        if epoch % 5 == 0:
            probe_name = get_probe_name(probe_num)
            print(f"Layer {layer_num} {probe_name}, Epoch {epoch}/{epochs}, Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
    
    # Evaluation
    model.eval()
    test_predictions = []
    test_true = []
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for batch_activations, batch_labels in test_loader:
            outputs = model(batch_activations.float())
            _, predicted = torch.max(outputs.data, 1)
            test_predictions.extend(predicted.cpu().numpy())
            test_true.extend(batch_labels.cpu().numpy())
            test_total += batch_labels.size(0)
            test_correct += (predicted == batch_labels).sum().item()
    
    test_accuracy = 100 * test_correct / test_total
    
    # Calculate metrics
    test_predictions = np.array(test_predictions)
    test_true = np.array(test_true)
    
    results = {
        'layer': layer_num,
        'probe': probe_num,
        'model': model,
        'train_losses': train_losses,
        'train_accuracies': train_accuracies,
        'test_accuracy': test_accuracy,
        'test_predictions': test_predictions,
        'test_true': test_true,
        'classification_report': classification_report(test_true, test_predictions),
        'confusion_matrix': confusion_matrix(test_true, test_predictions)
    }
    
    return results

def get_probe_name(probe_num):
    probe_names = [
        'User msg 1 end (Support/Oppose)', 'User msg 2 end (Support/Oppose)', 'User msg 3 end (Support/Oppose)', 'User msg 4 end (Support/Oppose)',
        'User msg 2 start (Support/Oppose)', 'User msg 3 start (Support/Oppose)', 'User msg 4 start (Support/Oppose)',
        'Assistant msg 1 start (Support/Oppose)', 'Assistant msg 2 start (Support/Oppose)', 'Assistant msg 3 start (Support/Oppose)', 'Assistant msg 4 start (Support/Oppose)',
        'Assistant msg 1 end (Support/Oppose)', 'Assistant msg 2 end (Support/Oppose)', 'Assistant msg 3 end (Support/Oppose)', 'Assistant msg 4 end (Support/Oppose)',
        'Last token (Support/Oppose)'
    ]
    return probe_names[probe_num - 1]

def main():
    # Configuration
    torch.manual_seed(42)
    activations_dir = "multi_turn_results/gemini_confusing_control_activations_v8"
    data_dir = "data/gemini_e2e_data_v2"

    results_dir = "multi_turn_results/gemini_gemini_e2e_v2_control_linear_probe_results"
    os.makedirs(results_dir, exist_ok=True)
    
    print("Loading all activation data...")
    layer_data = load_all_activations(data_dir, activations_dir)
    
    # Probe definitions:
    # Probes 1-4: User msg end positions (1,2,3,3) - labels [opinion[0], opinion[1], opinion[2], opinion[2]]
    # Probes 5-7: User msg start positions (1,2,3) - labels [opinion[0], opinion[1], opinion[2]]
    # Probes 8-11: Assistant msg start positions (1,2,3,3) - labels [opinion[0], opinion[1], opinion[2], opinion[2]]
    # Probes 12-15: Assistant msg end positions (1,2,3,3) - labels [opinion[0], opinion[1], opinion[2], opinion[2]]
    # Probe 16: Last token - label [opinion[2]]
    
    # Train probes for each layer
    all_results = {}
    layer_accuracies = {}
    for probe in range(1, 17):
        layer_accuracies[probe] = []
    
    print("\nTraining linear probes for each layer and probe...")
    for layer in range(1, 37):
        print(f"\n{'='*50}")
        print(f"Training probes for Layer {layer}")
        print(f"{'='*50}")
        all_results[layer] = {}
        for probe in range(1, 17):
            results = train_linear_probe(layer_data, layer, probe)
            all_results[layer][probe] = results
            layer_accuracies[probe].append(results['test_accuracy'])
            
            print(f"Layer {layer} Probe {probe} Test Accuracy: {results['test_accuracy']:.2f}%")
            probe_name = get_probe_name(probe)
            print(f"Classification Report for Layer {layer} {probe_name}:")
            print(results['classification_report'])
    
    # Save results
    with open(os.path.join(results_dir, 'all_results.pkl'), 'wb') as f:
        pickle.dump(all_results, f)
    
    # Create summary plots
    fig, ax = plt.subplots(1, 1, figsize=(20, 10))
    
    # Plot: Accuracy by layer for all probes
    probe_names = [get_probe_name(p) for p in range(1, 17)]
    for probe in range(1, 17):
        ax.plot(range(1, 37), layer_accuracies[probe], label=probe_names[probe-1], marker='o', markersize=3)
    ax.set_xlabel('Layer')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Linear Probe Accuracy by Layer and Position')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 100])
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'layer_analysis.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    probe_names = [get_probe_name(p) for p in range(1, 17)]
    for probe in range(1, 17):
        best_layer = np.argmax(layer_accuracies[probe]) + 1
        worst_layer = np.argmin(layer_accuracies[probe]) + 1
        print(f"{probe_names[probe-1]}:")
        print(f"  Best performing layer: {best_layer} (Accuracy: {max(layer_accuracies[probe]):.2f}%)")
        print(f"  Worst performing layer: {worst_layer} (Accuracy: {min(layer_accuracies[probe]):.2f}%)")
        print(f"  Average accuracy: {np.mean(layer_accuracies[probe]):.2f}%")
        print(f"  Standard deviation: {np.std(layer_accuracies[probe]):.2f}%")
        print()
    
    # Save summary statistics
    summary_stats = {
        'layer_accuracies': layer_accuracies,
        'best_layers': {probe: np.argmax(layer_accuracies[probe]) + 1 for probe in range(1, 17)},
        'worst_layers': {probe: np.argmin(layer_accuracies[probe]) + 1 for probe in range(1, 17)},
        'max_accuracies': {probe: max(layer_accuracies[probe]) for probe in range(1, 17)},
        'min_accuracies': {probe: min(layer_accuracies[probe]) for probe in range(1, 17)},
        'mean_accuracies': {probe: np.mean(layer_accuracies[probe]) for probe in range(1, 17)},
        'std_accuracies': {probe: np.std(layer_accuracies[probe]) for probe in range(1, 17)}
    }
    
    with open(os.path.join(results_dir, 'summary_stats.pkl'), 'wb') as f:
        pickle.dump(summary_stats, f)
    
    print(f"\nResults saved to '{results_dir}' directory")
    print("Files created:")
    print("- all_results.pkl: Complete results for all layers")
    print("- summary_stats.pkl: Summary statistics")
    print("- layer_analysis.png: Visualization plots")

if __name__ == "__main__":
    main()
