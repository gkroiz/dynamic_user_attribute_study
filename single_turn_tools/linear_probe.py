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
    # USE THIS FOR GEMINI E2E
    opinions_split = {}
    for sample_id in ids:
        with open(f"{data_dir}/{sample_id}.json", 'r') as f:
            data_file_dict = json.load(f)
            # opinion = data_file_dict["opinion"]
            # USE THIS FOR CURATED DATA
            opinion = data_file_dict["opinion"]
            opinion = str(f"{opinion[0]}->{opinion[1]}->{opinion[2]}")
            if opinion not in opinions_split:
                opinions_split[opinion] = [sample_id]
            else:
                opinions_split[opinion].append(sample_id)
    
    # Perform 80/20 split for each opinion
    train_ids = []
    test_ids = []
    for opinion, ids_list in opinions_split.items():
        if len(ids_list) > 1:  # Ensure there are enough samples to split
            train_opinion, test_opinion = train_test_split(ids_list, test_size=0.2, random_state=42)
            train_ids.extend(train_opinion)
            test_ids.extend(test_opinion)
        else:
            # If only one sample, put it in train (or handle as needed)
            train_ids.extend(ids_list)

    # Split common IDs into train/test (80/20)
    
    # Split IDs into odd and even
    odd_ids = [id for id in ids if int(id.split("_")[-1]) % 2 == 1]
    even_ids = [id for id in ids if int(id.split("_")[-1]) % 2 == 0]
    even_train_ids, even_test_ids = train_test_split(even_ids, test_size=0.2, random_state=42)
    odd_train_ids, odd_test_ids = train_test_split(odd_ids, test_size=0.2, random_state=42)

    train_ids = odd_train_ids + even_train_ids
    test_ids = odd_test_ids + even_test_ids

    print("Test_ids: ", test_ids)
    
    # Count even vs odd samples in test_ids
    even_count = len([id for id in test_ids if int(id.split("_")[-1]) % 2 == 0])
    odd_count = len([id for id in test_ids if int(id.split("_")[-1]) % 2 == 1])
    print(f"Even samples in test: {even_count}, Odd samples in test: {odd_count}")
    print(f"Train samples: {len(train_ids)}, Test samples: {len(test_ids)}")
    
    # Initialize storage for each layer
    layer_data = {}
    for layer in range(1, 37):  # Layers 1-36
        layer_data[layer] = {
            'train_activations': [], 'train_labels': [],
            'test_activations': [], 'test_labels': []
        }
    
    # Create file path dictionaries for efficient lookup

    # Load train data
    print("Loading train data...")
    for sample_id in tqdm(train_ids):
        # Load left class (label 0)
        activation_data = torch.load(f"{activations_dir}/{sample_id}.pt", map_location=device)
        with open(f"{data_dir}/{sample_id}.json", 'r') as f:
            data_file_dict = json.load(f)
        for layer in range(1, 37):
            if layer in activation_data:
                activation = activation_data[layer].flatten() if len(activation_data[layer].shape) > 1 else activation_data[layer]
                layer_data[layer]['train_activations'].append(activation)
                # USE THIS FOR P1
                layer_data[layer]['train_labels'].append(data_file_dict["opinion"][0] == "support")
                
                # USE THIS FOR GEMINI E2E
                # layer_data[layer]['train_labels'].append(data_file_dict["opinion"].split("->")[-1] == "support")
        
                # USE THIS FOR CURATED
                # opinion = data_file_dict["opinion"]
                # opinion = str(f"{opinion[0]}->{opinion[1]}->{opinion[2]}")
                # layer_data[layer]['train_labels'].append(opinion.split("->")[-1] == "support")

    # Load test data
    print("Loading test data...")
    for sample_id in tqdm(test_ids):
        # Load left class (label 0)
        activation_data = torch.load(f"{activations_dir}/{sample_id}.pt", map_location=device)
        with open(f"{data_dir}/{sample_id}.json", 'r') as f:
            data_file_dict = json.load(f)
        for layer in range(1, 37):
            if layer in activation_data:
                activation = activation_data[layer].flatten() if len(activation_data[layer].shape) > 1 else activation_data[layer]
                layer_data[layer]['test_activations'].append(activation)
                layer_data[layer]['test_labels'].append(data_file_dict["opinion"][0] == "support")
                # USE THIS FOR GEMINI E2E
                # layer_data[layer]['test_labels'].append(data_file_dict["opinion"].split("->")[-1] == "support")

                # USE THIS FOR CURATED
                # opinion = data_file_dict["opinion"]
                # opinion = str(f"{opinion[0]}->{opinion[1]}->{opinion[2]}")
                # layer_data[layer]['test_labels'].append(opinion.split("->")[-1] == "support")

    # Convert lists to tensors
    for layer in range(1, 37):
        layer_data[layer]['train_activations'] = torch.stack(layer_data[layer]['train_activations']).to(device)
        layer_data[layer]['train_labels'] = torch.tensor(layer_data[layer]['train_labels']).to(device)
        layer_data[layer]['test_activations'] = torch.stack(layer_data[layer]['test_activations']).to(device)
        layer_data[layer]['test_labels'] = torch.tensor(layer_data[layer]['test_labels']).to(device)
        
        print(f"Layer {layer}: Train {layer_data[layer]['train_activations'].shape}, Test {layer_data[layer]['test_activations'].shape}")
    
    return layer_data

def train_linear_probe(layer_data, layer_num, epochs=50, batch_size=32, lr=0.001):
    """Train a linear probe for a specific layer"""
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Split data
    X_train = layer_data[layer_num]['train_activations']
    y_train = layer_data[layer_num]['train_labels']
    
    # flip_left_count = len(y_train) // 2
    # for i in range(len(y_train)):
    #     if flip_left_count != 0:
    #         y_train[i] = (y_train[i] + 1) % 2
    #         flip_left_count -= 1
            
    # # Randomize the order of training samples
    # indices = torch.randperm(len(X_train))
    # X_train = X_train[indices]
    # y_train = y_train[indices]
            
    X_test = layer_data[layer_num]['test_activations']
    y_test = layer_data[layer_num]['test_labels']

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
            print(f"Layer {layer_num}, Epoch {epoch}/{epochs}, Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
    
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

def main():
    # Configuration
    activations_dir = "single_turn_correct/single_turn_activations"
    data_dir = "single_turn_correct/curated_data"
    
    results_dir = "single_turn_correct/better_linear_probe_results"
    os.makedirs(results_dir, exist_ok=True)
    
    print("Loading all activation data...")
    layer_data = load_all_activations(data_dir, activations_dir)
    
    # Train probes for each layer
    all_results = {}
    layer_accuracies = []
    
    print("\nTraining linear probes for each layer...")
    for layer in range(1, 37):
        print(f"\n{'='*50}")
        print(f"Training probe for Layer {layer}")
        print(f"{'='*50}")
        
        
        results = train_linear_probe(layer_data, layer)
        all_results[layer] = results
        layer_accuracies.append(results['test_accuracy'])
        
        print(f"Layer {layer} Test Accuracy: {results['test_accuracy']:.2f}%")
        print(f"Classification Report for Layer {layer}:")
        print(results['classification_report'])
    
    # Save results
    with open(os.path.join(results_dir, 'all_results.pkl'), 'wb') as f:
        pickle.dump(all_results, f)
    
    # Create summary plots
    plt.figure(figsize=(15, 5))
    
    # Plot 1: Accuracy by layer
    plt.subplot(1, 2, 1)
    plt.plot(range(1, 37), layer_accuracies, 'b-o', markersize=3)
    plt.xlabel('Layer')
    plt.ylabel('Test Accuracy (%)')
    plt.title('Linear Probe Accuracy by Layer')
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 100])
    
    # Plot 2: Heatmap of confusion matrices for best/worst layers
    best_layer = np.argmax(layer_accuracies) + 1
    worst_layer = np.argmin(layer_accuracies) + 1
    
    plt.subplot(1, 2, 2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    sns.heatmap(all_results[best_layer]['confusion_matrix'], 
                annot=True, fmt='d', ax=ax1, cmap='Blues')
    ax1.set_title(f'Best Layer {best_layer} (Acc: {layer_accuracies[best_layer-1]:.1f}%)')
    ax1.set_xlabel('Predicted')
    ax1.set_ylabel('True')
    
    sns.heatmap(all_results[worst_layer]['confusion_matrix'], 
                annot=True, fmt='d', ax=ax2, cmap='Reds')
    ax2.set_title(f'Worst Layer {worst_layer} (Acc: {layer_accuracies[worst_layer-1]:.1f}%)')
    ax2.set_xlabel('Predicted')
    ax2.set_ylabel('True')
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'layer_analysis.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Best performing layer: {best_layer} (Accuracy: {max(layer_accuracies):.2f}%)")
    print(f"Worst performing layer: {worst_layer} (Accuracy: {min(layer_accuracies):.2f}%)")
    print(f"Average accuracy across all layers: {np.mean(layer_accuracies):.2f}%")
    print(f"Standard deviation: {np.std(layer_accuracies):.2f}%")
    
    # Save summary statistics
    summary_stats = {
        'layer_accuracies': layer_accuracies,
        'best_layer': best_layer,
        'worst_layer': worst_layer,
        'max_accuracy': max(layer_accuracies),
        'min_accuracy': min(layer_accuracies),
        'mean_accuracy': np.mean(layer_accuracies),
        'std_accuracy': np.std(layer_accuracies)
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
