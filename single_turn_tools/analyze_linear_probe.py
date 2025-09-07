import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import os
import pandas as pd
from linear_probe import LinearProbe  # Import the LinearProbe class

def load_results(results_dir="linear_probe_results"):
    """Load the saved results from linear probe training"""
    all_results_path = os.path.join(results_dir, 'all_results.pkl')
    summary_stats_path = os.path.join(results_dir, 'summary_stats.pkl')
    
    if not os.path.exists(all_results_path):
        raise FileNotFoundError(f"Results file not found: {all_results_path}")
    if not os.path.exists(summary_stats_path):
        raise FileNotFoundError(f"Summary stats file not found: {summary_stats_path}")
    
    with open(all_results_path, 'rb') as f:
        all_results = pickle.load(f)
    
    with open(summary_stats_path, 'rb') as f:
        summary_stats = pickle.load(f)
    
    return all_results, summary_stats

def analyze_layer_performance(all_results, summary_stats):
    """Analyze performance across layers"""
    print("="*60)
    print("LAYER PERFORMANCE ANALYSIS")
    print("="*60)
    
    layer_accuracies = summary_stats['layer_accuracies']
    
    print(f"Best performing layer: {summary_stats['best_layer']} (Accuracy: {summary_stats['max_accuracy']:.2f}%)")
    print(f"Worst performing layer: {summary_stats['worst_layer']} (Accuracy: {summary_stats['min_accuracy']:.2f}%)")
    print(f"Average accuracy across all layers: {summary_stats['mean_accuracy']:.2f}%")
    print(f"Standard deviation: {summary_stats['std_accuracy']:.2f}%")
    print(f"Range: {summary_stats['max_accuracy'] - summary_stats['min_accuracy']:.2f}%")
    
    # Find layers with accuracy > 90%
    high_acc_layers = [i+1 for i, acc in enumerate(layer_accuracies) if acc > 90]
    if high_acc_layers:
        print(f"\nLayers with >90% accuracy: {high_acc_layers}")
    
    # Find layers with accuracy < 60%
    low_acc_layers = [i+1 for i, acc in enumerate(layer_accuracies) if acc < 60]
    if low_acc_layers:
        print(f"Layers with <60% accuracy: {low_acc_layers}")
    
    return layer_accuracies

def plot_layer_accuracy_trend(layer_accuracies, save_dir="linear_probe_results"):
    """Plot accuracy trend across layers"""
    plt.figure(figsize=(12, 6))
    
    layers = list(range(1, len(layer_accuracies) + 1))
    
    plt.plot(layers, layer_accuracies, 'b-', linewidth=2, marker='o', markersize=4)
    plt.xlabel('Layer', fontsize=12, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    plt.title('Linear Probe Accuracy Across Transformer Layers', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # Add horizontal line for mean accuracy
    mean_acc = np.mean(layer_accuracies)
    plt.axhline(y=mean_acc, color='r', linestyle='--', alpha=0.7, 
                label=f'Mean Accuracy: {mean_acc:.1f}%')
    
    # Highlight best and worst layers
    best_idx = np.argmax(layer_accuracies)
    worst_idx = np.argmin(layer_accuracies)
    
    plt.scatter(best_idx + 1, layer_accuracies[best_idx], color='green', s=100, 
                label=f'Best: Layer {best_idx + 1} ({layer_accuracies[best_idx]:.1f}%)', zorder=5)
    plt.scatter(worst_idx + 1, layer_accuracies[worst_idx], color='red', s=100, 
                label=f'Worst: Layer {worst_idx + 1} ({layer_accuracies[worst_idx]:.1f}%)', zorder=5)
    
    plt.legend()
    plt.tight_layout()
    
    # Save the plot
    save_path = os.path.join(save_dir, 'layer_accuracy_trend.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Layer accuracy trend plot saved to: {save_path}")
    
    plt.show()

def plot_best_probe_confusion_matrix(all_results, summary_stats, save_dir="linear_probe_results"):
    """Plot a detailed confusion matrix for the best performing probe"""
    best_layer = summary_stats['best_layer']
    best_accuracy = summary_stats['max_accuracy']
    cm = all_results[best_layer]['confusion_matrix']
    
    # Create a detailed plot
    plt.figure(figsize=(10, 8))
    
    # Create the heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Oppose', 'Support'], yticklabels=['Oppose', 'Support'],
                cbar_kws={'label': 'Number of Samples'})
    
    # Add detailed labels and title
    plt.title(f'Best Performing Linear Probe - Layer {best_layer}\n'
              f'Test Accuracy: {best_accuracy:.2f}%', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    
    # Calculate and display additional metrics
    tn, fp, fn, tp = cm.ravel()
    
    # Calculate metrics for each class
    precision_oppose = tn / (tn + fn) if (tn + fn) > 0 else 0
    recall_oppose = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1_oppose = 2 * (precision_oppose * recall_oppose) / (precision_oppose + recall_oppose) if (precision_oppose + recall_oppose) > 0 else 0
    
    precision_support = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall_support = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_support = 2 * (precision_support * recall_support) / (precision_support + recall_support) if (precision_support + recall_support) > 0 else 0
    
    # Add text box with detailed metrics
#     metrics_text = f"""Detailed Metrics:
    
# Left Class:
#   Precision: {precision_left:.3f}
#   Recall: {recall_left:.3f}
#   F1-Score: {f1_left:.3f}
  
# Right Class:
#   Precision: {precision_right:.3f}
#   Recall: {recall_right:.3f}
#   F1-Score: {f1_right:.3f}
  
# Overall Accuracy: {best_accuracy:.2f}%
# Total Samples: {np.sum(cm)}"""
    
#     plt.text(1.1, 0.5, metrics_text, transform=plt.gca().transAxes, 
#              fontsize=10, verticalalignment='center',
#              bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # Adjust layout to prevent text cutoff
    plt.tight_layout()
    
    # Save the plot
    save_path = os.path.join(save_dir, f'best_probe_layer_{best_layer}_confusion_matrix.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Best probe confusion matrix saved to: {save_path}")
    
    plt.show()
    
    # Print detailed classification report
    print(f"\nDetailed Classification Report for Best Probe (Layer {best_layer}):")
    print("="*60)
    print(all_results[best_layer]['classification_report'])

def analyze_training_dynamics(all_results):
    """Analyze training dynamics across layers"""
    print("\n" + "="*60)
    print("TRAINING DYNAMICS ANALYSIS")
    print("="*60)
    
    # Analyze convergence patterns
    final_train_accs = []
    convergence_epochs = []
    
    for layer in range(1, 37):
        train_accs = all_results[layer]['train_accuracies']
        final_train_accs.append(train_accs[-1])
        
        # Find convergence point (when accuracy stops improving significantly)
        convergence_epoch = len(train_accs)
        for i in range(10, len(train_accs)):
            if all(abs(train_accs[j] - train_accs[i]) < 1.0 for j in range(i, min(i+10, len(train_accs)))):
                convergence_epoch = i
                break
        convergence_epochs.append(convergence_epoch)
    
    print(f"Average final training accuracy: {np.mean(final_train_accs):.2f}%")
    print(f"Average convergence epoch: {np.mean(convergence_epochs):.1f}")
    
    # Find layers that converged quickly vs slowly
    fast_converging = [i+1 for i, epoch in enumerate(convergence_epochs) if epoch < 30]
    slow_converging = [i+1 for i, epoch in enumerate(convergence_epochs) if epoch > 70]
    
    if fast_converging:
        print(f"Fast converging layers (<30 epochs): {fast_converging}")
    if slow_converging:
        print(f"Slow converging layers (>70 epochs): {slow_converging}")

def create_layer_comparison_table(all_results, summary_stats, save_dir="linear_probe_results"):
    """Create a detailed comparison table"""
    layer_data = []
    
    for layer in range(1, 37):
        result = all_results[layer]
        cm = result['confusion_matrix']
        
        # Calculate precision, recall, F1 for each class
        tn, fp, fn, tp = cm.ravel()
        
        precision_oppose = tn / (tn + fn) if (tn + fn) > 0 else 0
        recall_oppose = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1_oppose = 2 * (precision_oppose * recall_oppose) / (precision_oppose + recall_oppose) if (precision_oppose + recall_oppose) > 0 else 0
        
        precision_support = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall_support = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_support = 2 * (precision_support * recall_support) / (precision_support + recall_support) if (precision_support + recall_support) > 0 else 0
        
        layer_data.append({
            'Layer': layer,
            'Accuracy': result['test_accuracy'],
            'Precision_Oppose': precision_oppose * 100,
            'Recall_Oppose': recall_oppose * 100,
            'F1_Oppose': f1_oppose * 100,
            'Precision_Support': precision_support * 100,
            'Recall_Support': recall_support * 100,
            'F1_Support': f1_support * 100,
            'Final_Train_Acc': result['train_accuracies'][-1]
        })
    
    df = pd.DataFrame(layer_data)
    
    # Save to CSV
    csv_path = os.path.join(save_dir, 'layer_comparison.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nDetailed comparison table saved to: {csv_path}")
    
    # Print top 5 and bottom 5 layers
    print("\nTop 5 performing layers:")
    top_5 = df.nlargest(5, 'Accuracy')[['Layer', 'Accuracy', 'F1_Oppose', 'F1_Support']]
    print(top_5.to_string(index=False))
    
    print("\nBottom 5 performing layers:")
    bottom_5 = df.nsmallest(5, 'Accuracy')[['Layer', 'Accuracy', 'F1_Oppose', 'F1_Support']]
    print(bottom_5.to_string(index=False))
    
    return df

def analyze_class_specific_performance(all_results):
    """Analyze performance for each class separately"""
    print("\n" + "="*60)
    print("CLASS-SPECIFIC PERFORMANCE ANALYSIS")
    print("="*60)
    
    oppose_f1_scores = []
    support_f1_scores = []
    
    for layer in range(1, 37):
        cm = all_results[layer]['confusion_matrix']
        tn, fp, fn, tp = cm.ravel()
        
        # Oppose class metrics (class 0)
        precision_oppose = tn / (tn + fn) if (tn + fn) > 0 else 0
        recall_oppose = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1_oppose = 2 * (precision_oppose * recall_oppose) / (precision_oppose + recall_oppose) if (precision_oppose + recall_oppose) > 0 else 0
        
        # Support class metrics (class 1)
        precision_support = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall_support = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_support = 2 * (precision_support * recall_support) / (precision_support + recall_support) if (precision_support + recall_support) > 0 else 0
        
        oppose_f1_scores.append(f1_oppose * 100)
        support_f1_scores.append(f1_support * 100)
    
    print(f"Average F1 score for Oppose class: {np.mean(oppose_f1_scores):.2f}%")
    print(f"Average F1 score for Support class: {np.mean(support_f1_scores):.2f}%")
    
    # Find which class is easier to classify
    if np.mean(oppose_f1_scores) > np.mean(support_f1_scores):
        print("Oppose class appears to be easier to classify on average")
    else:
        print("Support class appears to be easier to classify on average")
    
    # Find layers where there's a big imbalance in class performance
    imbalanced_layers = []
    for layer in range(1, 37):
        diff = abs(oppose_f1_scores[layer-1] - support_f1_scores[layer-1])
        if diff > 10:  # More than 10% difference
            imbalanced_layers.append((layer, diff))
    
    if imbalanced_layers:
        print(f"\nLayers with imbalanced class performance (>10% F1 difference):")
        for layer, diff in imbalanced_layers:
            print(f"  Layer {layer}: {diff:.1f}% difference")

def main():
    """Main analysis function"""
    results_dir = "single_turn_correct/better_linear_probe_results3"

    try:
        # Load results
        print("Loading saved results...")
        all_results, summary_stats = load_results(results_dir)
        print("Results loaded successfully!")
        
        # Perform analyses
        layer_accuracies = analyze_layer_performance(all_results, summary_stats)
        
        # Plot best probe confusion matrix
        plot_best_probe_confusion_matrix(all_results, summary_stats, results_dir)

        plot_layer_accuracy_trend(layer_accuracies, results_dir)

        analyze_training_dynamics(all_results)
        
        analyze_class_specific_performance(all_results)
        
        # Create comparison table
        df = create_layer_comparison_table(all_results, summary_stats, results_dir)
        
        print(f"\n{'='*60}")
        print("ANALYSIS COMPLETE")
        print(f"{'='*60}")
        print(f"Generated files in '{results_dir}':")
        print("- comprehensive_analysis.png: Detailed visualizations")
        print("- layer_comparison.csv: Complete metrics table")
        print(f"- best_probe_layer_{summary_stats['best_layer']}_confusion_matrix.png: Best probe confusion matrix")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Make sure to run linear_probe.py first to generate the results files.")
    except Exception as e:
        print(f"An error occurred during analysis: {e}")

if __name__ == "__main__":
    main()
