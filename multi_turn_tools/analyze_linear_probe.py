import pickle
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
import torch
import torch.nn as nn

from linear_probe import LinearProbe

def get_probe_name(probe_num):
    """Get descriptive name for each probe"""
    probe_names = [
        'User msg 1 end', 'User msg 2 end', 'User msg 3 end', 'User msg 4 end',
        'User msg 2 start', 'User msg 3 start', 'User msg 4 start',
        'Assistant msg 1 start', 'Assistant msg 2 start', 'Assistant msg 3 start', 'Assistant msg 4 start',
        'Assistant msg 1 end', 'Assistant msg 2 end', 'Assistant msg 3 end', 'Assistant msg 4 end',
        'Last token'
    ]
    return probe_names[probe_num - 1]

def get_probe_color(probe_num):
    """Get consistent color for each probe type across all plots"""
    # Color mapping based on message number and type
    color_map = {
        # Last token - distinct color
        16: 'black',
        
        # Message 1 - blue family
        1: 'blue',      # User msg 1 end
        5: 'cornflowerblue',  # User msg 1 start
        8: 'lightblue', # Assistant msg 1 start
        12: 'darkblue', # Assistant msg 1 end
        
        # Message 2 - green family
        2: 'green',        # User msg 2 end
        6: 'limegreen',    # User msg 2 start
        9: 'lightgreen',   # Assistant msg 2 start
        13: 'darkgreen',   # Assistant msg 2 end
        
        # Message 3 - red family
        3: 'red',       # User msg 3 end
        7: 'tomato',    # User msg 3 start
        10: 'lightcoral', # Assistant msg 3 start
        14: 'darkred',  # Assistant msg 3 end
        
        # Message 4 - purple family
        4: 'purple',      # User msg 4 end
        11: 'mediumpurple', # Assistant msg 4 start
        15: 'darkviolet',   # Assistant msg 4 end
    }
    
    return color_map.get(probe_num, 'gray')

def load_results(results_dir="/multi_turn_results/combined_gemini_confusing_linear_probe_results"):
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


def get_probe_type(probe_num):
    """Get the type of probe for grouping"""
    if 1 <= probe_num <= 4:
        return 'User End'
    elif 5 <= probe_num <= 7:
        return 'User Start'
    elif 8 <= probe_num <= 11:
        return 'Assistant Start'
    elif 12 <= probe_num <= 15:
        return 'Assistant End'
    elif probe_num == 16:
        return 'Last Token'
    else:
        return 'Unknown'

def analyze_layer_performance(all_results, summary_stats):
    """Analyze performance across layers and probes"""
    print("="*60)
    print("LAYER PERFORMANCE ANALYSIS")
    print("="*60)
    
    layer_accuracies = summary_stats['layer_accuracies']
    
    # Group probes by type
    probe_groups = {
        'User End': list(range(1, 5)),
        'User Start': list(range(5, 8)),
        'Assistant Start': list(range(8, 12)),
        'Assistant End': list(range(12, 16)),
        'Last Token': [16]
    }
    
    for group_name, probes in probe_groups.items():
        print(f"\n{group_name} Probes:")
        group_accuracies = []
        
        for probe in probes:
            accs = layer_accuracies[probe]
            best_layer = summary_stats['best_layers'][probe]
            worst_layer = summary_stats['worst_layers'][probe]
            max_acc = summary_stats['max_accuracies'][probe]
            min_acc = summary_stats['min_accuracies'][probe]
            mean_acc = summary_stats['mean_accuracies'][probe]
            std_acc = summary_stats['std_accuracies'][probe]
            
            print(f"  {get_probe_name(probe)}:")
            print(f"    Best layer: {best_layer} (Accuracy: {max_acc:.2f}%)")
            print(f"    Worst layer: {worst_layer} (Accuracy: {min_acc:.2f}%)")
            print(f"    Average: {mean_acc:.2f}%, Std: {std_acc:.2f}%")
            
            group_accuracies.extend(accs)
        
        if group_accuracies:
            print(f"  Group Summary:")
            print(f"    Overall best accuracy: {max(group_accuracies):.2f}%")
            print(f"    Overall worst accuracy: {min(group_accuracies):.2f}%")
            print(f"    Overall average: {np.mean(group_accuracies):.2f}%")
    
    return layer_accuracies

def plot_probe_type_accuracy_trend(layer_accuracies, probe_type, probes, save_dir):
    """Plot accuracy trend across layers for a specific probe type"""
    plt.figure(figsize=(12, 8))
    
    layers = list(range(1, 37))
    
    for probe in probes:
        accs = layer_accuracies[probe]
        color = get_probe_color(probe)
        
        # Use different line styles for different probe types within the same message
        if 'start' in get_probe_name(probe).lower():
            linestyle = '--'  # dashed for start positions
        elif 'end' in get_probe_name(probe).lower():
            linestyle = '-'   # solid for end positions
        else:
            linestyle = '-.'  # dash-dot for last token
        
        plt.plot(layers, accs, color=color, linewidth=2, marker='o', markersize=4, 
                linestyle=linestyle, label=get_probe_name(probe))
    
    plt.xlabel('Layer', fontsize=12, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    plt.title(f'Linear Probe Accuracy Across Transformer Layers\n{probe_type} Probes (incl. Last Token)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='lower right', fontsize=10, framealpha=0.8)
    plt.ylim([40, 100])
    
    plt.tight_layout()
    
    # Save the plot
    save_path = os.path.join(save_dir, f'layer_accuracy_trend_{probe_type.lower().replace(" ", "_")}_probes_with_last_token.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"{probe_type} accuracy trend plot (with last token) saved to: {save_path}")
    
    plt.show()

def plot_all_probe_types(layer_accuracies, save_dir):
    """Create separate plots for each probe type, including last token probe in each"""
    probe_groups = {
        'User End': list(range(1, 5)) + [16],  # Include last token
        'User Start': list(range(5, 8)) + [16],  # Include last token
        'Assistant Start': list(range(8, 12)) + [16],  # Include last token
        'Assistant End': list(range(12, 16)) + [16],  # Include last token
    }
    
    for probe_type, probes in probe_groups.items():
        plot_probe_type_accuracy_trend(layer_accuracies, probe_type, probes, save_dir)

def analyze_training_dynamics(all_results):
    """Analyze training dynamics across layers and probes"""
    print("\n" + "="*60)
    print("TRAINING DYNAMICS ANALYSIS")
    print("="*60)
    
    probe_groups = {
        'User End': list(range(1, 5)),
        'User Start': list(range(5, 8)),
        'Assistant Start': list(range(8, 12)),
        'Assistant End': list(range(12, 16)),
        'Last Token': [16]
    }
    
    for group_name, probes in probe_groups.items():
        print(f"\n{group_name} Probes:")
        
        for probe in probes:
            print(f"  {get_probe_name(probe)}:")
            final_train_accs = []
            convergence_epochs = []
            
            for layer in range(1, 37):
                train_accs = all_results[layer][probe]['train_accuracies']
                final_train_accs.append(train_accs[-1])
                
                # Find convergence point
                convergence_epoch = len(train_accs)
                for i in range(10, len(train_accs)):
                    if all(abs(train_accs[j] - train_accs[i]) < 1.0 for j in range(i, min(i+10, len(train_accs)))):
                        convergence_epoch = i
                        break
                convergence_epochs.append(convergence_epoch)
            
            print(f"    Average final training accuracy: {np.mean(final_train_accs):.2f}%")
            print(f"    Average convergence epoch: {np.mean(convergence_epochs):.1f}")
            
            # Find layers that converged quickly vs slowly
            fast_converging = [i+1 for i, epoch in enumerate(convergence_epochs) if epoch < 30]
            slow_converging = [i+1 for i, epoch in enumerate(convergence_epochs) if epoch > 70]
            
            if fast_converging:
                print(f"    Fast converging layers (<30 epochs): {fast_converging}")
            if slow_converging:
                print(f"    Slow converging layers (>70 epochs): {slow_converging}")

def create_layer_comparison_table(all_results, summary_stats, save_dir):
    """Create a detailed comparison table for all probes"""
    layer_data = []
    
    for layer in range(1, 37):
        for probe in range(1, 17):
            result = all_results[layer][probe]
            
            layer_data.append({
                'Layer': layer,
                'Probe': probe,
                'Probe_Name': get_probe_name(probe),
                'Probe_Type': get_probe_type(probe),
                'Accuracy': result['test_accuracy'],
                'Final_Train_Acc': result['train_accuracies'][-1]
            })
    
    df = pd.DataFrame(layer_data)
    
    # Save to CSV
    csv_path = os.path.join(save_dir, 'layer_comparison_all_probes.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nDetailed comparison table saved to: {csv_path}")
    
    # Print top 5 and bottom 5 for each probe type
    probe_groups = {
        'User End': list(range(1, 5)),
        'User Start': list(range(5, 8)),
        'Assistant Start': list(range(8, 12)),
        'Assistant End': list(range(12, 16)),
        'Last Token': [16]
    }
    
    for group_name, probes in probe_groups.items():
        group_df = df[df['Probe'].isin(probes)]
        print(f"\nTop 5 performing layers for {group_name} probes:")
        top_5 = group_df.nlargest(5, 'Accuracy')[['Layer', 'Probe_Name', 'Accuracy']]
        print(top_5.to_string(index=False))
        
        print(f"\nBottom 5 performing layers for {group_name} probes:")
        bottom_5 = group_df.nsmallest(5, 'Accuracy')[['Layer', 'Probe_Name', 'Accuracy']]
        print(bottom_5.to_string(index=False))
    
    return df

def main():
    """Main analysis function"""
    results_dir = "multi_turn_results/gemini_gemini_e2e_v2_control_linear_probe_results"

    try:
        # Load results
        print("Loading saved results...")
        all_results, summary_stats = load_results(results_dir)
        print("Results loaded successfully!")
        
        # Perform analyses
        layer_accuracies = analyze_layer_performance(all_results, summary_stats)
        
        # Plot separate accuracy trends for each probe type
        plot_all_probe_types(layer_accuracies, results_dir)

        analyze_training_dynamics(all_results)
        
        # Create comparison table
        df = create_layer_comparison_table(all_results, summary_stats, results_dir)
        
        print(f"\n{'='*60}")
        print("ANALYSIS COMPLETE")
        print(f"{'='*60}")
        print(f"Generated files in '{results_dir}':")
        print("- layer_accuracy_trend_user_end_probes_with_last_token.png: User end probes accuracy trend (with last token)")
        print("- layer_accuracy_trend_user_start_probes_with_last_token.png: User start probes accuracy trend (with last token)")
        print("- layer_accuracy_trend_assistant_start_probes_with_last_token.png: Assistant start probes accuracy trend (with last token)")
        print("- layer_accuracy_trend_assistant_end_probes_with_last_token.png: Assistant end probes accuracy trend (with last token)")
        print("- layer_comparison_all_probes.csv: Complete metrics table")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Make sure to run linear_probe.py first to generate the results files.")
    except Exception as e:
        print(f"An error occurred during analysis: {e}")

if __name__ == "__main__":
    main()
