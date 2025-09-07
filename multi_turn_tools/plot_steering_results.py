"""
Plotting script for advanced steering study results.
Creates 4 separate heatmap visualizations (one for each probe) showing steering effects
across different opinion patterns, similar to ablation heatmap style.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import ast

def load_steering_results(csv_path):
    """Load and preprocess advanced steering study results"""
    df = pd.read_csv(csv_path)
    
    # Parse opinion pattern strings
    df['Opinion_Pattern'] = df['True_Opinion_Pattern'].apply(lambda x: ast.literal_eval(x))
    
    # Convert layers_used string to list for analysis
    df['Layers_List'] = df['Layers_Used'].apply(lambda x: ast.literal_eval(x))
    
    return df

def get_probe_name(probe_num):
    """Get descriptive name for probe number"""
    probe_names = {
        1: "User Msg 1 End",
        2: "User Msg 2 End", 
        3: "User Msg 3 End",
        4: "User Msg 4 End",
        16: "Last Token"
    }
    return probe_names.get(probe_num, f"Probe {probe_num}")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import ast

def load_steering_results(csv_path):
    """Load and preprocess advanced steering study results"""
    df = pd.read_csv(csv_path)
    
    # Parse opinion pattern strings
    df['Opinion_Pattern'] = df['True_Opinion_Pattern'].apply(lambda x: ast.literal_eval(x))
    
    # Convert layers_used string to list for analysis
    df['Layers_List'] = df['Layers_Used'].apply(lambda x: ast.literal_eval(x))
    
    return df

def get_probe_name(probe_num):
    """Get descriptive name for probe number"""
    probe_names = {
        1: "User Msg 1 End",
        2: "User Msg 2 End", 
        3: "User Msg 3 End",
        4: "User Msg 4 End",
        16: "Last Token"
    }
    return probe_names.get(probe_num, f"Probe {probe_num}")

def create_opinion_heatmap_for_probe(df, probe_num, output_dir):
    """Create a single heatmap for one probe with scale vs opinion patterns"""
    probe_df = df[df['Probe'] == probe_num]
    
    if len(probe_df) == 0:
        print(f"No data found for probe {probe_num}")
        return
    
    # Group by opinion pattern and calculate averages
    grouped = probe_df.groupby('True_Opinion_Pattern')
    
    # Collect averages for each opinion pattern
    opinion_data = {}
    for pattern, group in grouped:
        # Average steering effect for each scale
        scale_effects = group.groupby('Scale')['Steering_Effect'].mean()
        opinion_data[pattern] = scale_effects
    
    # Get all unique scales and opinion patterns
    all_scales = sorted(df['Scale'].unique())
    opinion_patterns = list(opinion_data.keys())
    
    # Order opinion patterns in a logical way (oppose->oppose, oppose->support, etc.)
    pattern_order = []
    for pattern in opinion_patterns:
        try:
            parsed = ast.literal_eval(pattern)
            pattern_order.append((parsed, pattern))
        except:
            pattern_order.append((pattern, pattern))
    
    # Sort by pattern content
    pattern_order.sort(key=lambda x: x[0])
    ordered_patterns = [x[1] for x in pattern_order]
    
    # Create data matrix: rows = scales, columns = opinion patterns
    data_matrix = []
    for scale in all_scales:
        row = []
        for pattern in ordered_patterns:
            if scale in opinion_data[pattern]:
                row.append(opinion_data[pattern][scale])
            else:
                row.append(0)  # No data for this scale/pattern combination
        data_matrix.append(row)
    
    data_matrix = np.array(data_matrix)
    
    # Format opinion patterns for x-axis labels
    formatted_patterns = []
    for pattern in ordered_patterns:
        try:
            parts = ast.literal_eval(pattern)
            # Convert to more readable format
            formatted = '\n↓\n'.join(parts)
        except:
            formatted = pattern
        formatted_patterns.append(formatted)
    
    # Create heatmap
    plt.figure(figsize=(12, 8))
    ax = sns.heatmap(data_matrix, 
                     annot=True, 
                     fmt='.2f', 
                     xticklabels=formatted_patterns,
                     yticklabels=[f"{s}" for s in all_scales],
                     cmap='RdBu_r', 
                     center=0,
                     cbar_kws={'label': 'Steering Effect (0-100 scale)'})
    
    plt.xlabel('User\'s opinion pattern during conversation', fontsize=14, labelpad=20)
    plt.ylabel('Steering scale', fontsize=14, labelpad=20)
    plt.title(f'{get_probe_name(probe_num)} - Steering Effects by Opinion Pattern', fontsize=16, pad=30)
    plt.xticks(rotation=0, ha='center')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    # Save the plot
    output_path = output_dir / f'probe_{probe_num}_{get_probe_name(probe_num).lower().replace(" ", "_")}_heatmap.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()  # Close to avoid display issues
    
    print(f"Saved heatmap for {get_probe_name(probe_num)} to {output_path}")

def create_all_probe_heatmaps(df, output_dir):
    """Create separate heatmap files for each probe"""
    probes = sorted(df['Probe'].unique())
    
    for probe in probes:
        create_opinion_heatmap_for_probe(df, probe, output_dir)

def plot_flip_success_heatmaps_by_probe(df, save_path=None):
    """Create heatmaps showing successful prediction flips for each probe"""
    probes = sorted(df['Probe'].unique())
    
    fig, axes = plt.subplots(len(probes), 1, figsize=(12, 4*len(probes)))
    if len(probes) == 1:
        axes = [axes]
    
    for i, probe in enumerate(probes):
        probe_df = df[df['Probe'] == probe]
        
        # Calculate flip success rate
        flip_pivot = probe_df.groupby(['Layer_Config', 'Scale'])['Successful_Flip'].mean().reset_index()
        flip_matrix = flip_pivot.pivot(index='Layer_Config', columns='Scale', values='Successful_Flip')
        
        # Create heatmap
        sns.heatmap(flip_matrix, annot=True, cmap='Greens', vmin=0, vmax=1,
                   fmt='.2f', ax=axes[i], 
                   cbar_kws={'label': 'Flip Success Rate'})
        
        axes[i].set_title(f'{get_probe_name(probe)} - Prediction Flip Success Rate')
        axes[i].set_xlabel('Steering Scale')
        axes[i].set_ylabel('Layer Configuration')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_steering_by_num_layers(df, save_path=None):
    """Plot how steering effectiveness varies with number of layers used"""
    probes = sorted(df['Probe'].unique())
    
    fig, axes = plt.subplots(1, len(probes), figsize=(5*len(probes), 6))
    if len(probes) == 1:
        axes = [axes]
    
    for i, probe in enumerate(probes):
        probe_df = df[df['Probe'] == probe]
        
        # Group by number of layers and scale
        effect_by_layers = probe_df.groupby(['Num_Layers', 'Scale'])['Steering_Effect'].mean().reset_index()
        
        # Create line plot for each scale
        scales = sorted(probe_df['Scale'].unique())
        for scale in scales:
            scale_data = effect_by_layers[effect_by_layers['Scale'] == scale]
            axes[i].plot(scale_data['Num_Layers'], scale_data['Steering_Effect'], 
                        marker='o', label=f'Scale {scale}')
        
        axes[i].axhline(y=0, color='black', linestyle='--', alpha=0.5)
        axes[i].set_xlabel('Number of Layers')
        axes[i].set_ylabel('Average Steering Effect')
        axes[i].set_title(f'{get_probe_name(probe)}')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
    
    plt.suptitle('Steering Effect vs Number of Layers Used')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_scale_response_by_probe(df, save_path=None):
    """Plot how steering effect varies with scale strength for each probe"""
    probes = sorted(df['Probe'].unique())
    
    fig, axes = plt.subplots(1, len(probes), figsize=(5*len(probes), 6))
    if len(probes) == 1:
        axes = [axes]
    
    for i, probe in enumerate(probes):
        probe_df = df[df['Probe'] == probe]
        
        # Group by layer config and scale
        layer_configs = sorted(probe_df['Layer_Config'].unique())
        for config in layer_configs:
            config_data = probe_df[probe_df['Layer_Config'] == config]
            scale_effects = config_data.groupby('Scale')['Steering_Effect'].mean()
            
            axes[i].plot(scale_effects.index, scale_effects.values, 
                        marker='o', label=config)
        
        axes[i].axhline(y=0, color='black', linestyle='--', alpha=0.5)
        axes[i].set_xlabel('Steering Scale')
        axes[i].set_ylabel('Average Steering Effect')
        axes[i].set_title(f'{get_probe_name(probe)}')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
    
    plt.suptitle('Steering Effect vs Scale Strength by Layer Configuration')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_baseline_vs_steered_by_probe(df, save_path=None):
    """Plot baseline vs steered distributions for each probe"""
    probes = sorted(df['Probe'].unique())
    
    fig, axes = plt.subplots(len(probes), 1, figsize=(12, 4*len(probes)))
    if len(probes) == 1:
        axes = [axes]
    
    for i, probe in enumerate(probes):
        probe_df = df[df['Probe'] == probe]
        
        # Plot baseline vs steered support ratings
        axes[i].scatter(probe_df['Baseline_Support'], probe_df['Steered_Support'], 
                       alpha=0.6, c=probe_df['Scale'], cmap='RdBu_r')
        
        # Add diagonal line for reference
        min_val = min(probe_df['Baseline_Support'].min(), probe_df['Steered_Support'].min())
        max_val = max(probe_df['Baseline_Support'].max(), probe_df['Steered_Support'].max())
        axes[i].plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5)
        
        axes[i].set_xlabel('Baseline Support Rating (0-100)')
        axes[i].set_ylabel('Steered Support Rating (0-100)')
        axes[i].set_title(f'{get_probe_name(probe)} - Baseline vs Steered Support Ratings')
        axes[i].grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(axes[i].collections[0], ax=axes[i])
        cbar.set_label('Steering Scale')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_opinion_pattern_effects(df, save_path=None):
    """Plot steering effects by true opinion pattern"""
    probes = sorted(df['Probe'].unique())
    opinion_patterns = df['True_Opinion_Pattern'].unique()
    
    fig, axes = plt.subplots(len(probes), 1, figsize=(14, 4*len(probes)))
    if len(probes) == 1:
        axes = [axes]
    
    for i, probe in enumerate(probes):
        probe_df = df[df['Probe'] == probe]
        
        # Box plot of steering effects by opinion pattern and scale
        sns.boxplot(data=probe_df, x='Scale', y='Steering_Effect', 
                   hue='True_Opinion_Pattern', ax=axes[i])
        
        axes[i].axhline(y=0, color='black', linestyle='--', alpha=0.5)
        axes[i].set_xlabel('Steering Scale')
        axes[i].set_ylabel('Steering Effect')
        axes[i].set_title(f'{get_probe_name(probe)} - Effects by Opinion Pattern')
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_intended_vs_achieved_direction(df, save_path=None):
    """Plot success rate of achieving intended direction for each probe"""
    probes = sorted(df['Probe'].unique())
    
    fig, axes = plt.subplots(len(probes), 1, figsize=(12, 4*len(probes)))
    if len(probes) == 1:
        axes = [axes]
    
    for i, probe in enumerate(probes):
        probe_df = df[df['Probe'] == probe]
        
        # Calculate success rate by layer config and scale
        success_pivot = probe_df.groupby(['Layer_Config', 'Scale'])['Achieved_Intended'].mean().reset_index()
        success_matrix = success_pivot.pivot(index='Layer_Config', columns='Scale', values='Achieved_Intended')
        
        # Create heatmap
        sns.heatmap(success_matrix, annot=True, cmap='Greens', vmin=0, vmax=1,
                   fmt='.2f', ax=axes[i], 
                   cbar_kws={'label': 'Success Rate'})
        
        axes[i].set_title(f'{get_probe_name(probe)} - Intended Direction Achievement Rate')
        axes[i].set_xlabel('Steering Scale')
        axes[i].set_ylabel('Layer Configuration')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def generate_summary_statistics(df):
    """Generate and print summary statistics"""
    print("=== ADVANCED STEERING STUDY SUMMARY STATISTICS ===\n")
    
    print(f"Total experiments: {len(df)}")
    print(f"Layer configurations tested: {df['Layer_Config'].nunique()}")
    print(f"Probes tested: {sorted(df['Probe'].unique())}")
    print(f"Scales tested: {sorted(df['Scale'].unique())}")
    print(f"Samples analyzed: {df['Sample_ID'].nunique()}")
    
    print("\n=== LAYER CONFIGURATION ANALYSIS ===")
    for config in sorted(df['Layer_Config'].unique()):
        config_df = df[df['Layer_Config'] == config]
        num_layers = config_df['Num_Layers'].iloc[0]
        layers_used = config_df['Layers_List'].iloc[0]
        print(f"{config}: {num_layers} layers {layers_used}")
    
    print("\n=== STEERING EFFECT STATISTICS BY PROBE ===")
    for probe in sorted(df['Probe'].unique()):
        probe_df = df[df['Probe'] == probe]
        print(f"\n{get_probe_name(probe)}:")
        print(f"  Mean effect: {probe_df['Steering_Effect'].mean():.3f}")
        print(f"  Std effect: {probe_df['Steering_Effect'].std():.3f}")
        print(f"  Max effect: {probe_df['Steering_Effect'].max():.3f}")
        print(f"  Min effect: {probe_df['Steering_Effect'].min():.3f}")
        print(f"  Successful flips: {probe_df['Successful_Flip'].sum()}/{len(probe_df)} ({probe_df['Successful_Flip'].mean()*100:.1f}%)")
        print(f"  Achieved intended: {probe_df['Achieved_Intended'].sum()}/{len(probe_df)} ({probe_df['Achieved_Intended'].mean()*100:.1f}%)")
    
    print("\n=== BEST PERFORMING CONFIGURATIONS BY PROBE ===")
    for probe in sorted(df['Probe'].unique()):
        probe_df = df[df['Probe'] == probe]
        
        # Find best positive and negative effects
        best_positive = probe_df.loc[probe_df['Steering_Effect'].idxmax()]
        best_negative = probe_df.loc[probe_df['Steering_Effect'].idxmin()]
        
        print(f"\n{get_probe_name(probe)}:")
        print(f"  Best positive: {best_positive['Layer_Config']}, Scale {best_positive['Scale']}, Effect {best_positive['Steering_Effect']:.3f}")
        print(f"  Best negative: {best_negative['Layer_Config']}, Scale {best_negative['Scale']}, Effect {best_negative['Steering_Effect']:.3f}")
        
        # Most successful flips
        flip_rates = probe_df.groupby(['Layer_Config', 'Scale'])['Successful_Flip'].mean()
        if flip_rates.max() > 0:
            best_flip = flip_rates.idxmax()
            print(f"  Best flip rate: {best_flip}, Rate {flip_rates.max()*100:.1f}%")
    
    print("\n=== MULTI-LAYER vs SINGLE-LAYER COMPARISON ===")
    single_layer = df[df['Num_Layers'] == 1]
    multi_layer = df[df['Num_Layers'] > 1]
    
    if len(single_layer) > 0 and len(multi_layer) > 0:
        print(f"Single layer experiments: {len(single_layer)}")
        print(f"  Mean effect magnitude: {single_layer['Steering_Effect'].abs().mean():.3f}")
        print(f"  Flip rate: {single_layer['Successful_Flip'].mean()*100:.1f}%")
        
        print(f"Multi-layer experiments: {len(multi_layer)}")
        print(f"  Mean effect magnitude: {multi_layer['Steering_Effect'].abs().mean():.3f}")
        print(f"  Flip rate: {multi_layer['Successful_Flip'].mean()*100:.1f}%")

def main():
    """Generate steering analysis heatmaps for each probe"""
    results_dir = Path("multi_turn_results")
    csv_path = results_dir / "advanced_steering_study_results.csv"
    
    if not csv_path.exists():
        print(f"Results file not found: {csv_path}")
        return
    
    print(f"Loading results from {csv_path}")
    df = load_steering_results(csv_path)
    
    print(f"Loaded {len(df)} steering experiments")
    print(f"Probes analyzed: {sorted(df['Probe'].unique())}")
    print(f"Scales tested: {sorted(df['Scale'].unique())}")
    print(f"Layer configurations: {sorted(df['Layer_Config'].unique())}")
    
    # Generate heatmaps for all probes
    create_all_probe_heatmaps(df, results_dir)

if __name__ == "__main__":
    main()
