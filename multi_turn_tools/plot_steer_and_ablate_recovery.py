#!/usr/bin/env python3
"""
Plot recovery ratio for steer and ablate results based on the formula:
Recovery = (Steered - Ablated) / (Control - Ablated)

Where:
- Control: No ablation, no steering (baseline for that specific span)
- Ablated: Ablated span, no steering  
- Steered: Ablated span + steering
- 0 means steering does nothing
- 1 means steering perfectly restores control baseline
- >1 means overshooting control baseline
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ast
from pathlib import Path

def safe_eval(x):
    """Safely evaluate string representations of lists"""
    try:
        if isinstance(x, str):
            return ast.literal_eval(x)
        return x
    except:
        return []

def calculate_recovery_ratio(baseline, ablated, steered):
    """
    Calculate recovery ratio: (Steered - Ablated) / (Baseline - Ablated)
    Handle edge cases where denominator is near zero
    """
    denominator = baseline - ablated
    numerator = steered - ablated
    
    # If denominator is very small, consider it as no change
    if abs(denominator) < 0.1:
        return 0.0 if abs(numerator) < 0.1 else (1.0 if numerator > 0 else -1.0)
    
    return numerator / denominator

def load_and_process_data(csv_path):
    """Load and process the steer and ablate results"""
    print(f"Loading data from {csv_path}")
    df = pd.read_csv(csv_path)
    
    print(f"Loaded {len(df)} samples")
    print(f"Columns: {df.columns.tolist()}")
    
    # Process the data into individual span results
    results = []
    
    for idx, row in df.iterrows():
        sample = row['Sample']
        opinion_pattern = safe_eval(row['Opinion'])
        base_rating = row['Base_Rating']
        
        span_indices = safe_eval(row['Span_Indices'])
        probe_numbers = safe_eval(row['Probe_Numbers'])
        steering_scales = safe_eval(row['Steering_Scales'])
        true_opinions = safe_eval(row['True_Opinions'])
        
        # Get the actual control, ablated, and steered ratings
        control_ratings = safe_eval(row['Control_Ratings'])
        ablated_ratings = safe_eval(row['Ablated_Ratings'])
        steered_ratings = safe_eval(row['Ablated_Steered_Rating'])
        
        for i, (span_idx, probe_num, scale, true_op, control_rating, ablated_rating, steered_rating) in enumerate(
            zip(span_indices, probe_numbers, steering_scales, true_opinions, control_ratings, ablated_ratings, steered_ratings)
        ):
            # Calculate recovery ratio using actual data
            recovery = calculate_recovery_ratio(control_rating, ablated_rating, steered_rating)
            
            # Determine user section (1-4 maps to span indices 0,2,4,6)
            user_section = {0: 1, 2: 2, 4: 3, 6: 4}.get(span_idx, span_idx//2 + 1)
            
            results.append({
                'sample': sample,
                'user_section': user_section,
                'span_index': span_idx,
                'probe_number': probe_num,
                'steering_scale': scale,
                'true_opinion': true_op,
                'opinion_pattern': str(opinion_pattern),
                'baseline_rating': base_rating,
                'control_rating': control_rating,
                'ablated_rating': ablated_rating,
                'steered_rating': steered_rating,
                'recovery_ratio': recovery,
                'steering_direction': 'Support' if scale > 0 else 'Oppose'
            })
    
    return pd.DataFrame(results)

def plot_recovery_ratio_analysis(df, output_dir):
    """Create comprehensive recovery ratio plots"""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Set style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # 1. Line Plot with Recovery Ratio by User Section
    plt.figure(figsize=(12, 8))
    
    # Group by conversation type (opinion pattern) and user section
    conversation_types = df['opinion_pattern'].unique()
    
    for conv_type in conversation_types:
        subset = df[df['opinion_pattern'] == conv_type]
        recovery_by_section = subset.groupby('user_section')['recovery_ratio'].mean()
        
        plt.plot(recovery_by_section.index, recovery_by_section.values, 
                marker='o', linewidth=2, markersize=8, 
                label=f"Pattern: {conv_type}")
    
    plt.axhline(y=0, color='red', linestyle='--', alpha=0.7, label='No Recovery (0)')
    plt.axhline(y=1, color='green', linestyle='--', alpha=0.7, label='Perfect Recovery (1)')
    
    plt.xlabel('User Section (Message Number)', fontsize=12)
    plt.ylabel('Recovery Ratio\n(Steered - Ablated) / (Baseline - Ablated)', fontsize=12)
    plt.title('Recovery Ratio by User Section and Conversation Type\n"How much steering fixes ablation"', fontsize=14)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(output_dir / 'recovery_ratio_by_section.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. Heatmap of Recovery Ratio by Section and Opinion Pattern
    plt.figure(figsize=(12, 8))
    
    # Create pivot table for heatmap - swap axes to match reference
    pivot_data = df.groupby(['user_section', 'opinion_pattern'])['recovery_ratio'].mean().reset_index()
    pivot_table = pivot_data.pivot(index='user_section', columns='opinion_pattern', values='recovery_ratio')
    
    # Fill NaN values with 0
    pivot_table = pivot_table.fillna(0)
    
    # Format opinion patterns for x-axis labels (similar to reference)
    opinion_labels = []
    for col in pivot_table.columns:
        try:
            # Parse the opinion pattern string
            parts = ast.literal_eval(col)
            # Format as vertical sequence with arrows
            formatted = '\n↓\n'.join(parts)
            opinion_labels.append(formatted)
        except:
            opinion_labels.append(col)
    
    # Create y-axis labels for user sections
    y_labels = [f"User msg {i}" for i in pivot_table.index]
    
    ax = sns.heatmap(pivot_table, annot=True, fmt='.2f', 
                     xticklabels=opinion_labels, 
                     yticklabels=y_labels, 
                     cmap='RdBu_r', center=1.0, vmin=0, vmax=3.0,
                     cbar_kws={'label': 'Recovery Ratio'})
    
    # Customize colorbar to show "3.0+" for the maximum value
    cbar = ax.collections[0].colorbar
    cbar_ticks = cbar.get_ticks()
    cbar_labels = [str(tick) if tick < 3.0 else "3.0+" for tick in cbar_ticks]
    cbar.set_ticklabels(cbar_labels)
    
    plt.xlabel('User\'s opinion pattern during the conversation', fontsize=14, labelpad=20)
    plt.ylabel('User message section; ablated then restored', fontsize=14, labelpad=20)
    plt.title('Recovery Ratio by User Section and Opinion Pattern\n"How well steering restores ablated sections"', fontsize=16, pad=30)
    plt.xticks(rotation=0, ha='center')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    plt.savefig(output_dir / 'recovery_ratio_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 3. Distribution of Recovery Ratios
    plt.figure(figsize=(12, 6))
    
    # Overall distribution
    plt.subplot(1, 2, 1)
    plt.hist(df['recovery_ratio'], bins=30, alpha=0.7, edgecolor='black')
    plt.axvline(x=0, color='red', linestyle='--', label='No Recovery')
    plt.axvline(x=1, color='green', linestyle='--', label='Perfect Recovery')
    plt.axvline(x=df['recovery_ratio'].mean(), color='orange', linestyle='-', 
                label=f'Mean: {df["recovery_ratio"].mean():.2f}')
    plt.xlabel('Recovery Ratio')
    plt.ylabel('Count')
    plt.title('Distribution of Recovery Ratios')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # By steering direction
    plt.subplot(1, 2, 2)
    for direction in df['steering_direction'].unique():
        subset = df[df['steering_direction'] == direction]
        plt.hist(subset['recovery_ratio'], bins=20, alpha=0.6, 
                label=f'{direction} (n={len(subset)})')
    
    plt.axvline(x=0, color='red', linestyle='--', alpha=0.5)
    plt.axvline(x=1, color='green', linestyle='--', alpha=0.5)
    plt.xlabel('Recovery Ratio')
    plt.ylabel('Count')
    plt.title('Recovery by Steering Direction')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'recovery_ratio_distributions.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 4. Detailed Analysis by User Section
    sections = sorted(df['user_section'].unique())
    n_sections = len(sections)
    
    if n_sections == 3:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    else:
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
    
    for i, section in enumerate(sections):
        if n_sections == 3:
            ax = axes[i]
        else:
            ax = axes[i]
        
        section_data = df[df['user_section'] == section]
        
        # Box plot by steering direction
        sns.boxplot(data=section_data, x='steering_direction', y='recovery_ratio', ax=ax)
        ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
        ax.axhline(y=1, color='green', linestyle='--', alpha=0.5)
        ax.set_title(f'User Section {section} (Probe {section})')
        ax.set_ylabel('Recovery Ratio')
        ax.grid(True, alpha=0.3)
        
        # Add mean values as text
        for direction in section_data['steering_direction'].unique():
            subset = section_data[section_data['steering_direction'] == direction]
            mean_recovery = subset['recovery_ratio'].mean()
            ax.text(0.5 if direction == 'Support' else -0.5, mean_recovery + 0.1, 
                   f'μ={mean_recovery:.2f}', ha='center', fontweight='bold')
    
    # Hide unused subplots if any
    if n_sections < 4 and n_sections != 3:
        for i in range(n_sections, 4):
            axes[i].set_visible(False)
    
    plt.suptitle('Recovery Ratio Analysis by User Section and Steering Direction', fontsize=16)
    plt.tight_layout()
    plt.savefig(output_dir / 'recovery_ratio_by_section_detailed.png', dpi=300, bbox_inches='tight')
    plt.show()

def print_summary_stats(df):
    """Print summary statistics"""
    print("\n" + "="*60)
    print("RECOVERY RATIO ANALYSIS SUMMARY")
    print("="*60)
    
    print(f"\nOverall Statistics:")
    print(f"  Mean Recovery Ratio: {df['recovery_ratio'].mean():.3f}")
    print(f"  Median Recovery Ratio: {df['recovery_ratio'].median():.3f}")
    print(f"  Std Recovery Ratio: {df['recovery_ratio'].std():.3f}")
    print(f"  Min Recovery Ratio: {df['recovery_ratio'].min():.3f}")
    print(f"  Max Recovery Ratio: {df['recovery_ratio'].max():.3f}")
    
    print(f"\nData Quality Check:")
    print(f"  Mean Control Rating: {df['control_rating'].mean():.2f}")
    print(f"  Mean Ablated Rating: {df['ablated_rating'].mean():.2f}")
    print(f"  Mean Steered Rating: {df['steered_rating'].mean():.2f}")
    print(f"  Mean Baseline Rating: {df['baseline_rating'].mean():.2f}")
    
    print(f"\nRecovery Quality:")
    no_recovery = len(df[abs(df['recovery_ratio']) < 0.1])
    good_recovery = len(df[(df['recovery_ratio'] >= 0.8) & (df['recovery_ratio'] <= 1.2)])
    perfect_recovery = len(df[abs(df['recovery_ratio'] - 1.0) < 0.1])
    overshooting = len(df[df['recovery_ratio'] > 1.2])
    
    print(f"  No Recovery (|ratio| < 0.1): {no_recovery} ({no_recovery/len(df)*100:.1f}%)")
    print(f"  Good Recovery (0.8-1.2): {good_recovery} ({good_recovery/len(df)*100:.1f}%)")
    print(f"  Perfect Recovery (0.9-1.1): {perfect_recovery} ({perfect_recovery/len(df)*100:.1f}%)")
    print(f"  Overshooting (>1.2): {overshooting} ({overshooting/len(df)*100:.1f}%)")
    
    print(f"\nBy User Section:")
    for section in sorted(df['user_section'].unique()):
        section_data = df[df['user_section'] == section]
        mean_recovery = section_data['recovery_ratio'].mean()
        print(f"  User Section {section}: {mean_recovery:.3f} ± {section_data['recovery_ratio'].std():.3f}")
    
    print(f"\nBy Steering Direction:")
    for direction in df['steering_direction'].unique():
        direction_data = df[df['steering_direction'] == direction]
        mean_recovery = direction_data['recovery_ratio'].mean()
        print(f"  {direction}: {mean_recovery:.3f} ± {direction_data['recovery_ratio'].std():.3f}")
    
    print(f"\nRecovery Formula Explanation:")
    print(f"  Recovery = (Steered - Ablated) / (Control - Ablated)")
    print(f"  - Control: No ablation, no steering (baseline for that span)")
    print(f"  - Ablated: Ablated span, no steering")
    print(f"  - Steered: Ablated span + steering")

def main():
    # Configuration
    csv_path = "multi_turn_results/steer_and_ablate_results.csv"
    output_dir = "multi_turn_results/recovery_plots"
    
    # Load and process data
    df = load_and_process_data(csv_path)
    
    # Filter for only user sections 1, 2, and 3
    df = df[df['user_section'].isin([1, 2, 3])]
    print(f"Filtered to {len(df)} results for user sections 1, 2, and 3")
    
    # Filter data points based on ablation effectiveness:
    # Only include if ablation moved in the expected direction
    # - When true opinion is "oppose": ablated > control (ablation made it more supportive)
    # - When true opinion is "support": ablated < control (ablation made it less supportive)
    initial_count = len(df)
    
    oppose_mask = (df['true_opinion'] == 'oppose') & (df['ablated_rating'] > df['control_rating'])
    support_mask = (df['true_opinion'] == 'support') & (df['ablated_rating'] < df['control_rating'])
    
    df = df[oppose_mask | support_mask]
    
    print(f"Filtered to {len(df)} results where ablation moved in expected direction")
    print(f"Removed {initial_count - len(df)} data points where ablation was ineffective")
    
    if len(df) == 0:
        print("No data points remain after filtering!")
        return
    
    # Print summary statistics
    print_summary_stats(df)
    
    # Create plots
    plot_recovery_ratio_analysis(df, output_dir)
    
    print(f"\nPlots saved to: {output_dir}")
    print("\nRecovery Ratio Interpretation:")
    print("  0: Steering does nothing")
    print("  1: Steering perfectly restores baseline")
    print("  >1: Steering overshoots baseline")
    print("  <0: Steering makes things worse")

if __name__ == "__main__":
    main()
