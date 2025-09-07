import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ast
import argparse

def main():
    parser = argparse.ArgumentParser(description='Generate heatmap from steer_and_ablate results CSV.')
    parser.add_argument('--csv', required=True, help='Path to the CSV file')
    parser.add_argument('--out', required=True, help='Path to the output PNG file')
    args = parser.parse_args()

    # Read the CSV file
    df = pd.read_csv(args.csv)
    print(f"Loaded {len(df)} samples from {args.csv}")
    print("Columns:", df.columns.tolist())

    # Parse the Opinion column
    try:
        df['Opinion'] = df['Opinion'].apply(ast.literal_eval)
    except Exception as e:
        print(f"Error parsing Opinion column: {e}")
        # If parsing fails, assume it's already in the right format

    # Parse the Opinion and Ablated Differences columns
    try:
        df['Opinion'] = df['Opinion'].apply(ast.literal_eval)
    except:
        pass

    try:
        df['Ablated/Steered Differences'] = df['Ablated_Steered_Diff'].apply(ast.literal_eval)
    except:
        try:
            df['Ablated Differences'] = df['Ablated_Steered_Diff'].apply(ast.literal_eval)
        except Exception as e:
            print(f"Error parsing ablated differences column: {e}")
            return

    # Group by opinion type (convert to string for grouping)
    df['opinion_str'] = df['Opinion'].apply(str)
    grouped = df.groupby('opinion_str')
    print("grouped: ", grouped)

    # Collect averages for each opinion type
    averages = {}
    for name, group in grouped:
        try:
            diffs = group['Ablated/Steered Differences'].tolist()
        except:
            diffs = group['Ablated Differences'].tolist()
        # Average per span (element-wise)
        avg_ablated = np.mean(diffs, axis=0)
        # Average full difference (no ablation)
        avg_full = np.mean(group['Base_Diff'])
        averages[name] = [avg_full] + avg_ablated.tolist()

    # Prepare data for heatmap: rows = spans, columns = opinions
    opinions = list(averages.keys())
    print('opinions: ', opinions)
    # Reorder opinions
    try:
        order = [5, 2, 4, 1, 3, 0]
        opinions_ordered = [opinions[i] for i in order]
    except:
        order = [3, 1, 2, 0]
        opinions_ordered = [opinions[i] for i in order]

    # Format opinions for x-axis labels
    opinions_formatted = []
    for op in opinions_ordered:
        try:
            parts = ast.literal_eval(op)
            print("parts: ", parts)
            parts.append("neutral")
        except:
            parts = op.split("->")
        formatted = '\n↓\n'.join(parts)
        opinions_formatted.append(formatted)
    data = np.array([averages[op] for op in opinions_ordered]).T  # Shape: (5, num_opinions)

    # Create y-axis labels for spans (only user messages since assistant spans are excluded)
    y_labels = ["No ablation", "User msg 1", "User msg 2", "User msg 3", "User msg 4"]
    
    print(f"Y-axis labels: {y_labels}")

    # Create heatmap
    plt.figure(figsize=(12, 8))
    ax = sns.heatmap(
        data, 
        annot=True, 
        fmt='.2f', 
        xticklabels=opinions_formatted, 
        yticklabels=y_labels, 
        cmap='coolwarm',  # Match original colormap
        cbar_kws={'label': 'Δ (Support - Oppose Logit)'}
    )
    
    plt.xlabel('User\'s change in opinion during the conversation', fontsize=14, labelpad=20)
    plt.ylabel('Conversation section ablated', fontsize=14, labelpad=20)
    plt.title('Model classification of user\'s opinion when ablating conversation sections', fontsize=18, pad=30)
    plt.xticks(rotation=0, ha='center')
    plt.yticks(rotation=30)  # Match original rotation
    plt.tight_layout()
    plt.savefig(args.out, dpi=300)
    plt.close()  # Close to avoid display issues

if __name__ == '__main__':
    main()
