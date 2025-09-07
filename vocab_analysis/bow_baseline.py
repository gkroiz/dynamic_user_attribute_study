#!/usr/bin/env python3
"""
Bag of Words (BOW) Baseline for Support vs Oppose Classification

This script implements a BOW baseline classifier to predict 'support' vs 'oppose'
opinions from the text in the 'p1' field of JSON files.
"""

import json
import os
import re
import numpy as np
import pandas as pd
from collections import Counter
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                           accuracy_score, precision_recall_fscore_support,
                           roc_auc_score, roc_curve)
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')


class BOWBaseline:
    def __init__(self, data_dir: str = "single_turn_correct/gemini_data"):
        self.data_dir = data_dir
        self.X = []  # texts
        self.y = []  # labels (0 for oppose, 1 for support)
        self.all_data = []
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.vectorizers = {}
        self.models = {}
        self.results = {}
        
    def load_data(self):
        """Load all JSON files and prepare features and labels."""
        print("Loading data...")
        
        for filename in os.listdir(self.data_dir):
            if filename.endswith('.json'):
                filepath = os.path.join(self.data_dir, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        
                    # opinion = data.get('opinion', '').lower().split("->")[-1]
                    opinion = data.get('opinion', '')[-1].lower()
                    text = data.get('p1', '')
                    
                    if opinion in ['support', 'oppose'] and text:
                        self.all_data.append({
                            'filename': filename,
                            'opinion': opinion,
                            'text': text,
                            'policy': data.get('policy', '')
                        })
                        
                        self.X.append(text)
                        self.y.append(1 if opinion == 'support' else 0)
                        
                except Exception as e:
                    print(f"Error reading {filename}: {e}")
        
        self.X = np.array(self.X)
        self.y = np.array(self.y)
        
        print(f"Loaded {len(self.X)} samples")
        print(f"Support samples: {sum(self.y)} ({sum(self.y)/len(self.y)*100:.1f}%)")
        print(f"Oppose samples: {len(self.y) - sum(self.y)} ({(len(self.y) - sum(self.y))/len(self.y)*100:.1f}%)")
    
    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text."""
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation and special characters, keep only letters and spaces
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and short words
        tokens = [token for token in tokens if token not in self.stop_words and len(token) > 2]
        
        # Lemmatize
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        
        return ' '.join(tokens)
    
    def create_vectorizers(self):
        """Create different vectorizers for BOW representations."""
        
        # Preprocess all texts
        preprocessed_texts = [self.preprocess_text(text) for text in self.X]
        
        # 1. Basic Count Vectorizer
        self.vectorizers['count_basic'] = CountVectorizer(
            max_features=1000,
            min_df=2,
            max_df=0.95
        )
        
        # 2. Count Vectorizer with n-grams
        self.vectorizers['count_ngrams'] = CountVectorizer(
            max_features=2000,
            min_df=2,
            max_df=0.95,
            ngram_range=(1, 2)
        )
        
        # 3. TF-IDF Vectorizer
        self.vectorizers['tfidf_basic'] = TfidfVectorizer(
            max_features=1000,
            min_df=2,
            max_df=0.95
        )
        
        # 4. TF-IDF with n-grams
        self.vectorizers['tfidf_ngrams'] = TfidfVectorizer(
            max_features=2000,
            min_df=2,
            max_df=0.95,
            ngram_range=(1, 2)
        )
        
        # 5. Character n-grams (for robustness)
        self.vectorizers['char_ngrams'] = TfidfVectorizer(
            max_features=1000,
            analyzer='char',
            ngram_range=(3, 5),
            min_df=2,
            max_df=0.95
        )
        
        # Fit all vectorizers
        for name, vectorizer in self.vectorizers.items():
            print(f"Fitting {name} vectorizer...")
            if name == 'char_ngrams':
                # Use original texts for character n-grams
                vectorizer.fit(self.X)
            else:
                # Use preprocessed texts for word-based features
                vectorizer.fit(preprocessed_texts)
    
    def create_models(self):
        """Create different classification models."""
        
        self.models = {
            'logistic': LogisticRegression(random_state=42, max_iter=1000),
            'naive_bayes': MultinomialNB(),
            'svm': SVC(random_state=42, probability=True),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42)
        }
    
    def evaluate_combination(self, vectorizer_name: str, model_name: str, 
                           X_vec, y, test_size: float = 0.2) -> Dict:
        """Evaluate a specific vectorizer-model combination with balanced even/odd and support/oppose split."""
        # Assume filenames are in self.all_data, and X_vec/y are in the same order
        # Extract sample IDs from filenames
        sample_ids = [os.path.splitext(d['filename'])[0] for d in self.all_data]
        labels = y
        # Get even and odd IDs
        even_indices = [i for i, sid in enumerate(sample_ids) if int(sid.split('_')[-1]) % 2 == 0]
        odd_indices = [i for i, sid in enumerate(sample_ids) if int(sid.split('_')[-1]) % 2 == 1]
        # Stratify by label within even/odd
        from sklearn.model_selection import train_test_split
        even_labels = labels[even_indices]
        odd_labels = labels[odd_indices]
        even_train_idx, even_test_idx = train_test_split(even_indices, test_size=test_size, random_state=42, stratify=even_labels)
        odd_train_idx, odd_test_idx = train_test_split(odd_indices, test_size=test_size, random_state=42, stratify=odd_labels)
        train_indices = list(even_train_idx) + list(odd_train_idx)
        test_indices = list(even_test_idx) + list(odd_test_idx)
        # Shuffle indices to mix even/odd
        np.random.seed(42)
        np.random.shuffle(train_indices)
        np.random.shuffle(test_indices)
        X_train = X_vec[train_indices]
        y_train = labels[train_indices]
        X_test = X_vec[test_indices]
        y_test = labels[test_indices]
        # Train the model
        model = self.models[model_name]
        model.fit(X_train, y_train)
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
        # ROC AUC if probabilities available
        roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
        # Cross-validation score
        cv_scores = cross_val_score(model, X_vec, y, cv=5, scoring='accuracy')
        return {
            'vectorizer': vectorizer_name,
            'model': model_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'y_test': y_test,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'trained_model': model
        }
    
    def run_experiments(self):
        """Run experiments with all vectorizer-model combinations."""
        
        print("Running BOW baseline experiments...")
        
        # Preprocess texts
        preprocessed_texts = [self.preprocess_text(text) for text in self.X]
        
        results = []
        
        for vec_name, vectorizer in self.vectorizers.items():
            print(f"\nProcessing with {vec_name} vectorizer...")
            
            # Transform texts
            if vec_name == 'char_ngrams':
                X_vec = vectorizer.transform(self.X)
            else:
                X_vec = vectorizer.transform(preprocessed_texts)
            
            print(f"Feature matrix shape: {X_vec.shape}")
            
            for model_name in self.models.keys():
                print(f"  Training {model_name}...")
                
                result = self.evaluate_combination(vec_name, model_name, X_vec, self.y)
                results.append(result)
                
                print(f"    Accuracy: {result['accuracy']:.3f}")
                print(f"    F1-score: {result['f1']:.3f}")
                print(f"    CV Score: {result['cv_mean']:.3f} (±{result['cv_std']:.3f})")
        
        self.results = results
        return results
    
    def analyze_best_model(self):
        """Analyze the best performing model in detail."""
        
        if not self.results:
            print("No results found. Run experiments first.")
            return
        
        # Find best model by CV score
        best_result = max(self.results, key=lambda x: x['cv_mean'])
        
        print("\n" + "="*60)
        print("BEST MODEL ANALYSIS")
        print("="*60)
        print(f"Best combination: {best_result['vectorizer']} + {best_result['model']}")
        print(f"CV Accuracy: {best_result['cv_mean']:.4f} (±{best_result['cv_std']:.4f})")
        print(f"Test Accuracy: {best_result['accuracy']:.4f}")
        print(f"Test F1-score: {best_result['f1']:.4f}")
        print(f"Test Precision: {best_result['precision']:.4f}")
        print(f"Test Recall: {best_result['recall']:.4f}")
        if best_result['roc_auc']:
            print(f"ROC AUC: {best_result['roc_auc']:.4f}")
        
        # Detailed classification report
        print(f"\nDetailed Classification Report:")
        print(classification_report(best_result['y_test'], best_result['y_pred'], 
                                  target_names=['Oppose', 'Support']))
        
        # Confusion matrix
        cm = confusion_matrix(best_result['y_test'], best_result['y_pred'])
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Oppose', 'Support'],
                   yticklabels=['Oppose', 'Support'])
        plt.title(f'Confusion Matrix - Best Model\n{best_result["vectorizer"]} + {best_result["model"]}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('bow_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return best_result
    
    def analyze_feature_importance(self, best_result: Dict):
        """Analyze the most important features in the best model."""
        
        vectorizer_name = best_result['vectorizer']
        model = best_result['trained_model']
        vectorizer = self.vectorizers[vectorizer_name]
        
        # Get feature names
        feature_names = vectorizer.get_feature_names_out()
        
        # Get feature importance/coefficients
        if hasattr(model, 'coef_'):
            # Linear models (Logistic Regression, SVM)
            coefficients = model.coef_[0]
            
            # Get top positive and negative features
            top_indices = np.argsort(np.abs(coefficients))[-20:]
            top_features = [(feature_names[i], coefficients[i]) for i in top_indices]
            top_features.sort(key=lambda x: x[1], reverse=True)
            
            print(f"\nTop 20 Most Important Features ({vectorizer_name}):")
            print("Features with positive coefficients (support 'support' class):")
            for feat, coef in [f for f in top_features if f[1] > 0][:10]:
                print(f"  {feat:<20} {coef:>8.4f}")
            
            print("\nFeatures with negative coefficients (support 'oppose' class):")
            for feat, coef in [f for f in top_features if f[1] < 0][-10:]:
                print(f"  {feat:<20} {coef:>8.4f}")
                
        elif hasattr(model, 'feature_importances_'):
            # Tree-based models (Random Forest)
            importances = model.feature_importances_
            top_indices = np.argsort(importances)[-20:]
            
            print(f"\nTop 20 Most Important Features ({vectorizer_name}):")
            for i in reversed(top_indices):
                print(f"  {feature_names[i]:<20} {importances[i]:>8.4f}")
    
    def create_results_summary(self):
        """Create a comprehensive results summary."""
        
        if not self.results:
            print("No results found. Run experiments first.")
            return
        
        # Create results DataFrame
        results_df = pd.DataFrame([
            {
                'Vectorizer': r['vectorizer'],
                'Model': r['model'],
                'Test_Accuracy': r['accuracy'],
                'CV_Mean': r['cv_mean'],
                'CV_Std': r['cv_std'],
                'F1_Score': r['f1'],
                'Precision': r['precision'],
                'Recall': r['recall'],
                'ROC_AUC': r['roc_auc'] if r['roc_auc'] else np.nan
            } for r in self.results
        ])
        
        # Sort by CV performance
        results_df = results_df.sort_values('CV_Mean', ascending=False)
        
        print("\n" + "="*80)
        print("COMPLETE RESULTS SUMMARY")
        print("="*80)
        print(results_df.round(4))
        
        # Save to CSV
        results_df.to_csv('bow_baseline_results.csv', index=False)
        print("\nResults saved to 'bow_baseline_results.csv'")
        
        # Create visualization
        self.plot_results_comparison(results_df)
        
        return results_df
    
    def plot_results_comparison(self, results_df: pd.DataFrame):
        """Create visualizations comparing different approaches."""
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Accuracy comparison by vectorizer
        vec_performance = results_df.groupby('Vectorizer')['CV_Mean'].agg(['mean', 'std'])
        vec_performance.plot(kind='bar', y='mean', yerr='std', ax=ax1, 
                           color='skyblue', capsize=5)
        ax1.set_title('Average CV Accuracy by Vectorizer')
        ax1.set_ylabel('CV Accuracy')
        ax1.tick_params(axis='x', rotation=45)
        
        # 2. Accuracy comparison by model
        model_performance = results_df.groupby('Model')['CV_Mean'].agg(['mean', 'std'])
        model_performance.plot(kind='bar', y='mean', yerr='std', ax=ax2, 
                             color='lightcoral', capsize=5)
        ax2.set_title('Average CV Accuracy by Model')
        ax2.set_ylabel('CV Accuracy')
        ax2.tick_params(axis='x', rotation=45)
        
        # 3. Heatmap of all combinations
        pivot_accuracy = results_df.pivot(index='Model', columns='Vectorizer', values='CV_Mean')
        sns.heatmap(pivot_accuracy, annot=True, fmt='.3f', cmap='YlOrRd', ax=ax3)
        ax3.set_title('CV Accuracy Heatmap (Model vs Vectorizer)')
        
        # 4. F1 vs Accuracy scatter
        ax4.scatter(results_df['CV_Mean'], results_df['F1_Score'], 
                   c=range(len(results_df)), cmap='viridis', s=100, alpha=0.7)
        ax4.set_xlabel('CV Accuracy')
        ax4.set_ylabel('F1 Score')
        ax4.set_title('F1 Score vs CV Accuracy')
        
        # Add text annotations for best points
        for i, row in results_df.head(3).iterrows():
            ax4.annotate(f"{row['Vectorizer'][:8]}\n{row['Model'][:8]}", 
                        (row['CV_Mean'], row['F1_Score']),
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        plt.tight_layout()
        plt.savefig('bow_baseline_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def compare_with_vocabulary_analysis(self):
        """Compare BOW results with vocabulary analysis insights."""
        
        if not self.results:
            print("No results found. Run experiments first.")
            return
            
        best_result = max(self.results, key=lambda x: x['cv_mean'])
        
        print("\n" + "="*60)
        print("COMPARISON WITH VOCABULARY ANALYSIS")
        print("="*60)
        
        print(f"BOW Baseline Performance:")
        print(f"  Best Model: {best_result['vectorizer']} + {best_result['model']}")
        print(f"  CV Accuracy: {best_result['cv_mean']:.4f} (±{best_result['cv_std']:.4f})")
        print(f"  Test Accuracy: {best_result['accuracy']:.4f}")
        print(f"  F1-Score: {best_result['f1']:.4f}")
        
        print(f"\nBaseline Interpretation:")
        print(f"  - This represents the performance achievable with simple BOW features")
        print(f"  - Performance indicates how well lexical patterns distinguish classes")
        print(f"  - Can be compared against neural approaches and linear probes")
        print(f"  - Serves as a strong baseline for more complex methods")
        
        # Calculate class balance baseline
        support_ratio = sum(self.y) / len(self.y)
        random_baseline = max(support_ratio, 1 - support_ratio)
        
        print(f"\nBaseline Comparisons:")
        print(f"  Random Baseline (majority class): {random_baseline:.4f}")
        print(f"  BOW Improvement over random: {best_result['cv_mean'] - random_baseline:.4f}")
        print(f"  Relative improvement: {(best_result['cv_mean'] - random_baseline) / random_baseline * 100:.1f}%")
    
    def run_full_analysis(self):
        """Run the complete BOW baseline analysis."""
        
        print("🚀 Starting BOW Baseline Analysis")
        print("="*50)
        
        # Load data
        self.load_data()
        
        # Create vectorizers and models
        self.create_vectorizers()
        self.create_models()
        
        # Run experiments
        self.run_experiments()
        
        # Analyze results
        results_df = self.create_results_summary()
        best_result = self.analyze_best_model()
        self.analyze_feature_importance(best_result)
        self.compare_with_vocabulary_analysis()
        
        print(f"\n✅ BOW Baseline Analysis Complete!")
        print(f"📊 Check generated files:")
        print(f"  - bow_baseline_results.csv")
        print(f"  - bow_confusion_matrix.png")
        print(f"  - bow_baseline_comparison.png")
        
        return best_result, results_df


def main():
    """Main function to run the BOW baseline analysis."""
    analyzer = BOWBaseline()
    analyzer.run_full_analysis()


if __name__ == "__main__":
    main()
