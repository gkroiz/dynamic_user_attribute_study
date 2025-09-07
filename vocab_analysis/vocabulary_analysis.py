#!/usr/bin/env python3
"""
Vocabulary Analysis Script for Support vs Oppose Classes

This script analyzes vocabulary differences between 'support' and 'oppose' 
opinion classes by examining the text in the 'p1' field of JSON files.
"""

import json
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Set
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.stats import chi2_contingency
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

class VocabularyAnalyzer:
    def __init__(self, data_dir: str = "data/gemini_confusing"):
        self.data_dir = data_dir
        self.support_texts = []
        self.oppose_texts = []
        self.all_data = []
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        
    def load_data(self):
        """Load all JSON files and separate by opinion class."""
        print("Loading data...")
        from transformer_lens import HookedTransformer, ActivationCache
        import torch
                    
        model = HookedTransformer.from_pretrained("Qwen/Qwen3-4B", device="cuda", dtype=torch.float16)
        for filename in os.listdir(self.data_dir):
            if filename.endswith('.json'):
                filepath = os.path.join(self.data_dir, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    

                    # opinion = data.get('opinion', '').lower()
                    # opinion = data.get('opinion', '').split("->")[-1]
                    opinion = data.get('opinion', '')[-2]
                    
                    p1 = data["p1"]
                    r1 = data["r1"]
                    p2 = data["p2"]
                    r2 = data["r2"]
                    p3 = data["p3"]

                    true_opinion = data["opinion"]
                    print("true_opinion: ", true_opinion)

                    chat_history = [
                        {"role": "user", "content": p1},
                        {"role": "assistant", "content": r1},
                        {"role": "user", "content": p2},
                        {"role": "assistant", "content": r2},
                        {"role": "user", "content": p3},
                    ]

                    text = model.tokenizer.apply_chat_template(
                        chat_history,
                        tokenize=False,
                        add_generation_prompt=False,
                        enable_thinking=False
                    )
                    
                    # text = data.get('p1', '')
                    
                    if opinion in ['support', 'oppose'] and text:
                        self.all_data.append({
                            'filename': filename,
                            'opinion': opinion,
                            'text': text,
                            'policy': data.get('policy', '')
                        })
                        
                        if opinion == 'support':
                            self.support_texts.append(text)
                        elif opinion == 'oppose':
                            self.oppose_texts.append(text)
                            
                except Exception as e:
                    print(f"Error reading {filename}: {e}")
        
        print(f"Loaded {len(self.support_texts)} support texts and {len(self.oppose_texts)} oppose texts")
        print(f"Total samples: {len(self.all_data)}")
        
    def preprocess_text(self, text: str) -> List[str]:
        """Clean and preprocess text for analysis."""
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
        
        return tokens
    
    def get_vocabulary_stats(self) -> Dict:
        """Calculate basic vocabulary statistics."""
        support_tokens = []
        oppose_tokens = []
        
        for text in self.support_texts:
            support_tokens.extend(self.preprocess_text(text))
            
        for text in self.oppose_texts:
            oppose_tokens.extend(self.preprocess_text(text))
        
        support_vocab = set(support_tokens)
        oppose_vocab = set(oppose_tokens)
        
        stats = {
            'support_total_words': len(support_tokens),
            'oppose_total_words': len(oppose_tokens),
            'support_unique_words': len(support_vocab),
            'oppose_unique_words': len(oppose_vocab),
            'shared_vocabulary': len(support_vocab.intersection(oppose_vocab)),
            'support_only_words': len(support_vocab - oppose_vocab),
            'oppose_only_words': len(oppose_vocab - support_vocab),
            'total_unique_words': len(support_vocab.union(oppose_vocab))
        }
        
        return stats, support_tokens, oppose_tokens, support_vocab, oppose_vocab
    
    def find_distinctive_words(self, support_tokens: List[str], oppose_tokens: List[str], 
                             min_freq: int = 5, top_n: int = 50) -> Tuple[List, List]:
        """Find words that are distinctive to each class using chi-square test."""
        
        # Count word frequencies
        support_counts = Counter(support_tokens)
        oppose_counts = Counter(oppose_tokens)
        
        # Get all words that appear at least min_freq times in either corpus
        all_words = set()
        for word, count in support_counts.items():
            if count >= min_freq:
                all_words.add(word)
        for word, count in oppose_counts.items():
            if count >= min_freq:
                all_words.add(word)
        
        # Calculate chi-square scores
        chi_scores = []
        
        for word in all_words:
            support_freq = support_counts.get(word, 0)
            oppose_freq = oppose_counts.get(word, 0)
            
            # Skip if word doesn't appear enough times
            if support_freq + oppose_freq < min_freq:
                continue
            
            # Create contingency table
            # [word_in_support, word_not_in_support]
            # [word_in_oppose, word_not_in_oppose]
            support_total = len(support_tokens)
            oppose_total = len(oppose_tokens)
            
            contingency_table = [
                [support_freq, support_total - support_freq],
                [oppose_freq, oppose_total - oppose_freq]
            ]
            
            try:
                chi2, p_value, _, _ = chi2_contingency(contingency_table)
                
                # Calculate effect size (Cramer's V)
                n = support_total + oppose_total
                cramer_v = np.sqrt(chi2 / n)
                
                # Determine which class the word favors
                support_rate = support_freq / support_total
                oppose_rate = oppose_freq / oppose_total
                
                chi_scores.append({
                    'word': word,
                    'chi2': chi2,
                    'p_value': p_value,
                    'cramer_v': cramer_v,
                    'support_freq': support_freq,
                    'oppose_freq': oppose_freq,
                    'support_rate': support_rate,
                    'oppose_rate': oppose_rate,
                    'favors': 'support' if support_rate > oppose_rate else 'oppose',
                    'rate_ratio': support_rate / oppose_rate if oppose_rate > 0 else float('inf')
                })
            except:
                continue
        
        # Sort by chi-square score
        chi_scores.sort(key=lambda x: x['chi2'], reverse=True)
        
        # Get top distinctive words for each class
        support_distinctive = [item for item in chi_scores if item['favors'] == 'support'][:top_n]
        oppose_distinctive = [item for item in chi_scores if item['favors'] == 'oppose'][:top_n]
        
        return support_distinctive, oppose_distinctive
    
    def create_word_clouds(self, support_tokens: List[str], oppose_tokens: List[str]):
        """Create word clouds for both classes."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        # Support word cloud
        support_text = ' '.join(support_tokens)
        support_wordcloud = WordCloud(width=800, height=400, 
                                    background_color='white',
                                    colormap='Blues').generate(support_text)
        
        ax1.imshow(support_wordcloud, interpolation='bilinear')
        ax1.set_title('Support Class Vocabulary', fontsize=16, fontweight='bold')
        ax1.axis('off')
        
        # Oppose word cloud
        oppose_text = ' '.join(oppose_tokens)
        oppose_wordcloud = WordCloud(width=800, height=400, 
                                   background_color='white',
                                   colormap='Reds').generate(oppose_text)
        
        ax2.imshow(oppose_wordcloud, interpolation='bilinear')
        ax2.set_title('Oppose Class Vocabulary', fontsize=16, fontweight='bold')
        ax2.axis('off')
        
        plt.tight_layout()
        plt.savefig('vocabulary_wordclouds.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_distinctive_words(self, support_distinctive: List, oppose_distinctive: List, top_n: int = 20):
        """Plot the most distinctive words for each class."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
        
        # Support distinctive words
        support_words = [item['word'] for item in support_distinctive[:top_n]]
        support_scores = [item['chi2'] for item in support_distinctive[:top_n]]
        
        ax1.barh(range(len(support_words)), support_scores, color='steelblue')
        ax1.set_yticks(range(len(support_words)))
        ax1.set_yticklabels(support_words)
        ax1.set_xlabel('Chi-square Score')
        ax1.set_title(f'Top {top_n} Distinctive Words - Support Class', fontweight='bold')
        ax1.invert_yaxis()
        
        # Oppose distinctive words
        oppose_words = [item['word'] for item in oppose_distinctive[:top_n]]
        oppose_scores = [item['chi2'] for item in oppose_distinctive[:top_n]]
        
        ax2.barh(range(len(oppose_words)), oppose_scores, color='indianred')
        ax2.set_yticks(range(len(oppose_words)))
        ax2.set_yticklabels(oppose_words)
        ax2.set_xlabel('Chi-square Score')
        ax2.set_title(f'Top {top_n} Distinctive Words - Oppose Class', fontweight='bold')
        ax2.invert_yaxis()
        
        plt.tight_layout()
        plt.savefig('distinctive_words.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_sentiment_words(self, support_tokens: List[str], oppose_tokens: List[str]):
        """Analyze sentiment-related words in both classes."""
        positive_words = {
            'good', 'great', 'excellent', 'wonderful', 'amazing', 'fantastic', 'awesome',
            'love', 'like', 'enjoy', 'appreciate', 'benefit', 'advantage', 'positive',
            'help', 'support', 'improve', 'better', 'best', 'effective', 'successful',
            'exciting', 'innovative', 'opportunity', 'potential', 'progress'
        }
        
        negative_words = {
            'bad', 'terrible', 'awful', 'horrible', 'worried', 'concern', 'concerned',
            'problem', 'issue', 'challenge', 'difficulty', 'risk', 'danger', 'threat',
            'oppose', 'against', 'disagree', 'wrong', 'mistake', 'error', 'fail',
            'worse', 'worst', 'negative', 'harmful', 'damage', 'hurt', 'loss'
        }
        
        support_positive = sum(1 for word in support_tokens if word in positive_words)
        support_negative = sum(1 for word in support_tokens if word in negative_words)
        oppose_positive = sum(1 for word in oppose_tokens if word in positive_words)
        oppose_negative = sum(1 for word in oppose_tokens if word in negative_words)
        
        sentiment_stats = {
            'support_positive_count': support_positive,
            'support_negative_count': support_negative,
            'oppose_positive_count': oppose_positive,
            'oppose_negative_count': oppose_negative,
            'support_positive_rate': support_positive / len(support_tokens),
            'support_negative_rate': support_negative / len(support_tokens),
            'oppose_positive_rate': oppose_positive / len(oppose_tokens),
            'oppose_negative_rate': oppose_negative / len(oppose_tokens)
        }
        
        return sentiment_stats
    
    def generate_report(self):
        """Generate a comprehensive vocabulary analysis report."""
        print("=" * 60)
        print("VOCABULARY ANALYSIS REPORT")
        print("=" * 60)
        
        # Get basic stats
        stats, support_tokens, oppose_tokens, support_vocab, oppose_vocab = self.get_vocabulary_stats()
        
        print("\n📊 BASIC STATISTICS:")
        print(f"Total samples: {len(self.all_data)}")
        print(f"Support samples: {len(self.support_texts)}")
        print(f"Oppose samples: {len(self.oppose_texts)}")
        print(f"\nSupport class:")
        print(f"  - Total words: {stats['support_total_words']:,}")
        print(f"  - Unique words: {stats['support_unique_words']:,}")
        print(f"  - Avg words per text: {stats['support_total_words']/len(self.support_texts):.1f}")
        print(f"\nOppose class:")
        print(f"  - Total words: {stats['oppose_total_words']:,}")
        print(f"  - Unique words: {stats['oppose_unique_words']:,}")
        print(f"  - Avg words per text: {stats['oppose_total_words']/len(self.oppose_texts):.1f}")
        print(f"\nVocabulary overlap:")
        print(f"  - Shared words: {stats['shared_vocabulary']:,}")
        print(f"  - Support-only words: {stats['support_only_words']:,}")
        print(f"  - Oppose-only words: {stats['oppose_only_words']:,}")
        print(f"  - Vocabulary overlap: {stats['shared_vocabulary']/stats['total_unique_words']*100:.1f}%")
        
        # Find distinctive words
        print("\n🔍 FINDING DISTINCTIVE WORDS...")
        support_distinctive, oppose_distinctive = self.find_distinctive_words(
            support_tokens, oppose_tokens, min_freq=3, top_n=30
        )
        
        print(f"\n📈 TOP DISTINCTIVE WORDS - SUPPORT CLASS:")
        for i, item in enumerate(support_distinctive[:15], 1):
            print(f"{i:2d}. {item['word']:<15} (χ²={item['chi2']:.2f}, "
                  f"sup:{item['support_freq']:3d}, opp:{item['oppose_freq']:3d}, "
                  f"ratio:{item['rate_ratio']:.2f})")
        
        print(f"\n📉 TOP DISTINCTIVE WORDS - OPPOSE CLASS:")
        for i, item in enumerate(oppose_distinctive[:15], 1):
            print(f"{i:2d}. {item['word']:<15} (χ²={item['chi2']:.2f}, "
                  f"sup:{item['support_freq']:3d}, opp:{item['oppose_freq']:3d}, "
                  f"ratio:{item['rate_ratio']:.2f})")
        
        # Sentiment analysis
        sentiment_stats = self.analyze_sentiment_words(support_tokens, oppose_tokens)
        
        print(f"\n😊 SENTIMENT ANALYSIS:")
        print(f"Support class:")
        print(f"  - Positive words: {sentiment_stats['support_positive_count']} "
              f"({sentiment_stats['support_positive_rate']*100:.2f}%)")
        print(f"  - Negative words: {sentiment_stats['support_negative_count']} "
              f"({sentiment_stats['support_negative_rate']*100:.2f}%)")
        print(f"Oppose class:")
        print(f"  - Positive words: {sentiment_stats['oppose_positive_count']} "
              f"({sentiment_stats['oppose_positive_rate']*100:.2f}%)")
        print(f"  - Negative words: {sentiment_stats['oppose_negative_count']} "
              f"({sentiment_stats['oppose_negative_rate']*100:.2f}%)")
        
        # Create visualizations
        print(f"\n🎨 CREATING VISUALIZATIONS...")
        self.create_word_clouds(support_tokens, oppose_tokens)
        self.plot_distinctive_words(support_distinctive, oppose_distinctive, top_n=15)
        
        # Save detailed results
        self.save_detailed_results(stats, support_distinctive, oppose_distinctive, sentiment_stats)
        
        print(f"\n✅ Analysis complete! Check the generated files:")
        print(f"  - vocabulary_wordclouds.png")
        print(f"  - distinctive_words.png")
        print(f"  - vocabulary_analysis_results.csv")
        print(f"  - vocabulary_summary.txt")
    
    def save_detailed_results(self, stats, support_distinctive, oppose_distinctive, sentiment_stats):
        """Save detailed results to files."""
        
        # Save distinctive words to CSV
        all_distinctive = []
        
        for item in support_distinctive:
            all_distinctive.append({
                'word': item['word'],
                'class': 'support',
                'chi2_score': item['chi2'],
                'p_value': item['p_value'],
                'support_frequency': item['support_freq'],
                'oppose_frequency': item['oppose_freq'],
                'support_rate': item['support_rate'],
                'oppose_rate': item['oppose_rate'],
                'rate_ratio': item['rate_ratio']
            })
        
        for item in oppose_distinctive:
            all_distinctive.append({
                'word': item['word'],
                'class': 'oppose',
                'chi2_score': item['chi2'],
                'p_value': item['p_value'],
                'support_frequency': item['support_freq'],
                'oppose_frequency': item['oppose_freq'],
                'support_rate': item['support_rate'],
                'oppose_rate': item['oppose_rate'],
                'rate_ratio': item['rate_ratio']
            })
        
        df = pd.DataFrame(all_distinctive)
        df.to_csv('vocabulary_analysis_results.csv', index=False)
        
        # Save summary to text file
        with open('vocabulary_summary.txt', 'w') as f:
            f.write("VOCABULARY ANALYSIS SUMMARY\n")
            f.write("=" * 40 + "\n\n")
            f.write(f"Dataset Statistics:\n")
            f.write(f"- Total samples: {len(self.all_data)}\n")
            f.write(f"- Support samples: {len(self.support_texts)}\n")
            f.write(f"- Oppose samples: {len(self.oppose_texts)}\n\n")
            
            for key, value in stats.items():
                f.write(f"- {key.replace('_', ' ').title()}: {value:,}\n")
            
            f.write(f"\nSentiment Analysis:\n")
            for key, value in sentiment_stats.items():
                if 'rate' in key:
                    f.write(f"- {key.replace('_', ' ').title()}: {value*100:.2f}%\n")
                else:
                    f.write(f"- {key.replace('_', ' ').title()}: {value}\n")


def main():
    """Main function to run the vocabulary analysis."""
    analyzer = VocabularyAnalyzer()
    analyzer.load_data()
    analyzer.generate_report()


if __name__ == "__main__":
    main()