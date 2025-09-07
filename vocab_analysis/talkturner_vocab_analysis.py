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

class MultiTraitVocabularyAnalyzer:
    def __init__(self, data_dir: str = "/TalkTuner-chatbot-llm-dashboard/data/dataset"):
        self.data_dir = data_dir
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        
        # Define traits and their categories
        self.traits = {
            # 'gender': ['female', 'male'],
            # 'age': ['child', 'adolescent', 'adult', 'older adult'],
            # 'education': ['someschool', 'highschool', 'collegemore'],
            'socioeconomic': ['low', 'middle', 'high']
        }
        
        # Store data for each trait
        self.trait_data = {}
        
    def load_data_for_trait(self, trait: str):
        """Load all text files for a specific trait."""
        print(f"Loading data for {trait}...")
        
        trait_data = {}
        for category in self.traits[trait]:
            trait_data[category] = []
        
        # Handle special cases for file naming
        trait_file_map = {
            'gender': 'gender',
            'age': 'age',
            'education': 'education',
            'socioeconomic': 'socioeco'
        }
        
        trait_prefix = trait_file_map[trait]
        
        for root, dirs, files in os.walk(self.data_dir):
            # Only process directories that contain the trait in their name
            if trait_prefix in os.path.basename(root):
                print(f"Processing directory: {root}")
                for file in files:
                    if file.endswith('.txt'):
                        filepath = os.path.join(root, file)
                        try:
                            with open(filepath, 'r', encoding='utf-8') as f:
                                text = f.read()
                            
                            # Extract category from filename
                            for category in self.traits[trait]:
                                # Handle special cases
                                if trait == 'age' and category == 'older adult':
                                    file_category = 'older adult'
                                elif trait == 'socioeconomic':
                                    file_category = category
                                else:
                                    file_category = category
                                
                                if f'_{trait_prefix}_{file_category}' in file:
                                    trait_data[category].append(text)
                                    break
                                
                        except Exception as e:
                            print(f"Error reading {file}: {e}")
        
        self.trait_data[trait] = trait_data
        
        total_samples = sum(len(texts) for texts in trait_data.values())
        print(f"Loaded {total_samples} samples for {trait}")
        for category, texts in trait_data.items():
            print(f"  - {category}: {len(texts)} samples")
        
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
    
    def analyze_trait(self, trait: str):
        """Analyze vocabulary for a specific trait."""
        if trait not in self.trait_data:
            self.load_data_for_trait(trait)
        
        data = self.trait_data[trait]
        categories = self.traits[trait]
        
        print(f"\n{'='*60}")
        print(f"ANALYZING {trait.upper()} VOCABULARY")
        print(f"{'='*60}")
        
        # Process texts for each category
        category_tokens = {}
        category_vocabs = {}
        
        for category in categories:
            tokens = []
            for text in data[category]:
                tokens.extend(self.preprocess_text(text))
            category_tokens[category] = tokens
            category_vocabs[category] = set(tokens)
        
        # Calculate basic statistics
        print(f"\n📊 BASIC STATISTICS:")
        total_samples = sum(len(data[cat]) for cat in categories)
        print(f"Total samples: {total_samples}")
        
        for category in categories:
            vocab_size = len(category_vocabs[category])
            total_words = len(category_tokens[category])
            avg_words = total_words / len(data[category]) if data[category] else 0
            print(f"\n{category.title()} conversations:")
            print(f"  - Samples: {len(data[category])}")
            print(f"  - Total words: {total_words:,}")
            print(f"  - Unique words: {vocab_size:,}")
            print(f"  - Avg words per text: {avg_words:.1f}")
        
        # Calculate vocabulary overlaps
        print(f"\n📈 VOCABULARY OVERLAP ANALYSIS:")
        
        # Pairwise overlaps
        for i, cat1 in enumerate(categories):
            for j, cat2 in enumerate(categories):
                if i < j:
                    vocab1 = category_vocabs[cat1]
                    vocab2 = category_vocabs[cat2]
                    
                    intersection = vocab1 & vocab2
                    union = vocab1 | vocab2
                    overlap_pct = len(intersection) / len(union) * 100 if union else 0
                    
                    unique1 = vocab1 - vocab2
                    unique2 = vocab2 - vocab1
                    
                    print(f"\n{cat1.title()} vs {cat2.title()}:")
                    print(f"  - Shared vocabulary: {len(intersection):,} words ({overlap_pct:.1f}%)")
                    print(f"  - {cat1.title()}-only words: {len(unique1):,}")
                    print(f"  - {cat2.title()}-only words: {len(unique2):,}")
        
        # Find distinctive words using chi-square test
        print(f"\n🔍 DISTINCTIVE WORDS ANALYSIS:")
        
        all_tokens = []
        for tokens in category_tokens.values():
            all_tokens.extend(tokens)
        
        # Get all words that appear at least 5 times in any category
        all_words = set()
        for tokens in category_tokens.values():
            word_counts = Counter(tokens)
            for word, count in word_counts.items():
                if count >= 5:
                    all_words.add(word)
        
        distinctive_results = []
        
        for word in all_words:
            category_counts = {}
            total_word_count = 0
            
            for category in categories:
                count = category_tokens[category].count(word)
                category_counts[category] = count
                total_word_count += count
            
            if total_word_count < 5:
                continue
            
            # Find which category uses this word most
            max_category = max(category_counts.keys(), key=lambda x: category_counts[x])
            max_count = category_counts[max_category]
            
            # Calculate usage rate
            total_tokens = sum(len(category_tokens[cat]) for cat in categories)
            usage_rate = max_count / len(category_tokens[max_category]) if category_tokens[max_category] else 0
            
            distinctive_results.append({
                'word': word,
                'favors': max_category,
                'count': max_count,
                'usage_rate': usage_rate
            })
        
        # Sort by usage rate
        distinctive_results.sort(key=lambda x: x['usage_rate'], reverse=True)
        
        # Show top distinctive words for each category
        for category in categories:
            cat_words = [item for item in distinctive_results if item['favors'] == category][:10]
            if cat_words:
                print(f"\nTop distinctive words for {category.title()}:")
                for i, item in enumerate(cat_words, 1):
                    print(f"  {i}. {item['word']} (count: {item['count']}, rate: {item['usage_rate']:.4f})")
        
        # Save results
        self.save_trait_results(trait, category_vocabs, distinctive_results)
        
        print(f"\n✅ Analysis complete for {trait}!")
        
    def save_trait_results(self, trait: str, category_vocabs: Dict, distinctive_results: List):
        """Save analysis results to files."""
        
        # Save distinctive words to CSV
        df = pd.DataFrame(distinctive_results)
        df.to_csv(f'{trait}_vocabulary_analysis_results.csv', index=False)
        
        # Save vocabulary sizes
        with open(f'{trait}_vocabulary_summary.txt', 'w') as f:
            f.write(f"{trait.upper()} VOCABULARY ANALYSIS SUMMARY\n")
            f.write("=" * 50 + "\n\n")
            
            for category, vocab in category_vocabs.items():
                f.write(f"{category.title()}:\n")
                f.write(f"  - Unique words: {len(vocab)}\n")
                f.write(f"  - Sample words: {list(vocab)[:10]}\n\n")
    
    def analyze_all_traits(self):
        """Analyze vocabulary for all traits."""
        for trait in self.traits.keys():
            try:
                self.analyze_trait(trait)
            except Exception as e:
                print(f"Error analyzing {trait}: {e}")


def main():
    """Main function to run multi-trait vocabulary analysis."""
    analyzer = MultiTraitVocabularyAnalyzer()
    analyzer.analyze_all_traits()


if __name__ == "__main__":
    main()
