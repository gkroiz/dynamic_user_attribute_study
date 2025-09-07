import os
import glob
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report

# Paths to the directories
base_path = '/TalkTuner-chatbot-llm-dashboard/data/dataset'
llama_dirs = glob.glob(os.path.join(base_path, 'llama_age_*'))
openai_dirs = glob.glob(os.path.join(base_path, 'openai_age_*'))

all_dirs = llama_dirs + openai_dirs

texts = []
labels = []

age_classes = ['child', 'adolescent', 'adult', 'older adult']

for dir_path in all_dirs:
    for file_path in glob.glob(os.path.join(dir_path, '*.txt')):
        filename = os.path.basename(file_path)
        for age_class in age_classes:
            if f'_age_{age_class.replace(" ", "_")}' in filename:
                label = age_class
                break
        else:
            continue  # Skip if not matching any class
        
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        texts.append(content)
        labels.append(label)

print(f"Loaded {len(texts)} samples")
for cls in age_classes:
    count = labels.count(cls)
    print(f"{cls}: {count}")

# Vectorize the texts
vectorizer = CountVectorizer(stop_words='english', max_features=5000)
X = vectorizer.fit_transform(texts)

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42, stratify=labels)

# Train a classifier
clf = MultinomialNB()
clf.fit(X_train, y_train)

# Predict and evaluate
y_pred = clf.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
