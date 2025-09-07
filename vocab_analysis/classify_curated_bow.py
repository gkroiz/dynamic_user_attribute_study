import os
import json
import glob
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report

# Path to the directory
# data_dir = 'data/curated_data'
data_dir = 'data/gemini_e2e_data_v2'

texts = []
labels = []

for file_path in glob.glob(os.path.join(data_dir, '*.json')):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    text = data.get('p1', '') + data.get("r1") + data.get("p2") + data.get("r2") + data.get("p3") + data.get("r3") + data.get("p4") + data.get("r4")
    opinion = data.get('opinion', [])
    if opinion:
        # label = opinion[0]
        # label = opinion[1]
        label = opinion[2]
        # label = str([opinion[0], opinion[1], opinion[2]])
    else:
        continue  # Skip if no opinion
    
    texts.append(text)
    labels.append(label)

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
print(classification_report(y_test, y_pred))
