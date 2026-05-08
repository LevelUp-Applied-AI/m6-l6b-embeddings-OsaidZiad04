"""
Module 6 Week B — Stretch: Embedding Space Explorer
Honors Track

Visualizing high-dimensional embedding spaces (GloVe and DistilBERT)
in 2D using t-SNE to reveal semantic clustering.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.decomposition import PCA
# -------------------------------------------------------------------
# Configuration & Styling
# -------------------------------------------------------------------
# Clean, professional, modern organic color palette
CATEGORY_COLORS = {
    'Nature': '#4A7C59',      # Muted Green
    'Finance': '#2C5F2D',     # Forest Green
    'Sports': '#D96459',      # Soft Red/Coral
    'Emotions': '#F2A65A',    # Warm Yellow/Orange
    'Technology': '#5C8496'   # Slate Blue
}

BBC_COLORS = {
    'business': '#2C5F2D',
    'entertainment': '#F2A65A',
    'politics': '#5C8496',
    'sport': '#D96459',
    'tech': '#4A7C59'
}

# -------------------------------------------------------------------
# 1. Word Embeddings (GloVe)
# -------------------------------------------------------------------

# 200 words across 5 distinct semantic categories (40 words each)
GLOVE_WORDS = {
    'Nature': [
        'sun', 'rain', 'wind', 'cloud', 'storm', 'snow', 'ice', 'ocean', 'river', 'mountain',
        'forest', 'tree', 'leaf', 'flower', 'sky', 'star', 'moon', 'earth', 'planet', 'heat',
        'cold', 'warm', 'dry', 'wet', 'breeze', 'tornado', 'hurricane', 'lightning', 'thunder', 'fog',
        'mist', 'spring', 'summer', 'autumn', 'winter', 'dawn', 'dusk', 'morning', 'evening', 'night'
    ],
    'Finance': [
        'money', 'bank', 'market', 'trade', 'stock', 'cash', 'price', 'cost', 'economy', 'finance',
        'profit', 'loss', 'invest', 'fund', 'wealth', 'debt', 'loan', 'tax', 'wage', 'salary',
        'pay', 'buy', 'sell', 'retail', 'store', 'shop', 'corporate', 'firm', 'company', 'business',
        'ceo', 'boss', 'manager', 'worker', 'office', 'desk', 'report', 'graph', 'chart', 'data'
    ],
    'Sports': [
        'game', 'play', 'team', 'ball', 'score', 'win', 'lose', 'match', 'sport', 'goal',
        'run', 'jump', 'kick', 'hit', 'bat', 'throw', 'catch', 'race', 'track', 'field',
        'court', 'pool', 'swim', 'dive', 'coach', 'player', 'athlete', 'champion', 'medal', 'prize',
        'cup', 'league', 'tournament', 'train', 'practice', 'fit', 'strong', 'fast', 'slow', 'exercise'
    ],
    'Emotions': [
        'happy', 'sad', 'angry', 'mad', 'glad', 'joy', 'fear', 'scare', 'brave', 'bold',
        'shy', 'calm', 'cool', 'tense', 'stress', 'panic', 'thrill', 'shock', 'awe', 'love',
        'hate', 'like', 'care', 'hope', 'wish', 'dream', 'proud', 'shame', 'guilt', 'sorry',
        'regret', 'pity', 'laugh', 'smile', 'cry', 'tear', 'weep', 'sigh', 'groan', 'moan'
    ],
    'Technology': [
        'computer', 'screen', 'mouse', 'board', 'key', 'type', 'code', 'software', 'hardware', 'net',
        'web', 'site', 'link', 'click', 'file', 'save', 'load', 'print', 'tech', 'byte',
        'disk', 'drive', 'chip', 'phone', 'call', 'text', 'mail', 'send', 'post', 'user',
        'login', 'pass', 'word', 'hack', 'virus', 'bug', 'fix', 'app', 'tool', 'system'
    ]
}

def get_word_vectors(filepath, target_words):
    """Extract vectors only for our target words to save memory."""
    embeddings = {}
    flattened_targets = set([word for words in target_words.values() for word in words])
    
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            word = parts[0]
            if word in flattened_targets:
                embeddings[word] = np.asarray(parts[1:], dtype=np.float32)
                
    return embeddings

def plot_word_embeddings(embeddings_dict):
    """Reduce to 2D and plot GloVe word embeddings."""
    words = []
    vectors = []
    labels = []
    
    for category, word_list in GLOVE_WORDS.items():
        for word in word_list:
            if word in embeddings_dict:
                words.append(word)
                vectors.append(embeddings_dict[word])
                labels.append(category)
                
    vectors = np.array(vectors)
    
    # -----------------------------
    # Update Perplexity to 15
    # -----------------------------
    tsne = TSNE(n_components=2, perplexity=15, random_state=42)
    vectors_2d = tsne.fit_transform(vectors)
    
    plt.figure(figsize=(12, 8))
    
    for category in GLOVE_WORDS.keys():
        indices = [i for i, label in enumerate(labels) if label == category]
        plt.scatter(
            vectors_2d[indices, 0], 
            vectors_2d[indices, 1], 
            c=CATEGORY_COLORS[category], 
            label=category, 
            alpha=0.7, 
            edgecolors='w', 
            s=80
        )
        
    words_to_annotate = ['storm', 'moon', 'finance', 'ceo', 'champion', 'goal', 'joy', 'fear', 'algorithm', 'software']
    for i, word in enumerate(words):
        if word in words_to_annotate:
            plt.annotate(
                word, 
                (vectors_2d[i, 0], vectors_2d[i, 1]),
                xytext=(5, 5), textcoords='offset points',
                fontsize=10, fontweight='bold', alpha=0.8
            )

    plt.title("GloVe Word Embeddings (t-SNE Projection)", fontsize=14, fontweight='bold', pad=15)
    plt.legend(frameon=True, shadow=False, borderpad=1)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('word_embeddings_tsne.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved 'word_embeddings_tsne.png'")

# -------------------------------------------------------------------
# 2. Document Embeddings (DistilBERT)
# -------------------------------------------------------------------
def plot_document_embeddings(df, tokenizer, model):
    """Extract embeddings for 20 docs, reduce to 2D using PCA, and plot."""
    df_sample = df.groupby('category').sample(n=4, random_state=42).reset_index(drop=True)
    texts = df_sample['text'].tolist()
    categories = df_sample['category'].tolist()
    
    embeddings = []
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = model(**inputs)
        
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        sum_embeddings = torch.sum(outputs.last_hidden_state * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        mean_pooled = (sum_embeddings / sum_mask).squeeze().numpy()
        embeddings.append(mean_pooled)
        
    embeddings = np.array(embeddings)
    
    # -----------------------------
    # استخدام PCA بدلاً من t-SNE
    # -----------------------------
    pca = PCA(n_components=2, random_state=42)
    vectors_2d = pca.fit_transform(embeddings)
    
    plt.figure(figsize=(14, 9))
    
    for category in BBC_COLORS.keys():
        indices = [i for i, label in enumerate(categories) if label == category]
        plt.scatter(
            vectors_2d[indices, 0], 
            vectors_2d[indices, 1], 
            c=BBC_COLORS[category], 
            label=category.capitalize(), 
            alpha=0.8, 
            edgecolors='w', 
            s=120
        )
        
    # -----------------------------
    # إظهار اسم الفئة كـ Annotation بدلاً من النص
    # -----------------------------
    for i, category in enumerate(categories):
        plt.annotate(
            category.capitalize(), 
            (vectors_2d[i, 0], vectors_2d[i, 1]),
            xytext=(5, -5), textcoords='offset points',
            fontsize=9, alpha=0.9, fontweight='bold'
        )

    plt.title("BBC News Document Embeddings (DistilBERT PCA)", fontsize=14, fontweight='bold', pad=15)
    plt.legend(frameon=True, shadow=False, borderpad=1)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('doc_embeddings_pca.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved 'doc_embeddings_pca.png'")    

# -------------------------------------------------------------------
# Main Execution
# -------------------------------------------------------------------
if __name__ == "__main__":
    print("Starting Stretch Task: Embedding Space Explorer...\n")
    
    # 1. Run Word Embeddings Pipeline
    print("Loading GloVe vectors...")
    glove_dict = get_word_vectors("data/glove_50k_50d.txt", GLOVE_WORDS)
    print(f"Loaded {len(glove_dict)} required word vectors.")
    
    print("Generating Word Embeddings Plot...")
    plot_word_embeddings(glove_dict)
    
    # 2. Run Document Embeddings Pipeline
    print("\nLoading BBC News Dataset...")
    df_bbc = pd.read_csv("data/bbc_news.csv")
    
    print("Loading DistilBERT model...")
    bert_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    bert_model = AutoModel.from_pretrained("distilbert-base-uncased")
    bert_model.eval()
    
    print("Generating Document Embeddings Plot...")
    plot_document_embeddings(df_bbc, bert_tokenizer, bert_model)
    
    print("\nDone! Visualizations have been saved to your directory.")