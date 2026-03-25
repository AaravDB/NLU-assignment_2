# NLP Semantic Embeddings & Sequence Generation

This repository contains the implementation of two foundational Natural Language Processing tasks built entirely from scratch using PyTorch: 
1. **Semantic Word Embeddings** (CBOW & Skip-Gram) trained on a custom academic corpus.
2. **Character-Level Sequence Generation** (RNN, BiLSTM, Attention) trained to generate phonetically realistic Indian names.

This project explores the mathematical relationships between model complexity, dataset sparsity, and architectural constraints in neural networks.

---

## 📌 Problem 1: Word2Vec Implementation and Analysis

### Overview
Instead of relying on pre-packaged libraries, Continuous Bag of Words (CBOW) and Skip-gram with Negative Sampling (SGNS) architectures were implemented natively in PyTorch. The models were trained on a custom, domain-specific text corpus scraped from the digital footprint of the Indian Institute of Technology Jodhpur (IITJ).

### Key Features
* **Custom Preprocessing Pipeline:** Handled boilerplate removal, ASCII filtering, NLTK WordNet lemmatization, and domain-specific stopword removal (e.g., removing highly frequent academic noise like "shall" or "btech").
* **Custom Negative Sampling:** Implemented Mikolov’s $3/4$ power heuristic to smooth the unigram distribution and ensure rare words were adequately sampled during SGNS training.
* **Semantic Proximity & Analogies:** Evaluated the geometric space of the embeddings using cosine similarity.
* **Gensim Validation:** Compared custom PyTorch weights against the industry-standard Gensim implementation to validate the mathematical correctness of the custom training loop.
* **Visualization:** Includes t-SNE projections and side-by-side cosine similarity heatmaps to visualize the architectural differences between CBOW (smoothing) and SGNS (distinct relational contrasts).

### Core Insight
The semantic evaluation demonstrated the severe impact of **corpus sparsity**. Because the dataset was small (~277k tokens) and highly localized, both the custom models and the Gensim baseline overfitted to specific academic contexts (e.g., predicting specific course codes rather than broad semantic concepts), proving that distributed representations require massive, diverse datasets to learn generalized English syntax.

---

## 📌 Problem 2: Character-Level Name Generation

### Overview
This section explores autoregressive sequence generation. A synthetic dataset of 1,000 unique Indian names was generated using the `Faker` library (`en_IN` locale) to train the models on specific regional phonetic transitions (vowels and consonants).

### Architectures Implemented
1. **Vanilla RNN:** Standard autoregressive character prediction.
2. **Bidirectional LSTM (BLSTM):** Forward and backward sequence processing.
3. **RNN with Self-Attention:** Augmented recurrent network utilizing alignment scores to build context vectors.

### Evaluation Metrics
Models were evaluated by generating 100 novel samples and calculating:
* **Diversity Rate:** The percentage of unique names within the generated batch.
* **Novelty Rate:** The percentage of generated names that do not exist in the original training set.

### Core Insight
This experiment highlighted a crucial architectural limitation: **scaling model complexity does not always improve performance.** 
* The **Vanilla RNN** achieved 100% Diversity and Novelty, successfully learning realistic phonetic transitions (e.g., "Bhavanya Saha"). 
* The **BLSTM** suffered from context collapse. Because autoregressive generation occurs step-by-step, there is no "future" context for the backward layer to process, causing it to output repetitive loops (e.g., "Ffffffffff"). 
* The **Attention RNN** suffered from attention collapse, over-complicating the short sequences and fixating on padding tokens.

---

## ⚙️ Installation & Requirements

To run this code locally, ensure you have Python 3.8+ installed. 

Install the required dependencies: install torch numpy pandas scikit-learn matplotlib seaborn wordcloud faker gensim nltk