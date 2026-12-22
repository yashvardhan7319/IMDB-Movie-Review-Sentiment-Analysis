<div align="center">

# 🎬 IMDB Movie Review Sentiment Analysis

### End-to-End Deep Learning Sentiment Classification Engine Powered by Recurrent Neural Networks (SimpleRNN) & Streamlit

<p>

**Sequential NLP Pipeline • Dense Word Embeddings • SimpleRNN Architecture • Real-Time Sentiment Inference • Interactive Cinema-Themed Web UI**

</p>

<p>

Classify raw natural language movie reviews into positive or negative sentiment in real time using a 1.31M-parameter Recurrent Neural Network trained on the 50,000-review Stanford IMDB benchmark dataset.

Powered by **TensorFlow**, **Keras**, **SimpleRNN**, **Word Embeddings**, **NumPy**, **Scikit-Learn**, and **Streamlit**.

</p>

<br>

<img src="https://img.shields.io/badge/version-v1.0.0-blue.svg" alt="Version"/>
<img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11"/>
<img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow"/>
<img src="https://img.shields.io/badge/Keras-Deep_Learning-D00000?logo=keras&logoColor=white" alt="Keras"/>
<img src="https://img.shields.io/badge/Model-SimpleRNN_(1.31M_Params)-8A2BE2" alt="SimpleRNN"/>
<img src="https://img.shields.io/badge/Dataset-IMDB_50K-F5C518?logo=imdb&logoColor=black" alt="IMDB 50K"/>
<img src="https://img.shields.io/badge/Streamlit-Web_UI-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit"/>
<img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white" alt="NumPy"/>
<img src="https://img.shields.io/badge/Scikit--Learn-F7931E?logo=scikitlearn&logoColor=white" alt="Scikit-Learn"/>
<img src="https://img.shields.io/badge/TensorBoard-FF6F00?logo=tensorflow&logoColor=white" alt="TensorBoard"/>
<img src="https://img.shields.io/badge/License-GPL_v3-success.svg" alt="License GPL-3.0"/>

<br><br>

<a href="#installation">
  <img src="https://img.shields.io/badge/Get_Started-2563EB?style=for-the-badge" alt="Get Started"/>
</a>
<a href="#core-modules--notebooks">
  <img src="https://img.shields.io/badge/Features-16A34A?style=for-the-badge" alt="Features"/>
</a>
<a href="#architecture">
  <img src="https://img.shields.io/badge/Architecture-EA580C?style=for-the-badge" alt="Architecture"/>
</a>
<a href="#training-telemetry--evaluation">
  <img src="https://img.shields.io/badge/Metrics-0D9488?style=for-the-badge" alt="Metrics"/>
</a>
<a href="#engineering-notes--roadmap">
  <img src="https://img.shields.io/badge/Roadmap-9333EA?style=for-the-badge" alt="Roadmap"/>
</a>

</div>

---

# Application Preview

> **Tip:** To display a live screenshot of the web interface on GitHub, save a capture of the running Streamlit app at `docs/screenshots/app-preview.png` and uncomment the image tag below.

<!--
<p align="center">
  <img src="docs/screenshots/app-preview.png" width="90%" alt="Movie Sentiment AI Streamlit Dashboard"/>
</p>
-->

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                         🎬 IMDB Movie Review Sentiment Analysis              │
│              Enter a movie review to classify it as positive or negative.    │
│                                                                              │
│   Movie Review                                                               │
│  ┌────────────────────────────────────────────────────────────────────────┐  │
│  │ This movie was fantastic! The acting was great and the plot was        │  │
│  │ thrilling.                                                             │  │
│  └────────────────────────────────────────────────────────────────────────┘  │
│                                                                              │
│                                (  Classify  )                                │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐  │
│  │                              😃 Positive                               │  │
│  └────────────────────────────────────────────────────────────────────────┘  │
│   ████████████████████████████████████████████████████░░░░░░░░░░░░░░░░░░░    │
│   Prediction Score: 0.7284651398658752                                       │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

# Feature Highlights

| NLP & Text Processing | Deep Learning Core | Inference Engine | Interactive Web UI |
|-----------------------|--------------------|------------------|--------------------|
| 10,000-Word Vocabulary | 128-D Learned Embeddings | Pre-Trained `.h5` Artifact | Cinema-Themed Dark UI |
| IMDB Word Index Lookup | 128-Unit `SimpleRNN` (ReLU) | Real-Time Sequence Padding | Dynamic Sentiment Badges |
| OOV Token Fallback | Sigmoid Binary Classifier | Continuous `[0, 1]` Scoring | Visual Confidence Meter |
| 500-Token Sequence Normalization | `EarlyStopping` Regularization | Reverse Integer Decoding | One-Click Classification |
| One-Hot & Embedding Lab | `1,313,025` Trainable Params | Standalone CLI/Notebook API | Responsive Centered Layout |

---

# Why Movie Sentiment AI?

<div align="center">

| Sequential Context | Learned Representations | Real-Time Serving |
|--------------------|-------------------------|-------------------|
| Models word order and temporal transitions across 500-token sequences | Projects discrete words into dense 128-dimensional semantic vectors | Instant browser-based predictions powered by Streamlit |

| Overfitting Protection | Transparent Inspection | Modular Research Labs |
|------------------------|------------------------|-----------------------|
| Automated `EarlyStopping` with best-checkpoint weight restoration | Full weight-tensor inspection and integer-to-text sequence decoding | Dedicated notebooks for embeddings, training, and standalone inference |

</div>

---

# What Can This Project Do?

- Ingest and preprocess the **50,000-review Stanford IMDB Movie Review dataset**
- Map raw unstructured English reviews to integer token sequences using Keras's official IMDB vocabulary index
- Normalize variable-length reviews to uniform **500-token** tensors via sequence truncation and zero-padding
- Project sparse word indices into dense **128-dimensional continuous vector embeddings**
- Capture sequential word dependencies through a **128-unit Recurrent Neural Network (`SimpleRNN`)** with `ReLU` activation
- Output calibrated binary sentiment probabilities (`0.0` = strongly negative, `1.0` = strongly positive) via a `Sigmoid` output head
- Prevent overfitting automatically using validation-loss monitoring and best-weight restoration
- Export a portable, self-contained **HDF5 (`simple_rnn_imdb.h5`)** trained model artifact
- Decode integer-encoded dataset samples back into human-readable English text for interpretability
- Serve real-time predictions through a custom CSS-styled **Streamlit web application (`app.py`)**

---

# Table of Contents

- [About the Project](#about-the-project)
- [Problem Statement](#problem-statement)
- [Solution Overview](#solution-overview)
- [Project Vision](#project-vision)
- [Why Deep Learning RNN for Sentiment Analysis?](#why-deep-learning-rnn-for-sentiment-analysis)
- [Industry & Enterprise Use Cases](#industry--enterprise-use-cases)
- [Core Capabilities](#core-capabilities)
- [Key Highlights](#key-highlights)
- [Project Goals](#project-goals)
- [Target Users](#target-users)
- [Architecture](#architecture)
- [High-Level System Architecture](#high-level-system-architecture)
- [Neural Network Topology & Mathematical Formulation](#neural-network-topology--mathematical-formulation)
- [End-to-End Application & ML Workflows](#end-to-end-application--ml-workflows)
- [Training Telemetry & Evaluation](#training-telemetry--evaluation)
- [Core Modules & Notebooks](#core-modules--notebooks)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Engineering Notes & Roadmap](#engineering-notes--roadmap)
- [Contributing](#contributing)
- [License](#license)

---

# About the Project

**IMDB Movie Review Sentiment Analysis** is an end-to-end Natural Language Processing (NLP) and Deep Learning project that builds, trains, evaluates, serializes, and deploys a **Recurrent Neural Network (`SimpleRNN`)** for binary sentiment classification on movie reviews.

Rather than relying on brittle keyword dictionaries or order-agnostic Bag-of-Words heuristics, the system learns dense **128-dimensional semantic word representations** jointly with recurrent hidden-state transitions across up to **500 tokens per review**. The repository pairs modular research notebooks—covering foundational word embedding mechanics (`embedding.ipynb`), full dataset training (`DL.ipynb`), and weight/prediction inspection (`prediction.ipynb`)—with an interactive, cinema-themed **Streamlit web application (`app.py`)** backed by the pre-trained model artifact (`simple_rnn_imdb.h5`).

---

# Problem Statement

Unstructured audience reviews contain nuanced sentiment expressed through variable-length prose, qualifiers, contrast clauses, and contextual phrasing.

Traditional text classification pipelines struggle with:

- **High-dimensional sparsity** in one-hot and TF-IDF representations across tens of thousands of unique words
- **Loss of word order** in Bag-of-Words models (where *"not good, actually terrible"* and *"not terrible, actually good"* share identical unigram counts)
- **Variable review lengths** ranging from single-line reactions to multi-paragraph critiques
- **Out-of-vocabulary (OOV) expressions** encountered during live user input
- **Overfitting on training corpora** when optimizing million-parameter neural networks on text benchmarks
- **Deployment friction** between experimental Jupyter notebooks and end-user interactive interfaces

---

# Solution Overview

This repository implements a complete, reproducible deep learning pipeline from raw text representation to interactive web deployment:

- **Foundational Embedding Prototyping (`embedding.ipynb`)** – Demonstrates vocabulary hashing (`one_hot`), fixed-length sequence padding, and dense vector lookup via Keras `Embedding` layers.
- **50K-Review Corpus Training (`DL.ipynb`)** – Trains a 3-layer `Sequential` neural architecture (`Embedding` → `SimpleRNN` → `Dense`) on 25,000 labeled IMDB training reviews with an 80/20 train/validation split and `EarlyStopping` regularization.
- **Portable Model Serialization (`simple_rnn_imdb.h5`)** – Packages the trained `1,313,025`-parameter network topology, learned weights, and Adam optimizer state into a standalone HDF5 model artifact.
- **Standalone Verification & Weight Inspection (`prediction.ipynb`)** – Validates model loading, inspects learned layer matrices, decodes integer sequences, and benchmarks inference scoring on custom prose.
- **Interactive Web Serving (`app.py`)** – Wraps tokenization, sequence padding, neural forward pass, sentiment thresholding, and confidence visualization into a styled Streamlit web app.

---

# Project Vision

The goal of this project is to bridge **foundational deep learning theory** and **practical NLP application delivery** in a clean, transparent codebase:

- Illustrate how sparse discrete tokens become dense semantic vectors inside neural architectures
- Demonstrate recurrent hidden-state sequence modeling without black-box wrappers
- Maintain 100% reproducibility from raw dataset download to serialized model weights
- Deliver an intuitive, zero-configuration web interface for instant human testing and demonstration
- Serve as an extensible baseline for benchmarking advanced sequence architectures (`LSTM`, `GRU`, `BiLSTM`, and `Transformer` encoders)

---

# Why Deep Learning RNN for Sentiment Analysis?

### Traditional Lexicon / Bag-of-Words Workflow

```text
Raw Movie Review
       ↓
Manual Stopword & Rule Filtering
       ↓
Sparse Bag-of-Words / TF-IDF Matrix (Order Lost)
       ↓
Hand-Tuned Linear Classifier
       ↓
Fragile Keyword-Driven Prediction
```

---

### SimpleRNN Deep Learning Workflow

```text
Raw Movie Review
       ↓
IMDB Vocabulary Index Mapping + OOV Handling
       ↓
Sequence Normalization (500-Token Pre-Padding)
       ↓
128-D Learned Word Embedding Projection
       ↓
128-Unit SimpleRNN Sequential Hidden State Processing
       ↓
Sigmoid Probability Score + Calibrated Sentiment Verdict
```

---

## What Makes This Approach Different?

| Traditional NLP Approaches | SimpleRNN Sentiment Engine |
|----------------------------|----------------------------|
| Sparse high-dimensional vectors (`10,000+` dims per token) | Dense `128`-dimensional learned semantic embeddings |
| Ignores sequential word order | Processes tokens sequentially step-by-step ($t = 1 \dots 500$) |
| Manual feature engineering and sentiment lexicons | End-to-end backpropagation from raw token IDs to sentiment |
| Separate feature extractor and classifier | Unified `Sequential` neural graph (`1.31M` parameters) |
| Notebook-only experimentation | Packaged `.h5` artifact + interactive Streamlit UI |

---

# Industry & Enterprise Use Cases

### Streaming & OTT Platforms
- Automated audience reception scoring for new movie and series releases
- Real-time viewer feedback aggregation across regional catalogs

---

### Film Studios & Box Office Analytics
- Early trailer and premiere reaction tracking
- Post-release audience polarity monitoring across critic and fan reviews

---

### Review Aggregators & Media Portals
- Automated positive/negative badge tagging on user-submitted reviews
- Filtering polarized vs. consensus audience commentary

---

### Recommendation Systems
- Sentiment-weighted collaborative filtering features
- Enriching user-item interaction graphs with review polarity scores

---

### NLP Education & Deep Learning Research
- Teaching word embeddings, sequence padding, and recurrent weight mechanics
- Baseline benchmarking before introducing gated recurrent (`LSTM`/`GRU`) or attention architectures

---

# Core Capabilities

| Capability | Description |
|------------|-------------|
| Corpus Ingestion | Automated loading of the 50,000-review IMDB dataset capped at top `10,000` frequent words |
| Sequence Decoding | Bi-directional mapping between integer token IDs and English words with reserved-index offsetting |
| Sequence Padding | Uniform `500`-token tensor formatting using Keras `pad_sequences` |
| Semantic Embeddings | Trainable `10,000 × 128` embedding matrix (`1,280,000` parameters) |
| Recurrent Modeling | `128`-unit `SimpleRNN` layer with `ReLU` activation (`32,896` parameters) |
| Binary Classification | `Dense(1, activation='sigmoid')` head producing calibrated sentiment probabilities |
| Regularized Training | `EarlyStopping` monitoring `val_loss` (`patience=5`, `restore_best_weights=True`) |
| Model Persistence | Full HDF5 model export (`simple_rnn_imdb.h5`) for zero-retraining inference |
| Interactive Web UI | Custom-styled Streamlit interface with dynamic color cards, emojis, and confidence progress bar |

---

# Key Highlights

- **1,313,025 trainable parameters** across a clean 3-layer Keras `Sequential` graph
- Trained on **25,000 labeled movie reviews** (`20,000` train / `5,000` validation) with a **25,000-review** test benchmark corpus
- Reaches **95.96% training accuracy** and up to **80.42% validation accuracy** (`0.4865` minimum validation loss)
- Self-contained **15.8 MB** pre-trained `simple_rnn_imdb.h5` artifact included out of the box
- Custom cinema-inspired dark gradient UI (`#0f0c29` → `#302b63` → `#24243e`) with gold (`#ffd700`) accents
- Dedicated conceptual lab (`embedding.ipynb`) isolating `one_hot` encoding and `Embedding` layer mechanics
- Zero external API keys, database servers, or paid cloud credentials required

---

# Project Goals

- Build a clean, end-to-end sequential NLP classifier using TensorFlow/Keras
- Demonstrate text-to-tensor preprocessing compatible between training time and live user input
- Prevent neural overfitting on medium-scale text corpora via validation-driven early stopping
- Provide transparent access to model weights, summaries, and intermediate representations
- Expose the trained deep learning model through an accessible browser interface

---

# Target Users

- **Machine Learning & NLP Engineers** building sequence classification baselines
- **Data Science Students & Researchers** studying Recurrent Neural Networks and Word Embeddings
- **Python Developers** integrating Keras `.h5` models into Streamlit web applications
- **Educators & Technical Mentors** demonstrating end-to-end deep learning workflows

---

# Architecture

The system follows a clean **two-phase ML architecture** separating **offline neural training & experimentation** (Jupyter Notebooks) from **online low-latency web inference** (Streamlit + serialized HDF5 model).

Core architectural principles:

- **Training-Serving Parity** – The exact IMDB word index offset (`+3`) and `500`-token padding length used during `DL.ipynb` training are mirrored inside `prediction.ipynb` and `app.py`.
- **Dense Distributed Representations** – Words are learned as continuous `128`-dimensional vectors rather than sparse indicator columns.
- **Artifact Decoupling** – `app.py` depends strictly on the serialized `simple_rnn_imdb.h5` artifact and vocabulary dictionary, requiring zero training data at runtime.
- **Zero-Infrastructure Simplicity** – Runs locally or on Streamlit Community Cloud in a single Python process.

---

# High-Level System Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Training & Research (Jupyter)"]
        Corpus[("IMDB Dataset (50,000 Reviews)")]
        EmbLab["embedding.ipynb (One-Hot & Embedding Lab)"]
        TrainNB["DL.ipynb (Training Pipeline)"]
        PredNB["prediction.ipynb (Inference & Weight Audit)"]
    end

    subgraph Artifact["Model Persistence"]
        H5[("simple_rnn_imdb.h5 (1.31M Params)")]
        Vocab[("Keras IMDB Word Index")]
    end

    subgraph Online["Online Serving (app.py)"]
        User(["End User"])
        UI["Streamlit Cinema UI"]
        Pre["preprocess_text() (Lower + Split + Offset + Pad 500)"]
        Infer["Keras Model Forward Pass"]
        Post["Sentiment Threshold (> 0.5) & Confidence Bar"]
    end

    Corpus --> TrainNB
    TrainNB -->|"model.save()"| H5
    H5 --> PredNB
    Vocab --> PredNB

    User -->|"Raw Movie Review"| UI
    UI --> Pre
    Vocab --> Pre
    Pre -->|"(1, 500) Int32 Tensor"| Infer
    H5 -->|"load_model()"| Infer
    Infer -->|"Sigmoid Score [0, 1]"| Post
    Post -->|"😃 Positive / 😞 Negative"| UI
```

---

# Component Architecture

| Layer | File / Module | Responsibility |
|-------|---------------|----------------|
| Presentation Layer | `app.py` (Streamlit + Custom CSS) | User text capture, dark cinema styling, dynamic result cards, progress bar |
| Preprocessing Layer | `preprocess_text()` / `decode_review()` | Lowercasing, whitespace tokenization, `+3` index offset, `maxlen=500` pre-padding |
| Representation Layer | Keras `Embedding(10000, 128)` | Maps `(batch, 500)` token IDs to `(batch, 500, 128)` dense semantic tensors |
| Sequential Layer | Keras `SimpleRNN(128, activation='relu')` | Iterates across `500` time steps to produce a `(batch, 128)` context vector |
| Classification Layer | Keras `Dense(1, activation='sigmoid')` | Maps final recurrent state to scalar positive-sentiment probability $\hat{y} \in (0, 1)$ |
| Persistence Layer | `simple_rnn_imdb.h5` | Stores compiled Keras model topology, trained float32 weights, and Adam state |
| Experimentation Layer | `DL.ipynb`, `embedding.ipynb`, `prediction.ipynb` | Concept prototyping, model training, callback monitoring, and weight inspection |

---

# Layered Architecture

```mermaid
flowchart TD
    Presentation["Presentation Layer: Streamlit Web App (app.py) & Custom CSS3"]
    Preprocessing["Text Preprocessing Layer: Tokenization, IMDB Word Index (+3 Offset), Pre-Padding (500)"]
    EmbeddingLayer["Representation Layer: Trainable Embedding Matrix (10,000 x 128)"]
    RecurrentLayer["Sequence Modeling Layer: SimpleRNN (128 Hidden Units, ReLU)"]
    OutputLayer["Classification Head: Dense (1 Unit, Sigmoid Activation)"]
    StorageLayer["Artifact & Data Layer: simple_rnn_imdb.h5 & tensorflow.keras.datasets.imdb"]

    Presentation --> Preprocessing
    Preprocessing --> EmbeddingLayer
    EmbeddingLayer --> RecurrentLayer
    RecurrentLayer --> OutputLayer
    StorageLayer --> EmbeddingLayer
```

---

# Neural Network Topology & Mathematical Formulation

## Exact Model Summary (`simple_rnn_imdb.h5`)

Verified directly from `DL.ipynb` and `prediction.ipynb`:

| Layer (Type) | Configuration | Output Shape | Parameters | Parameter Derivation |
|--------------|---------------|--------------|------------|----------------------|
| `embedding` (`Embedding`) | `input_dim=10000`, `output_dim=128`, `input_shape=(500,)` | `(None, 500, 128)` | **1,280,000** | $10{,}000 \times 128$ |
| `simple_rnn` (`SimpleRNN`) | `units=128`, `activation='relu'` | `(None, 128)` | **32,896** | $(128 \times 128) + (128 \times 128) + 128$ |
| `dense` (`Dense`) | `units=1`, `activation='sigmoid'` | `(None, 1)` | **129** | $(128 \times 1) + 1$ |
| **Total** | **Sequential (`adam`, `binary_crossentropy`)** | **`(None, 1)`** | **1,313,025** | **5.01 MB trainable float32 weights** |

> **Note:** When loaded from `simple_rnn_imdb.h5` in `prediction.ipynb`, Keras reports `1,313,025` trainable parameters (`0` non-trainable) plus `2` serialized Adam optimizer parameters (`1,313,027` total).

---

## Learned Weight Tensors (`model.get_weights()`)

| Tensor Index | Layer | Weight Role | Shape | Dtype |
|--------------|-------|-------------|-------|-------|
| `weights[0]` | `Embedding` | Vocabulary Embedding Matrix $E$ | `(10000, 128)` | `float32` |
| `weights[1]` | `SimpleRNN` | Input-to-Hidden Kernel $W_{xh}$ | `(128, 128)` | `float32` |
| `weights[2]` | `SimpleRNN` | Hidden-to-Hidden Recurrent Kernel $W_{hh}$ | `(128, 128)` | `float32` |
| `weights[3]` | `SimpleRNN` | Recurrent Bias Vector $b_h$ | `(128,)` | `float32` |
| `weights[4]` | `Dense` | Output Projection Weights $w_y$ | `(128, 1)` | `float32` |
| `weights[5]` | `Dense` | Output Scalar Bias $b_y$ | `(1,)` | `float32` |

---

## Mathematical Formulation

Given a padded input token sequence $x = (x_1, x_2, \dots, x_T)$ of length $T = 500$ where each token index $x_t \in \{0, 1, \dots, 9999\}$:

1. **Embedding Projection**: Each discrete token $x_t$ looks up row $x_t$ in $E \in \mathbb{R}^{10000 \times 128}$:

$$e_t = E[x_t] \in \mathbb{R}^{128}$$

2. **Recurrent Hidden-State Transition (`SimpleRNN` with ReLU)**: Starting from $h_0 = \mathbf{0} \in \mathbb{R}^{128}$, for time steps $t = 1, \dots, 500$:

$$h_t = \text{ReLU}(W_{xh}^\top e_t + W_{hh}^\top h_{t-1} + b_h), \quad \text{where } \text{ReLU}(z) = \max(0, z)$$

3. **Sigmoid Binary Classification Head**: Using the final sequence summary state $h_{500} \in \mathbb{R}^{128}$:

$$\hat{y} = \sigma(w_y^\top h_{500} + b_y) = \frac{1}{1 + \exp(-(w_y^\top h_{500} + b_y))} \in (0, 1)$$

4. **Decision Rule & Binary Cross-Entropy Objective**:

$$\text{Sentiment} = \begin{cases} \text{Positive} & \text{if } \hat{y} > 0.5 \\ \text{Negative} & \text{if } \hat{y} \le 0.5 \end{cases}$$

$$\mathcal{L}_{\text{BCE}}(y, \hat{y}) = -\frac{1}{N} \sum_{i=1}^{N} \Big[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \Big]$$

---

# End-to-End Application & ML Workflows

## Overall ML Lifecycle

```mermaid
flowchart LR
    Dataset[("IMDB 50K Dataset")] --> Load["Load Top 10K Vocab"]
    Load --> Pad["Pre-Pad Sequences (maxlen=500)"]
    Pad --> Build["Build Sequential RNN (1.31M Params)"]
    Build --> Train["Train with Adam & EarlyStopping"]
    Train --> Export["Export simple_rnn_imdb.h5"]
    Export --> Verify["Audit in prediction.ipynb"]
    Export --> Serve["Deploy in Streamlit (app.py)"]
```

---

## Dataset Ingestion & Partitioning Pipeline

```mermaid
flowchart TD
    IMDB[("Stanford IMDB Corpus (50,000 Labeled Reviews)")]
    IMDB -->|"imdb.load_data(num_words=10000)"| TrainSplit["X_train, y_train (25,000 Reviews)"]
    IMDB -->|"imdb.load_data(num_words=10000)"| TestSplit["X_test, y_test (25,000 Reviews)"]
    TrainSplit -->|"validation_split = 0.2"| FitTrain["Active Training Set (20,000 Reviews / 625 Batches)"]
    TrainSplit -->|"validation_split = 0.2"| FitVal["Validation Monitor Set (5,000 Reviews)"]
    FitTrain --> ModelFit["model.fit(batch_size=32, epochs=10)"]
    FitVal --> EarlyStop["EarlyStopping (monitor='val_loss', patience=5)"]
    EarlyStop --> ModelFit
```

---

## Text Preprocessing & Reserved-Index Offset Pipeline

Keras's IMDB dataset reserves indices `0` through `3` for structural sequence tokens:
- `0` → `<PAD>` (Zero-padding token)
- `1` → `<START>` (Sequence start marker)
- `2` → `<UNK>` (Out-of-vocabulary / unknown word)
- `3` → `<UNUSED>`

Consequently, raw words looked up in `imdb.get_word_index()` are shifted by **`+3`** during encoding and **`-3`** during decoding:

```mermaid
flowchart LR
    Raw["Raw Input String"] --> Lower["text.lower().split()"]
    Lower --> Lookup["word_index.get(word, 2) + 3"]
    Lookup --> PadSeq["sequence.pad_sequences(maxlen=500, padding='pre')"]
    PadSeq --> Tensor["Tensor Shape (1, 500)"]
```

---

## Word Embedding Foundation Pipeline (`embedding.ipynb`)

```mermaid
flowchart LR
    Sentences["7 Sample Sentences"] --> OneHot["one_hot(words, voc_size=10000)"]
    OneHot --> PostPad["pad_sequences(maxlen=15, padding='post')"]
    PostPad --> EmbModel["Embedding(input_dim=10000, output_dim=10)"]
    EmbModel --> DenseVec["Dense Feature Tensor (1, 15, 10)"]
```

---

## Real-Time Streamlit Inference Lifecycle (`app.py`)

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI (app.py)
    participant Pre as preprocess_text()
    participant Vocab as IMDB Word Index
    participant Model as simple_rnn_imdb.h5

    User->>UI: Paste movie review & click "Classify"
    UI->>Pre: Pass user_input string
    Pre->>Vocab: Lookup lowercase tokens (default=2) + 3
    Vocab-->>Pre: Integer token list
    Pre->>Pre: pad_sequences([encoded], maxlen=500)
    Pre-->>UI: Padded NumPy array (1, 500)
    UI->>Model: model.predict(preprocessed_input)
    Model-->>UI: Sigmoid probability score [[score]]
    UI->>UI: Apply threshold (score > 0.5 ? Positive : Negative)
    UI-->>User: Render 😃/😞 card + progress bar + exact score
```

---

## Processing Stages Summary

| Stage | Operation | Input | Output |
|-------|-----------|-------|--------|
| 1. Tokenization | `.lower().split()` | Raw review text | List of lowercase word tokens |
| 2. Encoding | `word_index.get(w, 2) + 3` | Word tokens | Integer ID sequence |
| 3. Normalization | `sequence.pad_sequences(..., maxlen=500)` | Variable-length ID list | `(1, 500)` `int32` array |
| 4. Embedding | `Embedding(10000, 128)` | `(1, 500)` | `(1, 500, 128)` `float32` tensor |
| 5. Recurrence | `SimpleRNN(128, activation='relu')` | `(1, 500, 128)` | `(1, 128)` `float32` context vector |
| 6. Scoring | `Dense(1, activation='sigmoid')` | `(1, 128)` | Scalar probability $\hat{y} \in (0, 1)$ |
| 7. Rendering | Streamlit UI + CSS result banner | Scalar probability | Sentiment label, emoji, progress bar |

---

# Training Telemetry & Evaluation

## Hyperparameter Configuration

| Hyperparameter | Value | Purpose |
|----------------|-------|---------|
| `max_features` | `10,000` | Retains top 10,000 most frequent words in IMDB corpus |
| `max_len` | `500` | Fixed sequence length for pre-padding and pre-truncation |
| `embedding_dim` | `128` | Dimensionality of learned dense word vectors |
| `rnn_units` | `128` | Hidden state size of `SimpleRNN` layer |
| `rnn_activation` | `'relu'` | Non-linear recurrent activation function |
| `output_activation` | `'sigmoid'` | Binary probability squashing function |
| `optimizer` | `'adam'` | Adaptive Moment Estimation gradient optimizer |
| `loss` | `'binary_crossentropy'` | Log-loss objective for binary targets |
| `batch_size` | `32` | `625` gradient updates per epoch (`20,000 / 32`) |
| `epochs` (max) | `10` | Upper bound controlled by `EarlyStopping` |
| `validation_split` | `0.20` | `20,000` training samples / `5,000` validation samples |
| `EarlyStopping` | `monitor='val_loss'`, `patience=5`, `restore_best_weights=True` | Halts training on validation plateau & restores optimal weights |

---

## Epoch-by-Epoch Training Log (`DL.ipynb`)

| Epoch | Time / Step | Train Accuracy | Train Loss | Validation Accuracy | Validation Loss | Checkpoint Note |
|-------|-------------|----------------|------------|---------------------|-----------------|-----------------|
| **Epoch 1/10** | `28s` (`44ms/step`) | `64.23%` | `840300160.0000` | `67.74%` | `0.5895` | Initial ReLU gradient spike, rapid recovery |
| **Epoch 2/10** | `27s` (`44ms/step`) | `73.27%` | `1.9100` | `69.20%` | `0.5710` | Loss stabilizes |
| **Epoch 3/10** | `28s` (`45ms/step`) | `79.77%` | `0.4280` | `75.76%` | `0.4953` | Strong generalization jump (`+6.56%` val acc) |
| **Epoch 4/10** | `29s` (`47ms/step`) | `87.09%` | `0.3220` | **`78.80%`** | **`0.4865`** | **Best `val_loss` (weights restored here)** |
| **Epoch 5/10** | `28s` (`45ms/step`) | `90.12%` | `0.5815` | `79.28%` | `0.5094` | Patience counter: `1/5` |
| **Epoch 6/10** | `28s` (`44ms/step`) | `92.68%` | `0.2141` | `79.72%` | `0.5307` | Patience counter: `2/5` |
| **Epoch 7/10** | `28s` (`45ms/step`) | `93.98%` | `0.1758` | `78.94%` | `0.5440` | Patience counter: `3/5` |
| **Epoch 8/10** | `28s` (`45ms/step`) | `94.92%` | `0.1492` | **`80.42%`** | `0.6607` | Peak `val_accuracy` (`80.42%`); Patience: `4/5` |
| **Epoch 9/10** | `28s` (`44ms/step`) | **`95.96%`** | **`0.1247`** | `78.58%` | `0.6064` | Patience `5/5` reached → `EarlyStopping` triggered |

### Training Dynamics Analysis

1. **Unbounded ReLU Recurrence Spike (Epoch 1)**: Because `SimpleRNN` multiplies the recurrent kernel $W_{hh}$ repeatedly across `500` time steps with an unbounded `ReLU` activation, an early batch experienced transient exploding activations (`loss: 8.40e8`), which Adam quickly damped by Epoch 2 (`loss: 1.9100`) and Epoch 3 (`loss: 0.4280`).
2. **Optimal Generalization Sweet Spot (Epoch 4)**: Validation loss reached its global minimum of **`0.4865`** (`78.80%` validation accuracy) at Epoch 4 before training accuracy climbed above `90%` and validation cross-entropy began diverging due to memorization.
3. **Automatic Checkpoint Restoration**: At the end of Epoch 9 (`patience=5` epochs without beating `0.4865`), `EarlyStopping(restore_best_weights=True)` automatically rolled the model parameters back to **Epoch 4** prior to saving `simple_rnn_imdb.h5`.

---

## Verified Inference Benchmark (`prediction.ipynb`)

```text
Review:           "This movie was fantastic! The acting was great and the plot was thrilling."
Sentiment:        Positive
Prediction Score: 0.7284651398658752
Latency:          ~450ms (single-sample CPU eager execution)
```

---

# Core Modules & Notebooks

## 1. Interactive Streamlit Web App (`app.py`)

### Overview
`app.py` is the user-facing inference application titled **"Movie Sentiment AI"**. It loads the pre-trained `simple_rnn_imdb.h5` artifact and Keras's IMDB word dictionary, presenting a centered cinema-themed interface for real-time review classification.

### Key UI & Functional Features
- **Custom Cinema CSS Theme** – Deep indigo-violet linear gradient (`#0f0c29` → `#302b63` → `#24243e`) paired with gold (`#ffd700`) headers, borders, and pill buttons with hover scaling (`transform: scale(1.05)`).
- **Dynamic Polarity Result Cards** – Displays emerald green (`#2ecc71`) `😃 Positive` banners for `score > 0.5` and crimson (`#e74c3c`) `😞 Negative` banners for `score <= 0.5`.
- **Confidence Visualization** – Renders a native Streamlit progress meter (`st.progress(float(score))`) alongside the exact floating-point sigmoid output.

```mermaid
flowchart LR
    Input["st.text_area (Movie Review)"] --> Button["st.button ('Classify')"]
    Button --> Preprocess["preprocess_text()"]
    Preprocess --> Predict["model.predict()"]
    Predict --> Branch{"score > 0.5?"}
    Branch -->|"Yes"| Pos["😃 Positive Card (.positive) + st.progress"]
    Branch -->|"No"| Neg["😞 Negative Card (.negative) + st.progress"]
```

---

## 2. SimpleRNN Training Pipeline (`DL.ipynb`)

### Overview
`DL.ipynb` orchestrates dataset acquisition, exploratory review decoding, sequence padding, `Sequential` model construction, `EarlyStopping` callback configuration, 9-epoch training execution, and `.h5` serialization.

```mermaid
flowchart LR
    Load["imdb.load_data(10000)"] --> Decode["Inspect & Decode Sample Review"]
    Decode --> Pad["pad_sequences(maxlen=500)"]
    Pad --> Compile["Sequential: Embedding -> SimpleRNN -> Dense"]
    Compile --> Fit["model.fit(epochs=10, val_split=0.2, EarlyStopping)"]
    Fit --> Save["model.save('simple_rnn_imdb.h5')"]
```

---

## 3. Word Embedding Representation Lab (`embedding.ipynb`)

### Overview
`embedding.ipynb` isolates the foundational NLP concept of transforming raw text sentences into fixed-length dense embedding tensors before introducing recurrent layers:
- Encodes 7 short English sentences via `tensorflow.keras.preprocessing.text.one_hot` (`voc_size = 10000`)
- Applies post-padding (`maxlen = 15`, `padding = 'post'`)
- Instantiates `Sequential([Embedding(input_dim=10000, output_dim=10, input_length=15)])` compiled with `adam` and `mse` to inspect `(1, 15, 10)` continuous word vectors.

---

## 4. Standalone Inference & Weight Inspector (`prediction.ipynb`)

### Overview
`prediction.ipynb` validates the exported `simple_rnn_imdb.h5` artifact independently of the web UI:
- Verifies compiled architecture via `model.summary()`
- Extracts raw float32 NumPy weight matrices via `model.get_weights()`
- Encapsulates `decode_review()`, `preprocess_text()`, and `predict_sentiment(review)` returning `(sentiment, score)` tuples for programmatic testing.

---

# Technology Stack

## Deep Learning & NLP Stack

| Technology | Purpose |
|------------|---------|
| **TensorFlow 2.x** | Core tensor computation, automatic differentiation, and runtime execution |
| **Keras (`tensorflow.keras`)** | `Sequential` model API, `Embedding`, `SimpleRNN`, `Dense`, `EarlyStopping`, and IMDB dataset utilities |
| **SciKeras** | Scikit-Learn compatible wrapper interface for Keras estimators |
| **TensorBoard** | Training telemetry and computation graph visualization |

---

## Data Science & Scientific Computing Stack

| Technology | Purpose |
|------------|---------|
| **NumPy** | Multi-dimensional array manipulation and padded tensor formatting |
| **Pandas** | Tabular data inspection and structured metric handling |
| **Scikit-Learn** | Machine learning utilities and evaluation ecosystem |
| **Matplotlib** | Plotting loss/accuracy curves and exploratory data visualizations |

---

## Web Application & Interactive Research Stack

| Technology | Purpose |
|------------|---------|
| **Streamlit** | Reactive Python web server and interactive ML frontend (`app.py`) |
| **HTML5 / Custom CSS3** | Custom gradient theming, styled inputs, animated buttons, and polarity cards |
| **Jupyter Notebook (`.ipynb`)** | Interactive research environment (Python `3.11.0` IPython kernel) |
| **HDF5 (`.h5`)** | Hierarchical Data Format for serialized neural network weights and topology |

---

## Complete Technology Overview

```text
Deep Learning & NLP
│
├── TensorFlow 2.x
├── Keras (Sequential, Embedding, SimpleRNN, Dense, EarlyStopping)
├── SciKeras
└── TensorBoard

Data & Scientific Computing
│
├── NumPy
├── Pandas
├── Scikit-Learn
└── Matplotlib

Serving & Experimentation
│
├── Streamlit (app.py)
├── Custom HTML5 / CSS3 Cinema Theme
├── Jupyter Notebooks (DL.ipynb, embedding.ipynb, prediction.ipynb)
└── HDF5 Serialized Model (simple_rnn_imdb.h5)
```

---

# Project Structure

```text
IMDB-Movie-Review-Sentiment-Analysis/
│
├── app.py                   # Interactive Streamlit web application ("Movie Sentiment AI")
├── DL.ipynb                 # End-to-end SimpleRNN training, EarlyStopping & model export notebook
├── embedding.ipynb          # Foundational One-Hot encoding & Keras Embedding layer lab notebook
├── prediction.ipynb         # Pre-trained model loader, weight inspector & inference sandbox notebook
├── simple_rnn_imdb.h5       # Pre-trained 1.31M-parameter Keras SimpleRNN model artifact (~15.8 MB)
├── requirements.txt         # Python package dependencies
├── .gitignore               # Python, Jupyter, virtual environment & OS ignore rules
├── LICENSE                  # GNU General Public License v3.0 (GPL-3.0)
└── README.md                # Project documentation
```

---

# File Responsibilities

| File | Size | Responsibility |
|------|------|----------------|
| `app.py` | `3.3 KB` | Streamlit web UI, custom CSS theme, `preprocess_text()`, real-time sentiment classification |
| `DL.ipynb` | `59.2 KB` | IMDB dataset loading, review decoding, `500`-token padding, `SimpleRNN` training & `.h5` export |
| `prediction.ipynb` | `21.1 KB` | Model summary audit, `model.get_weights()` inspection, `predict_sentiment()` testing |
| `embedding.ipynb` | `11.5 KB` | `one_hot` hashing (`voc_size=10000`), post-padding (`maxlen=15`), `10`-D `Embedding` demo |
| `simple_rnn_imdb.h5` | `15.8 MB` | Serialized Keras `Sequential` architecture, trained `float32` weights, and optimizer state |
| `requirements.txt` | `87 B` | Declarative dependency list (`tensorflow`, `streamlit`, `numpy`, `pandas`, `scikit-learn`, etc.) |
| `LICENSE` | `35.1 KB` | Full GNU General Public License v3.0 legal text |

---

# Prerequisites

Ensure the following tools are installed on your machine:

- **Python** `3.9` – `3.11` (developed and tested on **Python `3.11.0`**)
- **pip** (Python package installer)
- **Git**

Verify your local setup:

```bash
python --version
pip --version
git --version
```

> **Note:** On the first run of `app.py`, `DL.ipynb`, or `prediction.ipynb`, Keras will automatically download `imdb_word_index.json` (~1.6 MB) and/or `imdb.npz` (~17.5 MB) into `~/.keras/datasets/`, requiring a one-time internet connection.

---

# Installation

1. **Clone the repository**

```bash
git clone https://github.com/yashvardhan7319/IMDB-Movie-Review-Sentiment-Analysis.git
cd IMDB-Movie-Review-Sentiment-Analysis
```

2. **Create and activate a virtual environment**

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

---

# Quick Start

## Option 1: Launch the Interactive Streamlit Web App

Because the pre-trained `simple_rnn_imdb.h5` model artifact is already bundled in the repository, you can launch the web app immediately without retraining:

```bash
streamlit run app.py
```

Open your browser at:

```text
http://localhost:8501
```

Paste any movie review into the text area and click **Classify** to view the sentiment verdict, confidence progress bar, and sigmoid score.

---

## Option 2: Run Programmatic Inference in Python

```python
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model

word_index = imdb.get_word_index()
model = load_model("simple_rnn_imdb.h5")

def predict_sentiment(review: str) -> tuple[str, float]:
    words = review.lower().split()
    encoded = [int(word_index.get(w, 2)) + 3 for w in words]
    # Clamp indices to the 10,000-word vocabulary used by Embedding(input_dim=10000)
    encoded = [idx if idx < 10000 else 2 for idx in encoded]
    padded = sequence.pad_sequences([encoded], maxlen=500)
    score = float(model.predict(padded, verbose=0)[0][0])
    sentiment = "Positive" if score > 0.5 else "Negative"
    return sentiment, score

label, confidence = predict_sentiment(
    "This movie was fantastic! The acting was great and the plot was thrilling."
)
print(f"Sentiment: {label} (Score: {confidence:.4f})")
```

---

## Option 3: Explore & Retrain via Jupyter Notebooks

```bash
jupyter notebook
```

Recommended execution order:
1. **`embedding.ipynb`** – Understand `one_hot` representation and Keras `Embedding` output shapes.
2. **`DL.ipynb`** – Retrain the `SimpleRNN` model from scratch on the 50,000-review IMDB dataset and regenerate `simple_rnn_imdb.h5`.
3. **`prediction.ipynb`** – Inspect `model.summary()`, `model.get_weights()`, and test custom review strings.

---

# Development & Experimentation Workflow

```mermaid
flowchart LR
    Clone["Clone Repo"] --> Venv["Create Python venv"]
    Venv --> Install["pip install -r requirements.txt"]
    Install --> Notebooks["Explore Notebooks (embedding -> DL -> prediction)"]
    Install --> WebApp["streamlit run app.py (localhost:8501)"]
```

---

# Engineering Notes & Roadmap

## Current Implementation Notes (Production Hardening Opportunities)

1. **Vocabulary Ceiling Clamping (`max_features = 10000`)**: `imdb.get_word_index()` returns all ~88,584 words in the full IMDB dictionary, whereas `Embedding(input_dim=10000)` only allocates rows `0..9999`. Clamping encoded indices (`idx if idx < 10000 else 2`) in `preprocess_text()` prevents out-of-range index errors when users type rare words ranked beyond `10,000`.
2. **Punctuation Normalization**: `.lower().split()` keeps trailing punctuation attached to tokens (e.g., `"fantastic!"`), causing lookup misses against clean dictionary keys (`"fantastic"`). Stripping punctuation via `re.sub(r"[^a-z0-9\s']", " ", text.lower())` improves token hit rates significantly.
3. **Streamlit Resource Caching**: Wrapping `imdb.get_word_index()` and `load_model('simple_rnn_imdb.h5')` with `@st.cache_resource` avoids reloading the 15.8 MB model on every UI interaction rerun.
4. **Recurrent Gradient Stability**: Replacing `activation='relu'` with `tanh` + gradient clipping (`clipnorm=1.0`), or upgrading `SimpleRNN` to `LSTM` / `Bidirectional(GRU)`, eliminates the Epoch 1 exploding-gradient spike (`loss: 8.40e8`) and captures long-range negations across 500-token reviews.

---

## Future Roadmap

- [ ] Add `@st.cache_resource` caching and regex punctuation sanitization in `app.py`
- [ ] Clamp out-of-range vocabulary IDs (`>= 10000`) to the `<UNK>` token (`2`) during live preprocessing
- [ ] Migrate model artifact from legacy HDF5 (`.h5`) to native Keras v3 format (`simple_rnn_imdb.keras`)
- [ ] Evaluate holdout test-set metrics (`model.evaluate(X_test, y_test)`), ROC-AUC, precision/recall, and confusion matrix plots
- [ ] Benchmark `SimpleRNN` against `LSTM`, `Bidirectional LSTM`, `GRU`, and fine-tuned `DistilBERT`
- [ ] Add batch CSV upload & downloadable sentiment report export in the Streamlit UI
- [ ] Containerize with `Dockerfile` and deploy live demo to **Streamlit Community Cloud** / **Hugging Face Spaces**

---

# Contributing

Contributions, issues, and feature enhancements are welcome!

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improve-preprocessing`)
3. Commit your changes (`git commit -m "Improve tokenization and add Streamlit caching"`)
4. Push to your branch (`git push origin feature/improve-preprocessing`)
5. Open a Pull Request

---

# License

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)**.

```text
IMDB Movie Review Sentiment Analysis
Copyright (C) 2026 Yash Vardhan

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.
```

See the full license text in the [LICENSE](LICENSE) file at the root of the repository.
