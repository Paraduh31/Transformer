# Character-Level Decoder Transformer

A pure PyTorch implementation of a decoder-only Transformer built from scratch. This project was built to understand the foundational mathematical mechanics behind Large Language Models (LLMs).

## 🧠 Core Architecture Implemented
* **Subword/Character Tokenization:** Mapping text to integer vocabularies.
* **Causal Self-Attention:** Implementing Query, Key, and Value matrices with a lower-triangular mask to prevent future-token lookahead.
* **Multi-Head Attention:** Running parallel attention heads and concatenating the output.
* **Network Stability:** Utilizing Layer Normalization and Residual Connections to prevent vanishing gradients in deep stacks.
* **Autoregressive Generation:** Generating text token-by-token using Softmax probabilities.

## 🛠️ Tech Stack
* Python 3
* PyTorch
* Matplotlib & Seaborn (for Attention Matrix visualization)

## 🚀 How to Run
1. Install dependencies: `pip install torch matplotlib seaborn`
2. Download the Tiny Shakespeare dataset: `python prepare.py`
3. Train the model and generate text: `python train.py`
