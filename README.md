# Evaluating LLM Trustworthiness using TF-IDF Similarity

## Overview

This project focuses on detecting hallucinations in Large Language Model (LLM) outputs using a lightweight and computationally efficient approach. The system verifies generated claims using Wikipedia-based evidence retrieval, TF-IDF vectorization, and cosine similarity instead of expensive transformer-based verification models.

The project performs a comparative analysis of three open-source LLMs:

* Llama-2
* Mistral-7B
* Qwen-2

A Hybrid Switching Logic is also introduced to handle different claim types such as factual, reasoning, mathematical, and generic statements.

---

## Features

* Hallucination detection in LLM outputs
* Automated evidence retrieval using Wikipedia API
* TF-IDF and cosine similarity-based verification
* Hybrid verification logic
* Lightweight and CPU-efficient implementation
* Comparative analysis of multiple LLMs
* Real-time verification pipeline

---

## Technologies Used

* Python
* Scikit-learn
* NLTK
* Wikipedia API
* NumPy

---

## Methodology

1. Generate response using LLM
2. Extract individual claims from response
3. Retrieve supporting evidence from Wikipedia
4. Convert text into TF-IDF vectors
5. Compute cosine similarity between claim and evidence
6. Apply trust threshold (0.25)
7. Classify output as:

   * Verified
   * Hallucinated
   * Abstained

---

## Evaluation Metrics

* Accuracy
* Hallucination Rate
* Average Trust Score

---

## Results

The system compares Llama-2, Mistral-7B, and Qwen-2 under a strict verification threshold.

| Model      | Accuracy (%) | Hallucination Rate (%) |
| ---------- | ------------ | ---------------------- |
| Qwen-2     | 23.44        | 76.56                  |
| Llama-2    | 21.74        | 78.26                  |
| Mistral-7B | 8.82         | 91.18                  |

---

## Key Contributions

* Lightweight non-neural hallucination detection framework
* Introduction of Hybrid Switching Logic
* Trust Threshold-based verification
* CPU-efficient real-time implementation
* Identification of “Keyword Precision Gap” in LLMs
