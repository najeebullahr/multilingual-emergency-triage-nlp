# Multilingual Emergency-Call Triage Classification and Summarization

A multilingual natural language processing framework for **emergency-call triage classification** and **conversation summarization** using transformer-based models, multilingual encoders, generative augmentation, semantic filtering, and ensemble learning.

---

## Overview

Emergency-call conversations contain important information about symptoms,
severity, patient condition, and situational context.

Automatically analyzing these conversations can support research on emergency
communication, clinical language understanding, and decision-support systems.

This project investigates two major NLP tasks:

1. **Triage Classification**
2. **Emergency-Call Summarization**

The framework supports multilingual emergency-call conversations and explores
both discriminative and generative transformer models.

---

# Tasks

## Task 1 — Triage Classification

The first task predicts the emergency severity level of a conversation.

The classification problem contains three triage levels:

```text
Low
Semi
Very
```

Conceptually:

```text
Emergency Conversation
        ↓
Text Encoder
        ↓
Conversation Representation
        ↓
Classification Layer
        ↓
Triage Severity
```

The classification system investigates:

- Multilingual transformer encoders
- Language-specific transformer encoders
- Class-weighted training
- Case-grouped cross-validation
- Generative data augmentation
- Contextual augmentation
- Semantic filtering
- Triage-consistency verification
- Model ensembling
- Safety-aware evaluation

---

## Task 2 — Emergency-Call Summarization

The second task generates a concise summary of the emergency-call conversation.

The objective is to preserve clinically and operationally important information
while removing unnecessary conversational details.

Conceptually:

```text
Emergency Conversation
        ↓
Generative Language Model
        ↓
Information Extraction
        ↓
Important Clinical / Situational Content
        ↓
Concise Emergency Summary
```

The summarization component explores:

- Sequence-to-sequence models
- Instruction-tuned large language models
- Few-shot prompting
- Multilingual summarization
- Structured prompting
- Automatic summarization evaluation

---

# Research Objectives

The major objectives of this project are:

- Develop multilingual NLP systems for emergency-call understanding.
- Predict emergency triage severity from conversational text.
- Generate concise and informative summaries of emergency conversations.
- Compare multilingual and language-specific transformer encoders.
- Investigate strategies for handling severe class imbalance.
- Explore generative data augmentation for minority triage classes.
- Evaluate semantic filtering for synthetic examples.
- Reduce potentially harmful under-triage errors.
- Investigate ensemble learning across heterogeneous architectures.
- Explore multilingual and generative approaches for conversation summarization.

---

# Supported Languages

The project includes multilingual emergency-call conversations in:

```text
Japanese
English
German
Indonesian
Filipino
```

A French version may also be maintained separately as a reference resource where
appropriate.

The multilingual design allows the project to investigate both:

```text
Language-Specific Modeling
            and
Shared Multilingual Modeling
```

---

# Dataset Organization

The dataset contains emergency-call conversations associated with case-level
identifiers.

A typical record contains:

```text
Case ID
Conversation
Triage Label
Summary
```

Conceptually:

```text
Case_ID | Conversation | Triage_Label | Summary
```

The same emergency case may be represented in multiple languages.

To avoid data leakage, translations belonging to the same case are grouped
together during data splitting.

---

# Data Splitting Strategy

A major methodological requirement of this project is preventing translated
versions of the same emergency case from appearing in both training and
validation data.

Therefore, case-level grouped splitting is used.

The primary cross-validation strategy is:

```text
StratifiedGroupKFold
```

with:

```text
5 folds
```

The grouping variable is:

```text
Case_ID
```

This means:

```text
Same case
Japanese
English
German
Indonesian
Filipino

        ↓

All translations remain in the same fold.
```

This prevents cross-language leakage between training and validation sets.

---

# Overall System Architecture

```text
                Multilingual Emergency Conversation
                              │
                              ▼
                       Text Preprocessing
                              │
                              ▼
                     Case-Level Grouping
                              │
                              ▼
              ┌───────────────┴───────────────┐
              │                               │
              ▼                               ▼
       Triage Classification           Summarization
              │                               │
              ▼                               ▼
      Transformer Encoders           Generative Models
              │                               │
              ▼                               ▼
       Severity Prediction           Emergency Summary
              │                               │
              ▼                               ▼
      Safety Evaluation            ROUGE Evaluation
```

---

# Task 1: Triage Classification

## Classification Pipeline

```text
Emergency Conversation
        ↓
Tokenization
        ↓
Transformer Encoder
        ↓
Contextual Representation
        ↓
Classification Head
        ↓
Low / Semi / Very
```

---

## Multilingual Transformer Models

The project evaluates multilingual encoder architectures including:

```text
XLM-RoBERTa Base
XLM-RoBERTa Large
Multilingual BERT
Multilingual E5-Large
BGE-M3
```

These models are designed to provide shared multilingual representations across
different languages.

---

## Language-Specific Models

Language-specific encoders are also explored.

Examples include:

### Japanese

```text
BERT-large-japanese-v2
```

### English

```text
ModernBERT-large
```

### German

```text
ModernGBERT
```

### Indonesian

```text
IndoBERT
```

### Filipino

```text
RoBERTa-based Tagalog encoder
```

The purpose of these experiments is to compare:

```text
Shared Multilingual Encoder
           vs.
Language-Specific Encoder
```

---

# Classification System Designs

## System 1 — Multilingual Baseline

A shared multilingual transformer encoder is fine-tuned on multilingual
emergency-call conversations.

Conceptually:

```text
JA
EN
DE
ID
FIL
 │
 └─────────────┐
               ▼
         XLM-R Large
               ↓
        Classification
               ↓
      Low / Semi / Very
```

---

## System 2 — Generative Augmentation

The second strategy focuses on minority-class augmentation.

Synthetic training examples are generated primarily for:

```text
Low
Semi
```

The majority class is not automatically expanded.

The augmentation pipeline is:

```text
Minority-Class Example
        ↓
Generative LLM
        ↓
Candidate Synthetic Conversations
        ↓
Semantic Filtering
        ↓
Triage Consistency Check
        ↓
Verified Synthetic Samples
        ↓
Original + Augmented Training Data
```

---

# Generative Data Augmentation

Instruction-tuned language models are used to generate additional emergency-call
conversations.

An example model used for this component is:

```text
Qwen2.5-7B-Instruct
```

The purpose of augmentation is to increase linguistic diversity while preserving
the original triage severity.

---

# Semantic Filtering

Not all generated conversations should be accepted automatically.

Therefore, synthetic examples pass through a semantic filtering stage.

A multilingual embedding model can be used to represent the generated samples:

```text
Multilingual E5-Large
```

The filtering process may include:

```text
Generated Samples
        ↓
Sentence Embeddings
        ↓
Similarity Analysis
        ↓
Clustering
        ↓
Redundancy Removal
        ↓
Semantic Selection
```

This reduces low-quality, duplicated, or semantically inconsistent synthetic
examples.

---

# Triage Consistency Verification

Synthetic examples are additionally checked to determine whether they remain
consistent with the intended triage label.

Conceptually:

```text
Generated Conversation
        +
Target Label
        ↓
LLM Verification
        ↓
Consistent?
   /         \
 Yes         No
  │           │
Keep        Reject
```

This provides an additional quality-control layer before augmented samples are
used for training.

---

# Contextual Augmentation

Contextual augmentation techniques can also be evaluated.

Possible operations include:

```text
Contextual word replacement
Contextual insertion
Paraphrasing
Semantic rewriting
```

These methods are evaluated carefully because augmentation can improve one class
while reducing performance for another.

---

# Class Imbalance

Emergency triage datasets are often highly imbalanced.

The project addresses this using:

- Class-weighted cross-entropy loss
- Controlled augmentation
- Minority-class analysis
- Per-class recall monitoring
- Safety-aware evaluation

A capped weighting strategy can be used to prevent extremely large class weights
from destabilizing training.

---

# Tokenization and Long Conversations

Emergency conversations may exceed the maximum sequence length supported by
transformer encoders.

For models with a maximum length such as:

```text
512 tokens
```

the project can use:

```text
Left-side truncation
```

when clinically relevant information tends to occur toward later parts of the
conversation.

Other strategies may include:

- Sliding windows
- Hierarchical encoding
- Long-context transformers
- Conversation compression

---

# Classification Loss

The primary classification loss is:

```text
Cross-Entropy Loss
```

with optional class weighting:

```text
Weighted Cross-Entropy
```

Conceptually:

```text
Loss = - Σ wc × yc × log(pc)
```

where:

```text
wc = class weight
yc = ground-truth indicator
pc = predicted probability
```

---

# Ensemble Learning

The project also investigates heterogeneous model ensembles.

For each architecture:

```text
Fold 1
Fold 2
Fold 3
Fold 4
Fold 5
  │
  ▼
Average Predictions
```

Predictions from different architectures can then be combined using soft voting:

```text
Model A Probability
        +
Model B Probability
        ↓
   Soft Voting
        ↓
Final Prediction
```

Equal-weight or optimized-weight soft voting can be evaluated.

---

# Classification Evaluation

Classification performance is measured using:

```text
Accuracy
Macro Precision
Macro Recall
Macro F1
Per-Class Precision
Per-Class Recall
Per-Class F1
Confusion Matrix
```

Because the class distribution is imbalanced, **Macro-F1** is particularly
important.

Macro-F1 gives equal importance to each triage class.

---

# Safety-Aware Evaluation

For emergency triage, not all classification errors have the same importance.

An especially important error is:

```text
High-severity case
        ↓
Predicted as low severity
```

This is referred to as:

```text
Under-triage
```

The project therefore evaluates:

```text
Under-triage rate
```

in addition to standard machine-learning metrics.

A safety-aware selection score can also be defined as:

```text
Safety Score =
Macro-F1 - λ × Under-triage Rate
```

where `λ` controls the penalty associated with dangerous under-triage errors.

---

# Out-of-Fold Evaluation

For cross-validation experiments, each case is evaluated exactly once in an
out-of-fold validation set.

Conceptually:

```text
Fold 1 Validation
Fold 2 Validation
Fold 3 Validation
Fold 4 Validation
Fold 5 Validation
        ↓
Combined OOF Predictions
        ↓
Overall Evaluation
```

This produces a pooled estimate of model performance over the available
development data.

---

# Task 2: Emergency-Call Summarization

## Summarization Objective

The summarization task converts a potentially long emergency-call conversation
into a concise representation of the important information.

The generated summary should ideally preserve information such as:

```text
Patient condition
Main symptoms
Incident description
Severity indicators
Location or context
Consciousness status
Breathing status
Important emergency details
```

while removing:

```text
Conversational repetition
Unnecessary greetings
Disfluencies
Redundant statements
Non-essential dialogue
```

---

# Summarization Pipeline

```text
Emergency Conversation
        ↓
Preprocessing
        ↓
Tokenizer
        ↓
Generative Language Model
        ↓
Sequence Generation
        ↓
Generated Summary
        ↓
Post-processing
        ↓
Evaluation
```

---

# Sequence-to-Sequence Summarization

Encoder-decoder transformer models can be used for direct abstractive
summarization.

An example model explored in this project is:

```text
T5-based Japanese model
```

Conceptually:

```text
Conversation
     ↓
   Encoder
     ↓
Latent Representation
     ↓
   Decoder
     ↓
Summary
```

---

# LLM-Based Summarization

Instruction-tuned large language models are also investigated.

An example is:

```text
Qwen2.5-7B-Instruct
```

The model can be prompted to generate concise emergency summaries using:

```text
Zero-shot prompting
Few-shot prompting
Structured prompting
```

---

# Example Summarization Prompt

A generic prompt structure may be:

```text
You are given an emergency-call conversation.

Generate a concise emergency summary.

The summary should preserve:
- Main emergency event
- Important symptoms
- Patient condition
- Severity-related information
- Important contextual information

Avoid:
- Repetition
- Unnecessary dialogue
- Information not supported by the conversation

Conversation:
<conversation>

Summary:
```

---

# Few-Shot Summarization

Few-shot prompting can provide examples of:

```text
Conversation → Summary
```

before the target conversation.

Conceptually:

```text
Example 1
Conversation
Summary

Example 2
Conversation
Summary

Target Conversation
        ↓
LLM
        ↓
Target Summary
```

This can help the model learn the expected summarization style without additional
parameter training.

---

# Summarization Evaluation

Generated summaries can be evaluated using ROUGE metrics.

The primary metrics include:

```text
ROUGE-1
ROUGE-2
ROUGE-L
```

### ROUGE-1

Measures unigram overlap.

### ROUGE-2

Measures bigram overlap.

### ROUGE-L

Measures longest-common-subsequence similarity.

Because emergency summaries may contain clinically equivalent expressions with
different wording, automatic overlap metrics should not be considered a complete
measure of summary quality.

---

# Additional Summarization Evaluation

Where possible, summarization can also be evaluated according to:

```text
Factual consistency
Information completeness
Clinical relevance
Conciseness
Hallucination rate
Critical information preservation
```

Human evaluation can be particularly valuable for emergency-call summarization.

---

# Shared Multilingual Framework

The complete framework combines both tasks.

```text
                     Emergency Conversation
                              │
                              ▼
                        Preprocessing
                              │
                 ┌────────────┴────────────┐
                 │                         │
                 ▼                         ▼
          Classification              Summarization
                 │                         │
                 ▼                         ▼
         Transformer Encoder       Generative Transformer
                 │                         │
                 ▼                         ▼
          Triage Severity            Concise Summary
                 │                         │
                 └────────────┬────────────┘
                              ▼
                       Structured Output
```

Example output:

```text
Triage:
Very

Summary:
Adult patient experiencing severe respiratory distress with rapidly worsening
symptoms requiring urgent medical response.
```

---

# Experimental Workflow

```text
1. Load multilingual conversations
            ↓
2. Validate case identifiers and labels
            ↓
3. Group translations using Case_ID
            ↓
4. Create grouped cross-validation folds
            ↓
5. Preprocess and tokenize conversations
            ↓
6. Train triage classifiers
            ↓
7. Generate minority-class augmentation
            ↓
8. Apply semantic filtering
            ↓
9. Perform triage consistency verification
            ↓
10. Retrain augmented models
            ↓
11. Generate ensemble predictions
            ↓
12. Evaluate classification
            ↓
13. Generate emergency summaries
            ↓
14. Evaluate summarization
            ↓
15. Analyze safety and error patterns
```

---

# Repository Structure

```text
multilingual-emergency-triage-nlp/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   │
│   ├── preprocessing/
│   │   ├── clean_text.py
│   │   ├── prepare_data.py
│   │   └── create_folds.py
│   │
│   ├── classification/
│   │   ├── train_xlmr.py
│   │   ├── train_mbert.py
│   │   ├── train_language_specific.py
│   │   ├── dataset.py
│   │   └── inference.py
│   │
│   ├── augmentation/
│   │   ├── generate_samples.py
│   │   ├── semantic_filter.py
│   │   ├── clustering.py
│   │   └── triage_verification.py
│   │
│   ├── ensemble/
│   │   ├── average_folds.py
│   │   └── soft_voting.py
│   │
│   ├── summarization/
│   │   ├── train_t5.py
│   │   ├── generate_t5.py
│   │   ├── qwen_summarization.py
│   │   └── prompt_templates.py
│   │
│   ├── evaluation/
│   │   ├── classification_metrics.py
│   │   ├── safety_metrics.py
│   │   ├── rouge_metrics.py
│   │   └── error_analysis.py
│   │
│   └── utils/
│       ├── seed.py
│       └── io.py
│
├── configs/
│   ├── classification.yaml
│   ├── augmentation.yaml
│   └── summarization.yaml
│
├── scripts/
│   ├── run_classification.py
│   ├── run_augmentation.py
│   ├── run_summarization.py
│   └── evaluate_all.py
│
└── assets/
    ├── overall_pipeline.png
    ├── classification_pipeline.png
    ├── summarization_pipeline.png
    ├── confusion_matrix.png
    └── results_table.png
```

---

# Installation

Clone the repository:

```bash
git clone https://github.com/najeebullahr/multilingual-emergency-triage-nlp.git
```

Enter the repository:

```bash
cd multilingual-emergency-triage-nlp
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

# Main Dependencies

The project primarily uses:

```text
Python
PyTorch
Transformers
Datasets
Sentence-Transformers
Scikit-learn
Pandas
NumPy
Accelerate
Evaluate
ROUGE
PEFT
BitsAndBytes
```

Additional packages may be required depending on the selected transformer model.

---

# Example Classification Usage

A typical training command may follow:

```bash
python src/classification/train_xlmr.py \
    --train_file data/train.csv \
    --val_file data/val.csv \
    --model xlm-roberta-large \
    --num_labels 3
```

---

# Example Augmentation Usage

```bash
python src/augmentation/generate_samples.py \
    --input_file data/minority_samples.csv \
    --label Low \
    --model Qwen/Qwen2.5-7B-Instruct
```

---

# Example Summarization Usage

```bash
python src/summarization/qwen_summarization.py \
    --input_file data/conversations.csv \
    --model Qwen/Qwen2.5-7B-Instruct
```

---

# Reproducibility

For reproducible experiments, the project records:

```text
Random seed
Model name
Fold identifier
Learning rate
Batch size
Number of epochs
Maximum sequence length
Class weights
Augmentation settings
Evaluation metrics
```

Model checkpoints and experiment outputs should be associated with the
configuration used to generate them.

---

# Data Availability

The original emergency-call conversations are not redistributed through this
repository.

The dataset may contain restricted, licensed, competition-related, or
privacy-sensitive content.

Users should obtain the original data through the appropriate authorized source
and comply with the corresponding terms of use.

The public repository focuses on:

```text
Methodology
Model implementation
Training pipelines
Evaluation scripts
Configuration files
Reproducibility
```

rather than redistributing the original conversations.

---

# Privacy and Ethical Considerations

Emergency-call conversations may contain sensitive medical and personal
information.

Therefore:

- Raw conversations should not be publicly distributed without authorization.
- Personal identifiers should be removed or anonymized.
- Generated summaries should not expose unnecessary identifying information.
- Model outputs should not be treated as verified clinical decisions.
- Safety-critical errors should be explicitly evaluated.

---

# Limitations

Several limitations should be considered.

### Class Imbalance

Emergency triage data may contain substantially more high-frequency classes than
minority classes.

### Limited Training Data

Transformer models may be trained with relatively small numbers of unique
emergency cases.

### Translation Effects

Multilingual translations may not perfectly preserve all pragmatic or clinical
details of the original conversation.

### Long Conversations

Some calls may exceed the maximum transformer sequence length.

### Generative Hallucination

Summarization models and augmentation models may generate information that is
not present in the original conversation.

### Domain Generalization

Performance on one emergency-call dataset may not directly generalize to
different emergency systems, populations, languages, or countries.

---

# Future Work

Potential extensions include:

- Long-context transformer models
- Hierarchical conversation encoders
- Multitask learning
- Joint triage and summarization
- Retrieval-augmented generation
- Improved hallucination detection
- Clinical factuality evaluation
- Cross-lingual transfer learning
- Larger multilingual language models
- Parameter-efficient fine-tuning
- Quantized LLM training
- Calibration of triage probabilities
- Uncertainty estimation
- Cost-sensitive learning
- Advanced safety-aware metrics
- Human evaluation of generated summaries
- Structured emergency information extraction
- Joint classification + generation architectures

---

# Potential Multitask Extension

A future unified architecture could learn classification and summarization
simultaneously.

```text
Emergency Conversation
        ↓
Shared Encoder
        ↓
 ┌──────┴─────────┐
 │                │
 ▼                ▼
Triage Head    Summary Decoder
 │                │
 ▼                ▼
Severity        Summary
```

This may allow both tasks to benefit from a shared semantic representation of
the emergency conversation.

---

# Project Status

The project includes research on:

```text
Multilingual triage classification
Language-specific classification
XLM-R-based classification
Class-weighted learning
Grouped cross-validation
Generative minority-class augmentation
Semantic filtering
Triage-consistency verification
Contextual augmentation
Soft-voting ensembles
Safety-aware evaluation
T5-based summarization
LLM-based summarization
Few-shot prompting
ROUGE evaluation
```

The public repository is being organized for clean documentation,
reproducibility, and research demonstration.

---

# Author

**Najeeb Ullah**

Master's Student  
National Taipei University

Research interests:

```text
Medical Artificial Intelligence
Medical Natural Language Processing
Multilingual NLP
Large Language Models
Deep Learning
Computer Vision
Healthcare Machine Learning
```

## Connect

[LinkedIn](https://www.linkedin.com/in/najeebullahr)

---

## Research Context

This project was developed as part of the NTCIR-19 MedNLP-CALL research task.

The work focuses on two emergency-call NLP tasks:

1. Triage classification
2. Emergency-call summarization

The repository documents the experimental methods, model architectures,
training strategies, evaluation procedures, and reproducibility pipeline used
for the research task.

The system is intended for research and benchmark evaluation rather than
direct operational use in emergency medical services.

# Citation

If this repository contributes to your research, please cite the corresponding
publication when available.

```bibtex
@misc{ullah_multilingual_emergency_nlp,
  author       = {Najeeb Ullah},
  title        = {Multilingual Emergency-Call Triage Classification and Summarization},
  year         = {2026},
  howpublished = {GitHub repository}
}
```
