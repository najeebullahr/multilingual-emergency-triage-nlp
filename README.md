# Multilingual Emergency-Call Triage Classification and Summarization

**NTCIR-19 MedNLP-CALL | Medical NLP | Deep Learning**

## Overview

This research investigates multilingual natural language processing (NLP) approaches for automated emergency-call **Triage Classification (TRC)** and **Call Summarization (SUM)**. The framework uses transformer-based encoders, generative language models, data augmentation, and ensemble learning to analyze emergency conversations across five languages: Japanese, English, German, Indonesian, and Filipino.

The objective is to support research on emergency-call understanding through accurate urgency classification and concise clinical summarization.

## Research Tasks

**1. Triage Classification (TRC)**

Classifies emergency-call conversations into three severity levels: **Low, Semi, and Very**.

The methods include:
- Language-specific and shared multilingual transformer encoders.
- XLM-RoBERTa and alternative encoder architectures.
- Generative augmentation with semantic filtering and triage-consistency verification.
- Class-weighted learning and heterogeneous soft-voting ensembles.

**2. Call Summarization (SUM)**

Generates concise summaries of emergency conversations while preserving clinically relevant information.

The methods include:
- Sequence-to-sequence transformer models.
- Instruction-tuned large language models.
- Few-shot and structured prompting.
- Multilingual and language-adaptive summarization.

## Experimental Methodology

The framework incorporates case-level grouped validation to reduce leakage between translated conversations. Classification models are evaluated using Macro-F1, per-class performance, and error analysis, including potentially harmful under-triage.

Summarization performance is assessed using ROUGE-1, ROUGE-2, and ROUGE-L, with attention to factual consistency and preservation of critical information.

## Technologies

**Python · PyTorch · Hugging Face Transformers · XLM-RoBERTa · Large Language Models · Scikit-learn · Sentence-Transformers**

## Data Availability and Ethics

Original emergency-call conversations are not redistributed through this repository because access may be subject to dataset licensing, benchmark restrictions, and privacy requirements.

The research is intended for academic evaluation and is **not a clinically validated emergency decision-making system**.

## Research Context

Developed as part of the **NTCIR-19 MedNLP-CALL** research task, focusing on multilingual emergency-call triage classification and summarization.

## Author

**Najeeb Ullah**  
Master's Student, National Taipei University, Taiwan

[Academic Portfolio](https://najeebullahr.github.io/) | [GitHub](https://github.com/najeebullahr) | [LinkedIn](https://www.linkedin.com/in/najeebullahr)

---

*For research and academic purposes only.*
  year         = {2026},
  howpublished = {GitHub repository}
}
```
