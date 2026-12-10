# 🧠 RAG Evaluation & Optimization Platform

**An experimental framework to evaluate, benchmark and optimize Retrieval-Augmented Generation (RAG) systems.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Streamlit-FF4B4B)](https://streamlit.io/)
[![Vector Search](https://img.shields.io/badge/Vector%20Search-FAISS-green)](https://github.com/facebookresearch/faiss)
[![Models](https://img.shields.io/badge/Models-Local%20Open--Source-orange)](https://huggingface.co/)

## 📌 Project Overview

Retrieval-Augmented Generation (RAG) enables AI systems to answer questions using information retrieved from external documents. However, the quality of a RAG system depends on several configuration choices, including document chunk size, retrieval depth and the relevance of retrieved context.

This project explores how these configuration choices influence answer accuracy, source retrieval performance and response time.

The platform combines a locally executed RAG pipeline, controlled experiments, evaluation metrics and an interactive Streamlit dashboard to help identify configurations that satisfy defined performance requirements.

**Core objective:** Move beyond building a chatbot towards systematically measuring and improving RAG system performance.

## 🎯 Business Problem

Organizations increasingly use AI assistants to retrieve information from internal documents. Poor retrieval configurations can result in:

- Incorrect or incomplete answers.
- Retrieval of irrelevant information.
- Unsupported responses.
- Increased response latency.
- Inconsistent user experience.

The platform addresses this problem by testing different RAG configurations against a benchmark and identifying configurations that best satisfy predefined business constraints.

## 🏗️ System Architecture

```text
             BUSINESS DOCUMENTS
                      |
                      v
               DOCUMENT INGESTION
                      |
                      v
                TEXT CHUNKING
                      |
                      v
             SENTENCE TRANSFORMERS
                 EMBEDDINGS
                      |
                      v
                 FAISS INDEX
                      |
             USER QUESTION
                      |
                      v
              SIMILARITY SEARCH
                      |
                      v
              RETRIEVED CONTEXT
                      |
                      v
               LOCAL LLM
                FLAN-T5
                      |
                      v
                GENERATED ANSWER
                      |
                      v
               EVALUATION ENGINE
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
       Accuracy   Retrieval    Response
                   Quality       Time
          |           |           |
          +-----------+-----------+
                      |
                      v
             OPTIMIZATION ANALYSIS
                      |
                      v
              STREAMLIT DASHBOARD
```

## ⚙️ Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Programming | Python | Core implementation |
| Embeddings | Sentence Transformers | Convert text into vector representations |
| Embedding model | all-MiniLM-L6-v2 | Generate semantic embeddings |
| Vector search | FAISS | Similarity-based retrieval |
| Language model | FLAN-T5 Base | Local answer generation |
| Evaluation | Pandas, NumPy | Experiment analysis |
| Visualization | Plotly | Interactive charts |
| Dashboard | Streamlit | Performance monitoring |

**API independence:** The pipeline uses locally executed open-source models rather than paid inference APIs. Initial model and dependency downloads require internet access; subsequent inference can run locally without a paid API key.

## 🧪 Experiments Conducted

### 1. Retrieval Depth Experiment

Evaluated different Top-K retrieval configurations to understand how the number of retrieved chunks influences answer quality and response time.

Configurations tested:
- Top-K = 1
- Top-K = 3
- Top-K = 5

### 2. Document Chunking Experiment

Tested different document chunk sizes to investigate the effect of segmentation on retrieval and answer generation.

| Chunk Size | Answer Accuracy | Source Retrieval Accuracy |
|---|---:|---:|
| 20 words | 42.86% | 100% |
| 30 words | 85.71% | 100% |
| 40 words | 57.14% | 100% |

**Observation:** The 30-word configuration achieved the highest answer accuracy among the tested configurations.

### 3. Configuration Optimization

Developed a rule-based recommendation engine that evaluates configurations against predefined constraints:

- Minimum answer accuracy: 80%.
- Maximum average response time: 1.2 seconds.
- Minimum source retrieval accuracy: 95%.

The engine selects the highest-accuracy eligible configuration, using response time as a secondary selection criterion.

**Experimental recommendation:** 30-word chunk size.

## 📊 Dashboard Features

The Streamlit dashboard provides four analytical views:

- **System Overview:** Key performance indicators and experiment summaries.
- **Chunking Analysis:** Comparison of chunk sizes and their impact on system performance.
- **Retrieval Analysis:** Evaluation of different Top-K retrieval configurations.
- **Experiment Data:** Access to underlying evaluation records and downloadable CSV datasets.

## 📁 Project Structure

```text
rag-evaluation-optimization/
│
├── app.py
├── requirements.txt
├── README.md
│
├── notebooks/
│   └── 01_RAG_Pipeline_Development.ipynb
│
├── data/
│   ├── documents/
│   └── evaluation/
│
├── results/
│   ├── baseline_evaluation.csv
│   ├── chunk_summary.csv
│   ├── chunk_experiments.csv
│   ├── retrieval_summary.csv
│   └── retrieval_experiments.csv
│
├── screenshots/
│
└── docs/
```

## 🚀 Running the Dashboard

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/rag-evaluation-optimization.git
cd rag-evaluation-optimization
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser.

**Note:** The dashboard reads experiment results from the `results/` directory. Ensure the CSV files are present before launching it.

## 📈 Key Findings

- Increasing retrieval depth improved answer accuracy in the tested benchmark.
- A 30-word chunk size performed better than the other tested chunk sizes.
- Source retrieval accuracy alone did not guarantee correct generated answers.
- Configuration selection can be framed as a constrained optimization problem rather than simply choosing the highest retrieval depth.

## ⚠️ Limitations & Future Improvements

This is an experimental prototype, not a production-validated RAG evaluation platform.

Current limitations:

- The evaluation dataset contains only seven synthetic business questions.
- Source retrieval accuracy currently checks whether the expected source document appears in the retrieved results; it does not measure detailed chunk-level relevance.
- The quarter-based evidence validation is a limited heuristic, not a general hallucination detection mechanism.
- Response-time measurements need repeated trials and separation of retrieval, validation and generation latency.
- Answer evaluation currently relies primarily on exact or predefined answer matching.

Planned improvements:

- Expand the evaluation dataset with more diverse questions.
- Introduce Precision@K, Recall@K and Mean Reciprocal Rank (MRR).
- Implement more robust semantic answer evaluation and grounding checks.
- Benchmark embedding models and chunk overlap configurations.
- Improve latency measurement with repeated trials.
- Add more advanced configuration optimization strategies.

## 💡 Product & Business Perspective

The project demonstrates how AI system performance can be translated into measurable operational requirements.

Instead of optimizing only for answer quality, the recommendation engine considers multiple constraints, reflecting real-world trade-offs between answer accuracy, retrieval quality and response time.

The broader objective is to make RAG systems more measurable, explainable and easier to optimize.

---

**Built as an independent AI and analytics portfolio project.**
