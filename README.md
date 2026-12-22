# Real-Time Recommendation Engine

### A Leakage-Aware Two-Stage Recommendation System

A machine learning recommendation system built using neural retrieval, collaborative filtering, vector similarity search, and learning-to-rank techniques.

The project implements a two-stage recommendation architecture on the **Amazon Reviews 2023 Video Games 5-core dataset**, combining multiple candidate retrieval strategies with a LightGBM LambdaRank model to generate personalized recommendations.

The primary focus is on building a reproducible, leakage-aware recommendation pipeline and evaluating its performance on an unseen chronological test set.

---

## Key Results

**Final held-out test performance**

| Metric | Retrieval Only | LambdaRank | Improvement |
|---|---:|---:|---:|
| Recall@5 | 3.83% | 6.55% | +71.2% |
| Recall@10 | 6.14% | **9.56%** | **+55.7%** |
| Recall@20 | 9.51% | **13.10%** | +37.8% |
| NDCG@10 | 0.0325 | **0.0542** | **+66.5%** |
| MRR@10 | 0.0238 | **0.0416** | +74.4% |

**Additional project statistics**

- 645,754 cleaned user-item rating interactions.
- 75,369 users.
- 21,780 unique games.
- 26.93% Candidate Recall@200 on the final test set.
- 64-dimensional Two-Tower item embeddings.
- 16 ranking features.
- LightGBM LambdaRank with best validation iteration of 111.

*All final ranking metrics above are from the held-out test evaluation. Improvements are relative to the original fused retrieval ordering.*

---

## 1. Problem Statement

Large recommendation platforms must identify relevant items from extensive product catalogues while accounting for individual user preferences.

A recommendation system must solve two related problems:

1. Retrieve a manageable set of potentially relevant items from a large catalogue.
2. Rank those candidates according to their relevance to each user.

Using a single recommendation algorithm may limit retrieval quality or ranking effectiveness.

This project explores a multi-channel retrieval approach followed by a machine learning-based ranking stage.

---

## 2. System Architecture

The project follows a two-stage recommendation architecture.

```mermaid
flowchart TD
    A[User Interaction History]

    A --> B[Two-Tower Neural Retrieval]
    A --> C[Item Collaborative Filtering]
    A --> D[Popularity Retrieval]

    B --> E[FAISS Similarity Search]

    E --> F[Candidate Fusion]
    C --> F
    D --> F

    F --> G[Reciprocal Rank Fusion]
    G --> H[Candidate Pool - Top 200]

    H --> I[Feature Engineering]
    I --> J[LightGBM LambdaRank]

    J --> K[Final Ranked Recommendations]
```

### Stage 1: Candidate Retrieval

Multiple retrieval methods identify potentially relevant games:

- Two-Tower Neural Network
- Item-based Collaborative Filtering
- Popularity-Based Retrieval
- FAISS vector similarity search

Their results are combined using Reciprocal Rank Fusion (RRF).

### Stage 2: Candidate Ranking

The retrieved candidates are transformed into user-item feature representations.

A LightGBM LambdaRank model learns to reorder candidates and improve the relevance of the final recommendation list.

---

## 3. Dataset

**Amazon Reviews 2023 – Video Games (5-core)**

Source: [Amazon Reviews 2023 Dataset](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)

The project uses the rating-only Video Games review dataset and corresponding product metadata.

| Dataset characteristic | Value |
|---|---:|
| Cleaned interactions | 645,754 |
| Users | 75,369 |
| Unique games | 21,780 |
| Minimum rating threshold | 3.0 |
| Minimum user interactions | 5 |
| Minimum item interactions | 5 |

### Data preprocessing

The preprocessing pipeline includes:

- Review and product metadata ingestion.
- Timestamp normalization.
- Interaction cleaning and deduplication.
- User and item filtering.
- Chronological data splitting.

Ratings of at least 3 are used as positive implicit-feedback proxies.

These interactions represent ratings/reviews, not verified purchases or clicks.

### Leakage-Aware Data Splitting

The cleaned interactions are divided chronologically.

| Split | Interactions |
|---|---:|
| Retrieval training | 419,620 |
| Ranking training | 75,364 |
| Validation | 75,364 |
| Test | 75,364 |

The retrieval models are trained using the retrieval training split.

The ranking model is trained using ranking training data, with validation used for model selection and early stopping.

The final test set is reserved for held-out evaluation.

User histories are constructed using only interactions available before the corresponding prediction period.

---

## 4. Retrieval Models

### 4.1 Two-Tower Neural Network

A neural retrieval model implemented using PyTorch.

The architecture contains:

- User Tower: Learns user embeddings.
- Item Tower: Learns item embeddings.
- Shared embedding space: Represents users and items using 64-dimensional vectors.
- Dot-product similarity: Measures user-item affinity.

The model uses a LogQ-corrected sampled-softmax training objective to account for the negative sampling distribution.

**Validation results**

| Metric | Score |
|---|---:|
| Recall@10 | 4.09% |
| Recall@20 | 6.35% |
| Recall@50 | 11.09% |
| Recall@100 | 16.67% |
| NDCG@10 | 0.0211 |
| MRR@10 | 0.0151 |

### 4.2 Item Collaborative Filtering

An item-based collaborative filtering model learns relationships between games from historical user interactions.

The implementation uses:

- User interaction histories.
- Item co-occurrence statistics.
- Logarithmic history-length weighting.
- Item similarity normalization.
- Recency-weighted recommendation scores.

**Validation Recall@100: 20.51%**

### 4.3 Popularity-Based Retrieval

A baseline recommendation strategy that ranks games according to their historical interaction counts.

Previously seen games are excluded from recommendations.

**Validation Recall@100: 11.08%**

### 4.4 FAISS Vector Search

FAISS is used to retrieve nearest items efficiently from learned item embeddings.

Implementation details:

- Index: `IndexFlatIP`
- Similarity: Inner product
- Embedding dimension: 64
- Indexed items: 21,585

**Benchmark results**

| Measurement | Result |
|---|---:|
| Index build time | 7.95 ms |
| Index size | 5.27 MiB |
| Single-query p50 | 0.392 ms |
| Single-query p95 | 1.566 ms |
| Batch-128 p95 | 15.35 ms |
| Exact top-100 row match | 100% |
| Reload consistency | Identical |

The benchmark compares FAISS results against exact NumPy dot-product search. These are local offline benchmark measurements, not end-to-end API latency.

### 4.5 Reciprocal Rank Fusion

Retrieval outputs are combined using Reciprocal Rank Fusion.

The fusion score is calculated as:

\[
RRF(d)=\sum_{r}\frac{1}{k+rank_r(d)}
\]

Where:

- \(d\) is a candidate item.
- \(r\) represents a retrieval source.
- \(rank_r(d)\) is the candidate's rank in that source.
- \(k=60\) is the RRF constant.

This combines rankings from different retrieval methods without requiring their raw scores to have the same scale.

---

## 5. Learning-to-Rank with LightGBM LambdaRank

After candidate generation and fusion, the system constructs a ranking dataset.

Each user is represented as a query containing up to 200 candidate games.

The ranking model learns which candidates should appear closer to the top of the recommendation list.

### Feature Engineering

The ranking pipeline uses 16 features across multiple categories.

| Feature category | Examples |
|---|---|
| Two-Tower | Similarity score, retrieval rank |
| ItemCF | Collaborative filtering score, rank |
| Popularity | Popularity score, rank |
| Candidate fusion | Source count, RRF score, best source rank |
| User statistics | History length, mean rating, rating standard deviation |
| Temporal | Days since last interaction |
| Item statistics | Log popularity, mean rating, rating standard deviation |

### Model Configuration

| Parameter | Value |
|---|---:|
| Model | LightGBM LGBMRanker |
| Objective | LambdaRank |
| Evaluation metric | NDCG |
| Maximum estimators | 500 |
| Learning rate | 0.05 |
| Number of leaves | 31 |
| Early stopping rounds | 30 |
| Best validation iteration | 111 |

### Validation Performance

| Metric | Retrieval | LambdaRank |
|---|---:|---:|
| Recall@5 | 4.08% | **7.40%** |
| Recall@10 | 6.64% | **10.78%** |
| Recall@20 | 10.72% | **14.91%** |
| NDCG@10 | 0.0346 | **0.0612** |
| MRR@10 | 0.0251 | **0.0470** |

LambdaRank improves the ordering of candidates while preserving candidate recall.

---

## 6. Final Held-Out Test Evaluation

The final evaluation uses a frozen ranking model and an unseen chronological test set.

| Metric | Retrieval | LambdaRank |
|---|---:|---:|
| Candidate Recall@200 | 26.93% | 26.93% |
| Recall@5 | 3.83% | 6.55% |
| Recall@10 | 6.14% | **9.56%** |
| Recall@20 | 9.51% | **13.10%** |
| NDCG@5 | 0.0251 | **0.0445** |
| NDCG@10 | 0.0325 | **0.0542** |
| NDCG@20 | 0.0410 | **0.0631** |
| MRR@10 | 0.0238 | **0.0416** |

### Key Observations

1. LambdaRank improves Recall@10 by approximately 55.7%.
2. NDCG@10 improves by approximately 66.5%.
3. Candidate Recall@200 remains unchanged because the ranking model reorders retrieved candidates rather than generating new ones.
4. The retrieval stage remains an important bottleneck: only 26.93% of eligible test targets enter the candidate pool.

These results represent offline recommendation quality, not live user engagement or production performance.

---

## 7. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Machine Learning | LightGBM, NumPy, Pandas |
| Recommendation | Two-Tower, ItemCF, Popularity |
| Vector Search | FAISS |
| Ranking | LightGBM LambdaRank |
| Data Processing | PyArrow, Parquet |
| Environment | uv |
| Testing | Pytest |

---

## 8. Repository Structure

```text
two-stage-recommendation-system/
│
├── configs/
│   ├── data.yaml
│   ├── faiss_2023.yaml
│   ├── itemcf_2023.yaml
│   ├── popularity_2023.yaml
│   ├── ranker_2023.yaml
│   └── two_tower_v3_logq_2023.yaml
│
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
│
├── models/
│
├── artifacts/
│
├── results/
│   └── video_games_2023/
│       ├── baselines/
│       ├── tuning/
│       ├── final_test_metrics.json
│       ├── ranking_validation_metrics.json
│       ├── faiss_benchmark.json
│       └── ranker_feature_importance.csv
│
├── scripts/
│   └── convert_csv_to_jsonl.py
│
├── src/
│   └── recsys/
│       ├── data/
│       ├── retrieval/
│       ├── ranking/
│       └── serving/
│
├── tests/
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## 9. Installation and Execution

### Prerequisites

- Python version supported by `pyproject.toml`.
- [uv](https://docs.astral.sh/uv/)

### Install dependencies

```bash
uv sync
```

### Data preparation

Download the Amazon Reviews 2023 Video Games review and metadata files using the dataset URLs in `configs/data.yaml`.

Place the files in the configured raw-data directory.

Run:

```bash
uv run python -m recsys.data.clean --config configs/data.yaml
```

```bash
uv run python -m recsys.data.split --config configs/data.yaml
```

### Train retrieval models

```bash
uv run python -m recsys.retrieval.popularity --config configs/popularity_2023.yaml
```

```bash
uv run python -m recsys.retrieval.itemcf --config configs/itemcf_2023.yaml
```

```bash
uv run python -m recsys.retrieval.train --config configs/two_tower_v3_logq_2023.yaml
```

### Build FAISS index

```bash
uv run python -m recsys.retrieval.faiss_index --config configs/faiss_2023.yaml
```

### Train ranking model

```bash
uv run python -m recsys.ranking.pipeline --config configs/ranker_2023.yaml
```

### Evaluate final test performance

```bash
uv run python -m recsys.ranking.evaluate --config configs/ranker_2023.yaml
```

The final evaluation metrics are saved to:

```text
results/video_games_2023/final_test_metrics.json
```

---

## 10. Reproducibility and Evaluation

The project uses a fixed random seed (`42`) for reproducible experiment setup.

Important evaluation practices include:

- Chronological rather than random interaction splitting.
- Retrieval models trained on retrieval training data.
- Ranking model trained separately on ranking training data.
- Validation used for model selection and early stopping.
- Held-out test data reserved for final evaluation.
- Candidate generation and feature construction use only historically available user interactions.

The reported benchmark metrics are based on offline experiments. Results can vary across hardware, library versions and execution environments.

---

## 11. Future Improvements

- Improve candidate retrieval recall.
- Explore sequential recommendation architectures.
- Experiment with richer item-content embeddings.
- Improve cold-start recommendation strategies.
- Evaluate recommendation diversity and novelty.
- Benchmark end-to-end serving latency and throughput.
- Explore online recommendation evaluation and feedback loops.

---

## 12. Acknowledgements

This repository builds upon the open-source foundation of:

[cez0729/two-stage-recommendation-system](https://github.com/cez0729/two-stage-recommendation-system)

The original project contributors are credited for their research and implementation. The original MIT license and copyright notice are preserved.

## License

This project retains the MIT License. See [LICENSE](LICENSE) for details.
