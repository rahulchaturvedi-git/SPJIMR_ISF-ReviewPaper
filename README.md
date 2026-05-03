---
title: SPJIMR Review Paper Pipeline
emoji: 📊
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "6.14.0"
python_version: "3.10"
app_file: app.py
pinned: false
---

# Scientific Topic Modelling with SPECTER2

A research-grade web application for automated topic modelling of scientific papers using **SPECTER2 embeddings**, **UMAP**, **HDBSCAN**, and a **multi-agent AI Council** for label validation.

---

## 📐 Architecture Overview

```
CSV (Scopus) → Preprocessing → SPECTER2 Embeddings → UMAP (nD) → HDBSCAN Clustering
    → Top 3 Papers/Cluster → LLM Label Generation (3 approaches) → AI Council → Results
```

---

## 🗂️ Project Structure

```
topic_modelling_app/
├── preprocessing.py    # CSV loading, text cleaning, combined_text
├── embedding.py        # SPECTER2 embedding generation + disk cache
├── clustering.py       # UMAP + HDBSCAN + auto-tuning + top papers + metrics
├── labeling.py         # 3 LLM label generation strategies (Gemini/Groq)
├── ai_council.py       # Multi-agent label validation (3 agents + scoring)
├── app.py              # Gradio web application
├── utils.py            # Caching helpers, output builders, metrics reporter
├── requirements.txt    # Pinned dependencies
├── .env.example        # API key template
├── sample_data.csv     # 10-paper sample for testing
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone / Download

```bash
git clone <your-repo-url>
cd topic_modelling_app
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate       # Linux/macOS
venv\Scripts\activate          # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** First run will download the SPECTER2 model (~440 MB) from HuggingFace.  
> Subsequent runs use the local cache automatically.

### 4. Set API keys

```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY and/or GROQ_API_KEY
```

**Where to get free API keys:**
- **Gemini** (recommended): https://aistudio.google.com/app/apikey — `gemini-2.0-flash-lite` is free with generous limits
- **Groq** (fallback): https://console.groq.com — free tier with `llama-3.1-8b-instant`

### 5. Run the app

```bash
python app.py
```

Then open: http://localhost:7860

---

## 📄 Input Format

Your CSV must follow Scopus export format with at minimum these columns:

| Column | Description |
|--------|-------------|
| `Title` | Paper title (required) |
| `Abstract` | Paper abstract (used for embeddings) |
| `DOI` | Digital Object Identifier (required for deduplication/caching) |

Minimum recommended: **50 papers**. Best results: **200–5,000 papers**.

---

## ⚙️ Pipeline Details

### Step 1 — Preprocessing
- Combines `Title + Abstract` → `combined_text`
- Lowercases, removes extra whitespace, preserves domain terms (hyphens, slashes)

### Step 2 — SPECTER2 Embeddings
- Model: `allenai/specter2_base` (HuggingFace)
- Generates 768-dimensional CLS token embeddings
- Batched inference (CPU-friendly, GPU auto-detected)
- Results cached to `cache/embeddings_<hash>.pkl`

### Step 3 — UMAP
- Metric: cosine (appropriate for text embeddings)
- Default: `n_neighbors=15`, `min_dist=0.1`, `n_components=10`
- Also computes 2D projection for visualization

### Step 4 — HDBSCAN
- `min_cluster_size=10`, `max_cluster_size=60`, `metric=euclidean`
- Auto-tuning:
  - **Too few clusters (<15)**: reduces `min_cluster_size`, then re-tunes UMAP
  - **Too many clusters (>30)**: first re-runs HDBSCAN with higher `min_cluster_size`;
    falls back to centroid cosine merge (only if similarity > 0.6)
- Target: **15–30 final clusters**

### Step 5 — Top Papers
- 3 papers per cluster selected by minimum Euclidean distance to centroid

### Step 6 — Label Generation (3 LLM Approaches)
1. **Keyword-based**: Extracts keywords + unifies into a multi-topic label
2. **Academic descriptive**: Full title+abstract context → precise academic phrase
3. **Short concise**: 2–4 word label, uses `&` for multi-topic clusters

All approaches include the multi-topic instruction:
> *"If this cluster contains papers from multiple distinct subtopics, produce a compound label that explicitly includes the main subtopics (e.g., 'Reinforcement Learning & Knowledge Graphs')"*

### Step 7 — AI Council (Single-LLM Multi-Criteria)

This system uses **one LLM called three times**, each with a different scoring criterion.
It is NOT a multi-agent or multi-model system.

| Criterion | Evaluates | Weight |
|-----------|-----------|--------|
| Semantic Similarity | Label alignment with cluster content | 40% |
| Keyword Coverage | Key topics covered by label | 30% |
| Clarity & Academic Quality | Conciseness, meaningfulness, publication-readiness | 30% |

Final label = highest weighted-average score across 3 candidates.

### Step 8 — Output
- **Per-paper**: DOI, Title, Cluster ID, Cluster Label
- **Per-cluster**: Final label, 3 candidate labels, AI Council scores, top 3 papers, coherence

---

## 📊 Research Metrics

| Metric | Description |
|--------|-------------|
| Silhouette Score | Cluster separation quality (higher = better, range -1 to 1) |
| Cluster Coherence | Avg cosine similarity of papers to centroid per cluster |
| Label Confidence Score | Avg of 3 agent scores for the winning label |

---

## 🤗 Hugging Face Spaces Deployment

### 1. Create a Space

1. Go to https://huggingface.co/spaces
2. Click **"Create new Space"**
3. Choose:
   - **SDK**: Gradio
   - **Hardware**: CPU Basic (free) — GPU optional for faster embeddings

### 2. Upload files

```bash
# Install HF CLI
pip install huggingface_hub

# Login
huggingface-cli login

# Create and push
git init
git add .
git commit -m "Initial commit"
git remote add origin https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME
git push -u origin main
```

### 3. Set secrets (API keys)

In your Space settings → **"Repository secrets"**:
- `GEMINI_API_KEY` → your Gemini key
- `GROQ_API_KEY` → your Groq key

The app reads these via `os.getenv()` automatically.

### 4. Add a `README.md` with YAML front matter (for HF Spaces)

```yaml
---
title: Scientific Topic Modelling
emoji: 🔬
colorFrom: blue
colorTo: cyan
sdk: gradio
sdk_version: 4.37.0
app_file: app.py
pinned: false
---
```

---

## 🏎️ Performance Tips

- **Embeddings are cached** — re-running with the same CSV is fast
- **Labels are cached** — individual LLM calls cached to `cache/labels/` and `cache/council/`
- **CPU is fine** — embedding generation is batched; expect ~2–5 min for 1000 papers on CPU
- **GPU speedup** — if a CUDA GPU is available, it's auto-detected and used

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| `Missing columns: {'Title'}` | Check your CSV has exactly these columns (case-sensitive) |
| `No LLM API available` | Add `GEMINI_API_KEY` or `GROQ_API_KEY` to `.env` |
| Model download fails | Check internet connection; HuggingFace must be accessible |
| Too few clusters | Try a larger dataset (>200 papers) |
| LLM quota exceeded | Cached results prevent redundant calls; try again after quota reset |

---

## 📝 Citation

If you use this tool in research, please cite the SPECTER2 model:

```bibtex
@inproceedings{specter2_2023,
  title     = {SciRepEval: A Multi-Format Benchmark for Scientific Document Representations},
  author    = {Singh, Amanpreet and D'Arcy, Mike and Cohan, Arman and Downey, Doug and Feldman, Sergey},
  booktitle = {EMNLP},
  year      = {2023},
  url       = {https://aclanthology.org/2023.emnlp-main.527}
}
```
