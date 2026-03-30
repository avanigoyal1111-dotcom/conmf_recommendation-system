# ConvMF: Convolutional Matrix Factorization for Document Context-Aware Recommendation

> Replication of Kim et al., RecSys 2016 — Recommendation Systems Mini Project

---

## 📌 Overview

This project replicates the paper:

**"Convolutional Matrix Factorization for Document Context-Aware Recommendation"**  
Donghyun Kim, Chanyoung Park, Jinoh Oh, Sungyoung Lee, Hwanjo Yu  
*ACM RecSys 2016*

The paper proposes **ConvMF** — a model that integrates a Convolutional Neural Network (CNN) into Probabilistic Matrix Factorization (PMF) to leverage contextual information from item documents, addressing the **data sparsity problem** in recommender systems.

All **5 models** from the paper are implemented and evaluated on the **MovieLens 10M** dataset.

---

## 📁 Repository Structure

```
├── RS_allmodels.ipynb       # Complete Google Colab notebook (all 5 models, 25 cells)
├── RS_MiniProject_Report.docx  # Full project report (problem, methodology, results)
└── README.md                # This file
```

---

## 🎯 Models Implemented

| # | Model | Description |
|---|-------|-------------|
| 1 | **PMF** | Probabilistic Matrix Factorization — ratings only baseline |
| 2 | **CTR** | Collaborative Topic Regression — LDA topics + PMF |
| 3 | **CDL** | Collaborative Deep Learning — SDAE neural document model + PMF |
| 4 | **ConvMF** | CNN + PMF with random word embedding initialization |
| 5 | **ConvMF+** | CNN + PMF with pre-trained GloVe word embeddings |

---

## 📊 Results on MovieLens 10M

| Model | Our Test RMSE | Paper RMSE | Difference |
|-------|:---:|:---:|:---:|
| PMF | 0.8295 | 0.8311 | −0.0016 ✅ |
| CTR | 0.8291 | 0.8275 | +0.0016 |
| CDL | 0.7983 | 0.8186 | −0.0203 ✅ |
| **ConvMF** | **0.7919** | **0.7958** | **−0.0039 ✅** |
| ConvMF+ | 0.8010 | 0.7930 | +0.0080 |

> ✅ Our **ConvMF result of 0.7919** is within **0.49%** of the paper's 0.7958 — successful replication!

> Lower RMSE = better rating prediction accuracy.

---

## 📂 Dataset

**MovieLens 10M** — publicly available at [grouplens.org](https://grouplens.org/datasets/movielens/10m/)

| Property | Value |
|----------|-------|
| Users | 69,878 |
| Movies | 10,677 |
| Ratings | 10,000,054 |
| Density | 1.3403% |
| Rating Scale | 0.5 – 5.0 |
| Train / Val / Test | 80% / 10% / 10% |

Since MovieLens 10M does not include plot summaries, pseudo-documents were built from **movie title + genre tags** following the paper's preprocessing pipeline (stop-word removal, TF-IDF scoring, top 8,000 vocabulary words).

---

## ⚙️ Model Architecture (ConvMF CNN)

```
Input: Movie document (300 tokens)
       ↓
Embedding Layer       [8001 × 200]
       ↓
Conv1D (window=3)     100 filters → GlobalMaxPool → 100 features
Conv1D (window=4)     100 filters → GlobalMaxPool → 100 features
Conv1D (window=5)     100 filters → GlobalMaxPool → 100 features
       ↓
Concatenate           → 300 features
       ↓
Dense (200, tanh) + Dropout (0.2)
       ↓
Dense (50, tanh)      → Document Latent Vector s_j
```

**Training (Coordinate Descent):**
```
Repeat until convergence:
  1. S ← CNN(W, X)         CNN inference for all items
  2. U ← closed-form       Eq. 7 — update user latent vectors
  3. V ← closed-form       Eq. 8 — update item latent vectors (ratings + CNN signal)
  4. W ← backpropagation   Eq. 9 — update CNN weights
```

---

## 🔧 Hyperparameters

| Parameter | Value |
|-----------|-------|
| Latent dimension k | 50 |
| Word embedding dim p | 200 |
| CNN window sizes | [3, 4, 5] |
| Filters per window | 100 |
| Dropout rate | 0.2 |
| CNN optimizer | RMSprop (lr=0.001) |
| Batch size | 128 |
| λU (ML-10M) | 10 |
| λV (ML-10M) | 100 |
| Max iterations | 200 (with early stopping) |

---

## 🚀 How to Run

### Prerequisites
- Google Account (for Google Colab)
- MovieLens 10M dataset zip: [download here](https://grouplens.org/datasets/movielens/10m/)

### Steps

**1. Open notebook in Google Colab**
```
File → Open notebook → Upload → RS_allmodels.ipynb
```

**2. Enable GPU**
```
Runtime → Change runtime type → Hardware accelerator → T4 GPU
```

**3. Run cells in order**

| Cells | Purpose |
|-------|---------|
| Cell 1–2 | Install libraries and imports |
| Cell 3 | Upload `ml-10m.zip` when prompted |
| Cell 4–8 | Extract, load, preprocess data, create splits |
| Cell 9–10 | Set hyperparameters, define PMF functions |
| Cell 11 | Train PMF (~53 min) |
| Cell 12 | Train CTR (~73 min) |
| Cell 13 | Train CDL (~74 min) |
| Cell 14–15 | Define CNN architecture and ConvMF loop |
| Cell 16 | Initialize results dict |
| Cell 17 | Train ConvMF (~35 min) |
| Cell 18 | Train ConvMF+ (~50 min) |
| Cell 19–25 | Results table, visualizations, demo, save |

> ⚠️ Total training time for all 5 models: **~5 hours** on T4 GPU

---

## 📈 Visualizations Generated

The notebook produces 5 sets of plots saved to `/content/`:

| File | Description |
|------|-------------|
| `training_curves_ml-10m.png` | Train & val RMSE per epoch for each model |
| `model_comparison.png` | Bar chart — our results vs paper values |
| `dataset_stats.png` | Rating distribution + ratings-per-item histogram |
| `val_rmse_overlay_ml-10m.png` | All 5 models' validation RMSE overlaid |
| `improvement_over_pmf_ml-10m.png` | % improvement of each model over PMF baseline |

---

## 💡 Key Findings

- **PMF vs CTR**: Nearly identical (0.8295 vs 0.8291) — LDA's bag-of-words model adds little value
- **CDL**: Significant improvement (0.7983) — neural document representation > topic modeling
- **ConvMF**: Best result (0.7919) — CNN captures contextual word order that LDA/SDAE cannot
- **ConvMF+**: 0.8010 — slightly underperformed due to using 50d GloVe instead of paper's 200d
- **ConvMF improvement over PMF**: **4.52%** — confirms document context helps in sparse settings

---

## 🔁 Reconnecting After Colab Disconnect

If runtime disconnects, re-run these cells (skip training cells 11–13):

```
Cell 2 → Cell 4 → Cell 5 → Cell 6 → Cell 7 → Cell 8
→ Cell 9 → Cell 10 → Cell 14 → Cell 15
→ Then initialize: ALL_RESULTS = {}; ALL_RESULTS['ml-10m'] = {}
→ Continue from Cell 17 (ConvMF training)
```

---

## 📚 References

1. Kim D., Park C., Oh J., Lee S., Yu H. *"Convolutional Matrix Factorization for Document Context-Aware Recommendation."* RecSys 2016.
2. Salakhutdinov R., Mnih A. *"Probabilistic Matrix Factorization."* NIPS 2008.
3. Wang C., Blei D. *"Collaborative Topic Modeling for Recommending Scientific Articles."* KDD 2011.
4. Wang H., Wang N., Yeung D. *"Collaborative Deep Learning for Recommender Systems."* KDD 2015.
5. Pennington J., Socher R., Manning C. *"GloVe: Global Vectors for Word Representation."* EMNLP 2014.
6. Harper F. M., Konstan J. A. *"The MovieLens Datasets: History and Context."* ACM TIIS 2015.

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19.0-orange)
![Keras](https://img.shields.io/badge/Keras-built--in-red)
![scikit-learn](https://img.shields.io/badge/scikit--learn-latest-green)
![Google Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-yellow)

| Library | Purpose |
|---------|---------|
| TensorFlow / Keras | CNN model (ConvMF, ConvMF+, CDL) |
| NumPy | Closed-form PMF updates |
| scikit-learn | LDA for CTR, TF-IDF vectorizer for CDL |
| NLTK | Stop word removal |
| Pandas | Data loading and manipulation |
| Matplotlib / Seaborn | Visualizations |

---

## 📝 License

This project is for academic purposes only as part of the Recommendation Systems course mini project.

---

*For questions about the implementation, refer to the detailed report in `RS_MiniProject_Report.docx`*
