# Introduction to Machine Learning (Hidden Markov Anomaly Detection)

**University:** Sharif University of Technology (SUT)  
**Department:** Electrical Engineering  

## Overview
This repository contains the code, figures, and final report for the **Introduction to Machine Learning** course project at Sharif University of Technology. The project investigates when sequence-aware anomaly detection outperforms fixed-vector baselines by comparing a classical **One-Class Support Vector Machine (OC-SVM)** against a simplified **Hidden Markov Anomaly Detection (HMAD)** framework.

### Methodology & Key Findings
- **OC-SVM Baselines:** Evaluates RBF-kernel `OneClassSVM` models across three fixed-length sequence encodings—flattened sequences (`100D`), global summary statistics (`5D`), and windowed summary statistics (`20D`)—with leak-free `StandardScaler` preprocessing and $\nu$-sensitivity sweeps.
- **Sequence Modeling & Viterbi Decoding:** Implements log-space Markov chain probability evaluation, two-state Gaussian-emission HMM sequence generation, and dynamic-programming Viterbi decoding ($\mathcal{O}(K^2 T)$) to prevent numerical underflow.
- **Simplified HMAD Pipeline:** Alternates between Viterbi hidden-path inference and OC-SVM retraining on a compact 6-dimensional joint feature map $\Psi(x, z) = [c_{11}, c_{12}, c_{21}, c_{22}, e_1, e_2]^\top$ combining normalized state transition counts and per-state mean emissions.
- **Benchmark vs. Persistent-Regime Extension:** Demonstrates that while all detectors tie at `1.000` ROC-AUC on i.i.d. Gaussian noise with shifted mean blocks (where HMAD still achieves superior calibration at $f(x)=0$ with $F_1 = 0.625$ vs. $0.339$ for flattened OC-SVM), HMAD decisively outperforms fixed-vector baselines (`0.876–1.000` vs. `0.207–0.711` ROC-AUC) when nominal sequences follow persistent Markov dynamics and anomalies alter temporal ordering (`shuffle` and `chatter` regimes).

---

## Repository Structure

| Directory | Contents | Description |
| :--- | :--- | :--- |
| [`./spec`](./spec) | `Project_IML_1405.pdf` | Official project specification, theoretical questions, and experimental protocol |
| [`./notebooks`](./notebooks) | `HMAD_project.ipynb`, `proj_notebook.ipynb` | End-to-end Python implementations for OC-SVM baselines, Viterbi decoding, HMAD loop, and extensions |
| [`./data`](./data) | `dna.csv` | Sequence dataset used in exploratory/bonus experiments |
| [`./figures`](./figures) | `*.png` | ROC curves and contamination sensitivity plots across feature representations |
| [`./report`](./report) | `report-1.pdf` | Full project report covering all theoretical answers, simulations, extensions, and bonus derivations |

---

## Tools & Environment
- **Language:** Python 3, Jupyter Notebook
- **Scientific & ML Stack:** NumPy, SciPy, scikit-learn (`OneClassSVM`, `StandardScaler`, `KMeans`, `roc_auc_score`), Matplotlib
