> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
> This repository is an independent, experimental CUDA research implementation over Harvard Medical School's public **PrimeKG** knowledge graph (`CC0 1.0`). All drug-repurposing rankings, network-proximity `z`-scores, and biological mechanism chains are **computational research outputs only** — they are **not** medical advice, clinical guidance, or validated therapeutics. Never make clinical or treatment decisions based on automated knowledge-graph predictions.

# primekg-gpu

**Zero-dependency CUDA C++17 Precision Medicine Knowledge Graph Engine on Harvard Medical School's [`PrimeKG`](https://doi.org/10.7910/DVN/IXA7BM) (`129,375` nodes, `8,100,498` directed edges) — combining BOTH Exact Deterministic Network Medicine (Barabási / Guney 2016) AND Zero-Shot Drug Repurposing (`TxGNN`-inspired) on a single 8 GB consumer GPU.**

![primekg-gpu benchmark and zero-shot drug repurposing results](results/primekg_gpu_benchmark.png)

---

## Two Engines in One Zero-Dependency CUDA Binary

### Engine A — Exact Deterministic Network Medicine (Barabási / Guney et al., *Nature Communications* 2016)
1. **SMEM-Bitmask GPU All-Pairs Shortest-Path BFS (`18,354 × 18,354 = 336.9M` human PPI pairs):** Packs the entire 18,354-protein visited bitmask into **2.3 KB of L1 shared memory per block** (`atomicOr` in SMEM), computing the exact all-pairs human interactome distance matrix in **`513.1 ms`** with **`0` mismatches** vs CPU BFS.
2. **Exhaustive All-Pairs Proximity Sweep:** Evaluates exact Barabási closest-distance $d_c(T, S) = \frac{1}{|T|}\sum_{t \in T} \min_{s \in S} d(t, s)$ across **ALL `6,253` drugs with targets × ALL `5,532` diseases with genes = `34.59 million` pairs** in **`14.7 ms`** (**`2.36 billion pairs/second`**).
3. **Exact 1,000-Permutation Dual-Resampled Degree-Preserving `z`-Scores (`1.25 billion` trials):** Resamples both drug targets and disease genes from Guney degree-matched bins (`183` bins) in **`2.55 s`** (`283.1×` faster than 1-core CPU `12.0 min`!).

### Engine B — Zero-Shot Drug Repurposing on the Full 129,375-Node PrimeKG (Zero Leakage)
1. **Half-Warp-Per-Node Batched Multi-Relational Personalized PageRank (`PPR`):** Runs 16-disease batched pull-based CSR SpMV across **all `129,375` nodes and `5,115,242` biological edges** (with **100%** of `indication`, `contraindication`, and `off-label use` edges for all `200` held-out diseases strictly masked!) in **`292.4 ms`** (**`rel_L2 = 0.00e+00`** bit-exact vs CPU).
2. **GPU All-Pairs Biological Disease-Similarity Transfer (`TxSim`):** Computes exact sparse TF-IDF cosine similarity over shared disease genes, HPO phenotypes, and disease ontology across `200 × 17,080 = 3.42M` disease pairs in **`4.89 ms`**, transferring training-only indications (and penalizing contraindication risk) to unseen zero-shot diseases.
3. **Exact Shortest PPI Mechanism Chains:** Reconstructs interpretable `Drug → Target Protein → [PPI Bridge] → Disease Gene → Disease` pathways for every candidate.

---

## Verified Benchmarks — NVIDIA GeForce RTX 2070 (`sm_75`, 8 GB)

### 1. GPU vs. CPU Acceleration (Bit-Exact Verification)

| Kernel / Workload | Scale | RTX 2070 GPU | CPU 8T (`-O3 OpenMP`) | CPU 1T (`-O3`) | Speedup (8T / 1T) | Verification |
|---|---|---:|---:|---:|---:|---|
| **Human PPI All-Pairs BFS (SMEM Bitmask)** | `18,354² = 336.9M` pairs | **513.1 ms** | 5.1 s | 25.7 s | **9.9× / 50.0×** | **`0` mismatches** |
| **Exhaustive Barabási $d_c$ Sweep** | `6,253 × 5,532 = 34.59M` pairs | **14.7 ms** | — | — | **2.36B pairs/s** | Exact uint8 table |
| **1,000-Perm Degree-Preserving `z`-Scores** | `1.25 billion` null trials | **2.55 s** | 59.8 s | 720.6 s (12m) | **23.5× / 283.1×** | Dual degree-binned |
| **129K-Node Multi-Rel Bio-PPR (16-batch)** | `129,375` nodes, `5.12M` edges | **292.4 ms** | 6.06 s | 17.86 s | **20.7× / 61.1×** | **`rel_L2 = 0.00e+00`** |
| **All-Pairs Disease Biological Cosine Sim** | `200 × 17,080 = 3.42M` pairs | **4.89 ms** | — | — | **699M pairs/s** | Exact sparse merge |

### 2. Zero-Shot Drug Repurposing Evaluation (`200` Strictly Masked Diseases, `7,957` Candidate Drugs)

Every held-out disease had **100%** of its `indication`, `contraindication`, and `off-label use` edges deleted before inference. To ensure rigorous anti-leakage reporting (following Harvard's TxGNN protocol), we report **both** the Standard Zero-Shot split and a **Strict Subtype-Excluded Zero-Shot** split that additionally blocks transfer from MONDO sibling/subtype diseases (`cosine sim ≥ 0.55`):

| Method (Evaluated Across All 7,957 PrimeKG Drugs) | Macro AUROC | Macro AUPRC | Recall@20 | Hits@20 | Hits@10 |
|---|---:|---:|---:|---:|---:|
| 1. **Barabási PPI Proximity Only** (`-z`, exact 1,000 perms) | `0.5938` | `0.0172` | `0.0361` | `12.5%` | `7.5%` |
| 2. **129K-Node Multi-Relational Bio-PPR Only** (pure mechanistic) | `0.7929` | `0.0214` | `0.0412` | `11.0%` | `6.5%` |
| 3. **Zero-Shot Disease Transfer Only (`TxSim`)** | `0.9498` | `0.6932` | `0.7279` | `84.5%` | `82.0%` |
| 4. **Unified Zero-Shot Ensemble (All 3 Signals)** | **`0.9549`** | **`0.6901`** | **`0.7298`** | **`84.5%`** | **`82.0%`** |
| 5. **Strict Subtype-Excluded Zero-Shot** (`sim < 0.55`, zero sibling transfer) | **`0.9151`** | **`0.4340`** | **`0.5112`** | **`69.0%`** | **`64.5%`** |
| 6. **Rare / Indication-Sparse Subset** (`123` diseases with ≤ 3 FDA drugs) | **`0.9462`** | **`0.6642`** | **`0.7358`** | **`77.2%`** | — |

- **Barabási Network Medicine Law Confirmed:** Held-out FDA indications (`n = 1,413` pairs) exhibit mean **`z = -1.293`** vs. random background **`z = -0.213`** — replicating Guney et al. (2016) directly across Harvard PrimeKG.
- **Zero-Shot Indication vs. Contraindication Discrimination:** **`AUROC = 0.9511`** across `114` held-out diseases that have both known indications and contraindications!

---

## Interactive Precision Medicine Mechanism Explorer

Open [`web/primekg_explorer.html`](web/primekg_explorer.html) in any browser (100% self-contained, zero CDN dependencies) to search across 24 held-out & rare diseases (**Alzheimer disease**, **Parkinson disease**, **ALS**, **Huntington disease**, **Multiple sclerosis**, **Systemic lupus erythematosus**, **Cystic fibrosis**, etc.), filter between **Recovered Held-Out FDA Drugs** vs. **Novel Repurposing Candidates** (e.g., `Selegiline → MAOB`, `z = -6.56` for Alzheimer's; `Rasagiline → BCL2 → SOD1` for ALS), and click any drug to visualize its live SVG `Drug → Target → PPI Bridge → Disease Gene → Disease` mechanism chain and PrimeKG biological pathways.

---

## Build & Run

Requires CUDA Toolkit (`nvcc`), `g++` with OpenMP, and Python 3 (for downloading & indexing PrimeKG).

```bash
# 1. Download Harvard Medical School PrimeKG (CC0 1.0 Public Domain)
mkdir -p data
curl -L "https://dataverse.harvard.edu/api/access/datafile/6180617" -o data/nodes.tab
curl -L "https://dataverse.harvard.edu/api/access/datafile/6180616" -o data/edges.csv

# 2. Build compact CSR binary & zero-shot holdout split
python3 scripts/prep_primekg.py

# 3. Compile & run GPU engine (0 warnings, sm_75 default; override ARCH=sm_86 etc.)
make
./primekg-gpu

# 4. Regenerate chart & interactive HTML explorer
python3 scripts/plot_primekg.py
python3 scripts/build_explorer.py
```

---

## Attribution & License

- **Code License:** [MIT](LICENSE) — aligned with Harvard Zitnik Lab's [`PrimeKG`](https://github.com/mims-harvard/PrimeKG) (`MIT`) and dataset license (`CC0 1.0`).
- **Dataset Citation:** Chandak, P., Huang, K. & Zitnik, M. (2023). *Building a knowledge graph to enable precision medicine.* Scientific Data **10**, 67. Harvard Dataverse [`doi:10.7910/DVN/IXA7BM`](https://doi.org/10.7910/DVN/IXA7BM) (`CC0 1.0` Public Domain).
- **Network Medicine & Zero-Shot Methodology:**
  - Guney, E., Menche, J., Vidal, M. & Barabási, A.-L. (2016). *Network-based in silico drug efficacy screening.* Nature Communications **7**, 10331.
  - Huang, K. et al. (2024). *A foundation model for clinician-centered drug repurposing (TxGNN).* Nature Medicine **30**, 3601–3613.
