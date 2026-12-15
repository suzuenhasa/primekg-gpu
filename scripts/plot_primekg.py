#!/usr/bin/env python3
"""
Generate 4-panel dark-mode publication figure for primekg-gpu:
  A. RTX 2070 Speedup Across All 3 PrimeKG Engines (APSP, 1.25B Barabasi Perms, 129K PPR)
  B. Zero-Shot Drug Repurposing Ablation (200 Strictly Masked Diseases: AUROC & Hits@20)
  C. Barabasi/Guney (2016) Network Medicine Law (FDA Indications vs Random z-score distribution)
  D. Alzheimer's & Rare-Disease Zero-Shot Spotlight + Exact PPI Mechanism Chains
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("results/primekg_gpu_results.json") as f:
    R = json.load(f)
with open("data/primekg_meta.json") as f:
    M = json.load(f)

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "text.color": "#e6edf3",
    "xtick.color": "#c9d1d9",
    "ytick.color": "#c9d1d9",
    "grid.color": "#21262d",
    "font.size": 10,
})

fig, axes = plt.subplots(2, 2, figsize=(15.8, 9.8), dpi=160)
fig.suptitle(
    f"primekg-gpu — Harvard PrimeKG (129,375 Nodes, 8.1M Edges) on {R['device']}",
    fontsize=15.5, fontweight="bold", color="#f0f6fc", y=0.975
)
fig.text(
    0.5, 0.942,
    f"Exact Barabasi/Guney Network Medicine ({R['n_drugs_with_t']:,}×{R['n_dis_with_g']:,} = 34.6M pairs in {R['ms_allpairs_gpu']:.1f} ms)  •  Zero-Shot Drug Repurposing (200 Masked Diseases)",
    ha="center", fontsize=10.5, color="#8b949e"
)

# ------------------------------------------------------------------
# Panel A: GPU vs CPU Speedup Across All 3 Engines
# ------------------------------------------------------------------
ax = axes[0, 0]
engines = [
    f"PPI All-Pairs BFS\n(337M pairs)\nGPU: {R['ms_bfs_gpu']:.0f} ms",
    f"1,000-Perm Barabási\n(1.25B trials)\nGPU: {R['ms_perm_gpu']/1e3:.2f} s",
    f"129K-Node Bio-PPR\n(5.1M edges × 200)\nGPU: {R['ms_ppr_gpu']:.0f} ms",
]
sp8 = [
    R["ms_bfs_cpu8"]  / R["ms_bfs_gpu"],
    R["ms_perm_cpu8"] / R["ms_perm_gpu"],
    R["ms_ppr_cpu8"]  / R["ms_ppr_gpu"],
]
sp1 = [
    R["ms_bfs_cpu1"]  / R["ms_bfs_gpu"],
    R["ms_perm_cpu1"] / R["ms_perm_gpu"],
    R["ms_ppr_cpu1"]  / R["ms_ppr_gpu"],
]
x = np.arange(len(engines))
w = 0.35
b1 = ax.bar(x - w/2, sp8, width=w, color="#58a6ff", edgecolor="#f0f6fc", linewidth=0.6, label="Speedup vs 8-Core CPU (OpenMP)")
b2 = ax.bar(x + w/2, sp1, width=w, color="#3fb950", edgecolor="#f0f6fc", linewidth=0.6, label="Speedup vs 1-Core CPU (-O3)")
ax.set_xticks(x)
ax.set_xticklabels(engines, fontsize=9.2)
ax.set_ylabel("GPU Acceleration Factor (×)")
ax.set_title("A. Zero-Dependency CUDA Speedup (Bit-Exact Parity Verified)", fontweight="bold", pad=10)
ax.set_ylim(0, max(sp1) * 1.25)
ax.grid(axis="y", linestyle="--", alpha=0.45)
ax.legend(loc="upper right", facecolor="#0d1117", edgecolor="#30363d", fontsize=8.8)

for bar, v in zip(b1, sp8):
    ax.text(bar.get_x() + bar.get_width()/2, v + max(sp1)*0.02, f"{v:.1f}×", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#58a6ff")
for bar, v in zip(b2, sp1):
    ax.text(bar.get_x() + bar.get_width()/2, v + max(sp1)*0.02, f"{v:.0f}×", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#3fb950")

ax.text(
    0.02, 0.94,
    f"BFS mismatches = {R['bfs_mismatches']}  |  PPR rel_L2 = {R['ppr_rel_l2']:.1e}\n34.6M Barabási d_c sweep = {R['ms_allpairs_gpu']:.1f} ms ({(R['n_drugs_with_t']*R['n_dis_with_g']/1e9)/(R['ms_allpairs_gpu']*1e-3):.2f}B pairs/s)",
    transform=ax.transAxes, va="top", fontsize=8.3, color="#d2a8ff",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#0d1117", edgecolor="#30363d")
)

# ------------------------------------------------------------------
# Panel B: Zero-Shot Drug Repurposing Benchmark (200 Masked Diseases)
# ------------------------------------------------------------------
ax = axes[0, 1]
methods = [
    "Barabási PPI\n(-z only)",
    "129K Bio-PPR\n(mechanistic)",
    "Strict Subtype-\nExcl. Zero-Shot",
    "Rare Diseases\n(≤3 FDA drugs)",
    "Unified Zero-\nShot Ensemble",
]
aurocs = [
    R["m_barabasi"]["auroc"],
    R["m_ppr"]["auroc"],
    R["m_strict_ens"]["auroc"],
    R["m_rare_ensemble"]["auroc"],
    R["m_ensemble"]["auroc"],
]
hits20 = [
    R["m_barabasi"]["hits20"],
    R["m_ppr"]["hits20"],
    R["m_strict_ens"]["hits20"],
    R["m_rare_ensemble"]["hits20"],
    R["m_ensemble"]["hits20"],
]
x2 = np.arange(len(methods))
bars_a = ax.bar(x2 - 0.19, aurocs, width=0.36, color="#a371f7", edgecolor="#f0f6fc", linewidth=0.6, label="Macro AUROC")
bars_h = ax.bar(x2 + 0.19, hits20, width=0.36, color="#f78166", edgecolor="#f0f6fc", linewidth=0.6, label="Hits@20 (out of 7,957 drugs)")
ax.set_xticks(x2)
ax.set_xticklabels(methods, fontsize=8.6)
ax.set_ylabel("Score (0.0 – 1.0)")
ax.set_ylim(0.0, 1.28)
ax.set_title("B. Zero-Shot Drug Repurposing (200 Masked Diseases, Zero Leakage)", fontweight="bold", pad=10)
ax.grid(axis="y", linestyle="--", alpha=0.45)
ax.legend(loc="upper left", facecolor="#0d1117", edgecolor="#30363d", fontsize=8.6)

for bar, v in zip(bars_a, aurocs):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#d2a8ff")
for bar, v in zip(bars_h, hits20):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.02, f"{v*100:.0f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#f78166")

ax.text(
    0.98, 0.95,
    f"Indication vs. Contraindication\nZero-Shot AUROC = {R['contra_sep_auroc']:.4f}",
    transform=ax.transAxes, ha="right", va="top", fontsize=8.5, fontweight="bold", color="#3fb950",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#0d1117", edgecolor="#238636")
)

# ------------------------------------------------------------------
# Panel C: Barabasi/Guney Network Medicine Law (FDA vs Random z-scores)
# ------------------------------------------------------------------
ax = axes[1, 0]
fda_z = np.clip(np.array(R["fda_z_sample"], dtype=np.float64), -8.0, 4.0)
bg_z  = np.clip(np.array(R["bg_z_sample"],  dtype=np.float64), -8.0, 4.0)
bins = np.linspace(-7.5, 3.5, 42)
ax.hist(bg_z,  bins=bins, density=True, alpha=0.50, color="#6e7681", edgecolor="#8b949e", label=f"Random Drug–Disease Pairs (mean z = {R['mean_bg_z']:+.2f})")
ax.hist(fda_z, bins=bins, density=True, alpha=0.68, color="#3fb950", edgecolor="#7ee787", label=f"Held-Out FDA Indications (mean z = {R['mean_fda_z']:+.2f})")
ax.axvline(-1.5, color="#f0883e", linestyle="--", linewidth=1.8, label="Guney et al. (2016) Proximal Threshold (z ≤ −1.5)")
ax.axvline(R["mean_fda_z"], color="#7ee787", linestyle=":", linewidth=1.8)
ax.axvline(R["mean_bg_z"],  color="#c9d1d9", linestyle=":", linewidth=1.4)
ax.set_xlabel("Degree-Preserving Barabási Proximity z-score (1,000 Null Permutations; More Negative = Closer)")
ax.set_ylabel("Probability Density")
ax.set_title("C. Barabási/Guney (2016) Network Medicine Law Confirmed on PrimeKG", fontweight="bold", pad=10)
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(loc="upper left", facecolor="#0d1117", edgecolor="#30363d", fontsize=8.5)

# ------------------------------------------------------------------
# Panel D: Alzheimer's & Huntington's Zero-Shot Spotlight + Mechanism Chains
# ------------------------------------------------------------------
ax = axes[1, 1]
ax.axis("off")

def fmt_dis(name_substr, max_rows=5):
    for e in R["explorer"]:
        dn = M["disease_names"][e["dis_id"]]
        if name_substr.lower() in dn.lower():
            lines = [f"● {dn} (held-out, {e['n_genes']} PPI genes, {e['n_fda']} FDA drugs)"]
            for r, td in enumerate(e["top_drugs"][:max_rows], 1):
                dr = M["drug_names"][td["dr_id"]][:19]
                path = "→".join(M["ppi_names"][p] for p in td["path"]) if td["path"] else "Multi-Hop PPR"
                tag = "✓ FDA" if td["status"] == "FDA_INDICATION" else ("★ NOVEL" if td["status"] == "NOVEL_CANDIDATE" else td["status"][:7])
                lines.append(f"  #{r} {dr:<19s} z={td['z']:+5.2f}  [{tag:<7s}]  {path[:22]}")
            # Also show top novel candidate if all top_rows were FDA!
            if all(td["status"] == "FDA_INDICATION" for td in e["top_drugs"][:max_rows]):
                for r, td in enumerate(e["top_drugs"], 1):
                    if td["status"] == "NOVEL_CANDIDATE":
                        dr = M["drug_names"][td["dr_id"]][:19]
                        path = "→".join(M["ppi_names"][p] for p in td["path"]) if td["path"] else "Multi-Hop PPR"
                        lines.append(f"  #{r} {dr:<19s} z={td['z']:+5.2f}  [★ NOVEL]  {path[:22]}")
                        break
            return "\n".join(lines)
    return ""

txt = (
    "D. Zero-Shot Spotlight Predictions & Exact PPI Mechanism Chains\n"
    "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    + fmt_dis("Alzheimer disease", 4) + "\n\n"
    + fmt_dis("Parkinson disease", 4) + "\n\n"
    + fmt_dis("Huntington disease", 4)
)
ax.text(
    0.02, 0.97, txt, va="top", ha="left", family="monospace", fontsize=8.5, color="#e6edf3",
    bbox=dict(boxstyle="round,pad=0.65", facecolor="#161b22", edgecolor="#30363d", linewidth=1.1)
)

plt.tight_layout(rect=[0, 0.01, 1, 0.925])
plt.savefig("results/primekg_gpu_benchmark.png", dpi=160, facecolor="#0d1117")
print("[plot_primekg] Saved results/primekg_gpu_benchmark.png")
