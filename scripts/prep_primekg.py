#!/usr/bin/env python3
"""
Parse Harvard Medical School PrimeKG (nodes.tab + edges.csv, CC0 1.0)
into a compact zero-copy binary CSR package (data/primekg_csr.bin) +
metadata JSON (data/primekg_meta.json) for primekg-gpu.

Builds:
  1. Human PPI interactome CSR (compact 0..n_ppi-1 protein IDs + degree bins for Barabasi/Guney 2016)
  2. Drug -> PPI targets & Disease -> PPI genes mappings
  3. Full 129,375-node Multi-Relational PrimeKG CSR (STRICTLY MASKED for zero-shot holdout diseases!)
  4. Ground-truth FDA indication, contraindication, and off-label edge lists (split into train vs zero-shot holdout)
  5. Disease biological feature CSR (genes + phenotypes + disease-disease ontology) for GPU zero-shot transfer
"""
import csv
import json
import struct
import time
import numpy as np
from collections import defaultdict

t0 = time.time()
print("[prep_primekg] Loading data/nodes.tab...")

node_name = []
node_type = []
node_id_str = []
type_to_code = {}
node_type_code = []

with open("data/nodes.tab", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        idx = int(row["node_index"])
        assert idx == len(node_name), f"Non-contiguous node_index {idx}"
        nt = row["node_type"]
        if nt not in type_to_code:
            type_to_code[nt] = len(type_to_code)
        node_name.append(row["node_name"])
        node_type.append(nt)
        node_type_code.append(type_to_code[nt])
        node_id_str.append(row["node_id"])

N_NODES = len(node_name)
print(f"[prep_primekg] Loaded {N_NODES:,} nodes in {time.time()-t0:.2f}s")

# Map drugs, diseases, proteins
drug_nodes = [i for i, t in enumerate(node_type) if t == "drug"]
dis_nodes  = [i for i, t in enumerate(node_type) if t == "disease"]
prot_nodes = [i for i, t in enumerate(node_type) if t == "gene/protein"]
drug_to_local = {g: i for i, g in enumerate(drug_nodes)}
dis_to_local  = {g: i for i, g in enumerate(dis_nodes)}

print(f"[prep_primekg] Drugs: {len(drug_nodes):,} | Diseases: {len(dis_nodes):,} | Proteins: {len(prot_nodes):,}")

# Relation weights for Multi-Relational Biological PPR
# NOTE: indication / contraindication / off-label use are excluded from the diffusion graph for holdout
# (and we keep ONLY biological/mechanistic edges in the PPR graph to guarantee 100% mechanistic diffusion!)
REL_WEIGHTS = {
    "drug_protein":                3.0,
    "disease_protein":             3.0,
    "protein_protein":             1.5,
    "pathway_protein":             1.8,
    "disease_phenotype_positive":  1.6,
    "disease_disease":             2.2,
    "phenotype_protein":           1.4,
    "bioprocess_protein":          0.9,
    "molfunc_protein":             0.8,
    "cellcomp_protein":            0.5,
    "drug_effect":                 0.8,
    "phenotype_phenotype":         0.7,
    "pathway_pathway":             0.9,
    "anatomy_protein_present":     0.15,
}
# Note: we intentionally omit drug_drug (2.67M dense noisy interaction edges) from mechanistic PPR
# and strictly mask ALL indication / contraindication / off-label edges for holdout diseases!

print("[prep_primekg] Streaming data/edges.csv (8.1M directed rows)...")
t1 = time.time()

ppi_adj = defaultdict(set)
drug_targets_global = defaultdict(set)
dis_genes_global = defaultdict(set)
dis_pheno_global = defaultdict(set)
dis_dis_global = defaultdict(set)
drug_effects_global = defaultdict(set)

indication_pairs = set()       # (drug_local, dis_local)
contraind_pairs  = set()       # (drug_local, dis_local)
offlabel_pairs   = set()       # (drug_local, dis_local)

# Biological PPR edges (we'll build CSR after collecting)
ppr_src = []
ppr_dst = []
ppr_wt  = []

# Also track protein -> pathway names for interpretable mechanism explanations
prot_pathways = defaultdict(list)

with open("data/edges.csv", "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    header = next(reader)
    for rel, drel, xs, ys in reader:
        x = int(xs)
        y = int(ys)

        if rel == "protein_protein":
            if x != y:
                ppi_adj[x].add(y)
        elif rel == "drug_protein":
            if x in drug_to_local:
                drug_targets_global[drug_to_local[x]].add(y)
            elif y in drug_to_local:
                drug_targets_global[drug_to_local[y]].add(x)
        elif rel == "disease_protein":
            if x in dis_to_local:
                dis_genes_global[dis_to_local[x]].add(y)
            elif y in dis_to_local:
                dis_genes_global[dis_to_local[y]].add(x)
        elif rel == "disease_phenotype_positive":
            if x in dis_to_local:
                dis_pheno_global[dis_to_local[x]].add(y)
            elif y in dis_to_local:
                dis_pheno_global[dis_to_local[y]].add(x)
        elif rel == "disease_disease":
            if x in dis_to_local and y in dis_to_local and x != y:
                dis_dis_global[dis_to_local[x]].add(dis_to_local[y])
        elif rel == "drug_effect":
            if x in drug_to_local:
                drug_effects_global[drug_to_local[x]].add(y)
            elif y in drug_to_local:
                drug_effects_global[drug_to_local[y]].add(x)
        elif rel == "pathway_protein":
            if node_type[x] == "gene/protein" and node_type[y] == "pathway":
                if len(prot_pathways[x]) < 4:
                    prot_pathways[x].append(node_name[y])
        elif rel == "indication":
            if x in drug_to_local and y in dis_to_local:
                indication_pairs.add((drug_to_local[x], dis_to_local[y]))
            elif y in drug_to_local and x in dis_to_local:
                indication_pairs.add((drug_to_local[y], dis_to_local[x]))
        elif rel == "contraindication":
            if x in drug_to_local and y in dis_to_local:
                contraind_pairs.add((drug_to_local[x], dis_to_local[y]))
            elif y in drug_to_local and x in dis_to_local:
                contraind_pairs.add((drug_to_local[y], dis_to_local[x]))
        elif rel == "off-label use":
            if x in drug_to_local and y in dis_to_local:
                offlabel_pairs.add((drug_to_local[x], dis_to_local[y]))
            elif y in drug_to_local and x in dis_to_local:
                offlabel_pairs.add((drug_to_local[y], dis_to_local[x]))

        w = REL_WEIGHTS.get(rel, 0.0)
        if w > 0.0:
            ppr_src.append(x)
            ppr_dst.append(y)
            ppr_wt.append(w)

print(f"[prep_primekg] Parsed edges in {time.time()-t1:.2f}s:")
print(f"  PPI proteins with edges : {len(ppi_adj):,}")
print(f"  FDA indications (pairs) : {len(indication_pairs):,}")
print(f"  Contraindications       : {len(contraind_pairs):,}")
print(f"  Off-label uses          : {len(offlabel_pairs):,}")
print(f"  Biological PPR edges    : {len(ppr_src):,}")

# ------------------------------------------------------------------
# 1. Compact PPI Interactome (0 .. N_PPI-1) + Degree-Preserving Bins
# ------------------------------------------------------------------
ppi_global_ids = sorted(ppi_adj.keys())
global_to_ppi = {g: i for i, g in enumerate(ppi_global_ids)}
N_PPI = len(ppi_global_ids)

ppi_row_ptr = np.zeros(N_PPI + 1, dtype=np.int32)
ppi_col_idx_list = []
ppi_deg = np.zeros(N_PPI, dtype=np.int32)
for i, g in enumerate(ppi_global_ids):
    nbrs = sorted(global_to_ppi[v] for v in ppi_adj[g] if v in global_to_ppi)
    ppi_deg[i] = len(nbrs)
    ppi_col_idx_list.extend(nbrs)
    ppi_row_ptr[i + 1] = len(ppi_col_idx_list)
ppi_col_idx = np.array(ppi_col_idx_list, dtype=np.int32)

# Guney et al. (2016) degree-preserving bins: sort proteins by degree, chunk into bins of >= 100 proteins
order_deg = np.argsort(ppi_deg, kind="mergesort")
BIN_SIZE = 100
N_BINS = max(1, N_PPI // BIN_SIZE)
ppi_bin_id = np.zeros(N_PPI, dtype=np.int32)
bin_offsets = np.zeros(N_BINS + 1, dtype=np.int32)
bin_nodes = np.zeros(N_PPI, dtype=np.int32)
cur = 0
for b in range(N_BINS):
    start = (b * N_PPI) // N_BINS
    end   = ((b + 1) * N_PPI) // N_BINS
    chunk = order_deg[start:end]
    bin_offsets[b] = cur
    for p in chunk:
        ppi_bin_id[p] = b
        bin_nodes[cur] = p
        cur += 1
bin_offsets[N_BINS] = cur
print(f"[prep_primekg] PPI compact graph: {N_PPI:,} proteins, {len(ppi_col_idx):,} directed edges, {N_BINS} degree bins")

# Compact Drug -> PPI targets and Disease -> PPI genes
N_DRUGS = len(drug_nodes)
N_DIS   = len(dis_nodes)

drug_t_ptr = np.zeros(N_DRUGS + 1, dtype=np.int32)
drug_t_idx = []
for d in range(N_DRUGS):
    ts = sorted(global_to_ppi[g] for g in drug_targets_global.get(d, ()) if g in global_to_ppi)
    drug_t_idx.extend(ts)
    drug_t_ptr[d + 1] = len(drug_t_idx)
drug_t_idx = np.array(drug_t_idx, dtype=np.int32)

dis_g_ptr = np.zeros(N_DIS + 1, dtype=np.int32)
dis_g_idx = []
for s in range(N_DIS):
    gs = sorted(global_to_ppi[g] for g in dis_genes_global.get(s, ()) if g in global_to_ppi)
    dis_g_idx.extend(gs)
    dis_g_ptr[s + 1] = len(dis_g_idx)
dis_g_idx = np.array(dis_g_idx, dtype=np.int32)

n_drugs_with_t = int(np.sum(np.diff(drug_t_ptr) > 0))
n_dis_with_g   = int(np.sum(np.diff(dis_g_ptr) > 0))
print(f"[prep_primekg] Drugs w/ PPI targets: {n_drugs_with_t:,} | Diseases w/ PPI genes: {n_dis_with_g:,}")

# ------------------------------------------------------------------
# 2. Strict Zero-Shot Holdout Split (200 Diseases with FDA Indications + Biological Context!)
# ------------------------------------------------------------------
dis_to_ind = defaultdict(set)
dis_to_con = defaultdict(set)
dis_to_off = defaultdict(set)
for dr, di in indication_pairs: dis_to_ind[di].add(dr)
for dr, di in contraind_pairs:  dis_to_con[di].add(dr)
for dr, di in offlabel_pairs:   dis_to_off[di].add(dr)

# Spotlight diseases to include in holdout & interactive explorer
SPOTLIGHT_QUERIES = [
    "Alzheimer disease",
    "Parkinson disease",
    "amyotrophic lateral sclerosis",
    "Huntington disease",
    "multiple sclerosis",
    "systemic lupus erythematosus",
    "rheumatoid arthritis",
    "type 2 diabetes mellitus",
    "schizophrenia",
    "epilepsy",
    "asthma",
    "psoriasis",
    "Crohn disease",
    "hypertension",
    "breast cancer",
    "cystic fibrosis",
]

name_to_dis = {}
for di, g in enumerate(dis_nodes):
    nm = node_name[g].strip()
    low = nm.lower()
    if low not in name_to_dis:
        name_to_dis[low] = di

spotlight_dis = []
for q in SPOTLIGHT_QUERIES:
    ql = q.lower()
    found = name_to_dis.get(ql, None)
    if found is None:
        # fallback substring match with max indications + genes
        cands = [di for di, g in enumerate(dis_nodes) if ql in node_name[g].lower()]
        if cands:
            cands.sort(key=lambda d: (len(dis_to_ind[d]) > 0, len(dis_genes_global[d]), len(dis_to_ind[d])), reverse=True)
            found = cands[0]
    if found is not None and found not in spotlight_dis:
        spotlight_dis.append(found)

print(f"[prep_primekg] Matched {len(spotlight_dis)} spotlight diseases:")
for di in spotlight_dis:
    print(f"  [{di:5d}] {node_name[dis_nodes[di]]:38s} | genes={len(dis_genes_global[di]):3d} | ppi={dis_g_ptr[di+1]-dis_g_ptr[di]:3d} | ind={len(dis_to_ind[di]):3d} | contra={len(dis_to_con[di]):3d}")

# Eligible zero-shot benchmark diseases: have >= 1 FDA indication with a PPI target, >= 2 PPI disease genes
rng = np.random.default_rng(42)
eligible = []
for di in range(N_DIS):
    if (dis_g_ptr[di+1] - dis_g_ptr[di]) >= 2 and len(dis_to_ind[di]) >= 1:
        # require at least 1 indicated drug to have >= 1 PPI target so Barabasi & PPR are fairly comparable
        if any((drug_t_ptr[dr+1] - drug_t_ptr[dr]) > 0 for dr in dis_to_ind[di]):
            eligible.append(di)

# Build 200-disease Zero-Shot Holdout Set:
#   - Include eligible spotlight diseases
#   - Fill remaining with a balanced mix of rare/indication-sparse (1..3 FDA drugs) and multi-indication diseases!
holdout_set = []
for di in spotlight_dis:
    if di in eligible and di not in holdout_set:
        holdout_set.append(di)

rare_pool  = [d for d in eligible if d not in holdout_set and 1 <= len(dis_to_ind[d]) <= 3]
other_pool = [d for d in eligible if d not in holdout_set and len(dis_to_ind[d]) > 3]
rng.shuffle(rare_pool)
rng.shuffle(other_pool)

target_rare = min(len(rare_pool), 120)
holdout_set.extend(rare_pool[:target_rare])
need = max(0, 200 - len(holdout_set))
holdout_set.extend(other_pool[:need])
holdout_set = holdout_set[:200]
holdout_lookup = set(holdout_set)
n_rare_holdout = sum(1 for d in holdout_set if len(dis_to_ind[d]) <= 3)
print(f"[prep_primekg] Zero-Shot Holdout: {len(holdout_set)} diseases ({n_rare_holdout} rare/sparse <=3 FDA indications; total eligible={len(eligible):,})")

# Also include any non-eligible spotlight diseases (e.g., Huntington / ALS if 0 FDA indications) in explorer list
explorer_dis = list(spotlight_dis)
for d in holdout_set:
    if len(explorer_dis) >= 24:
        break
    if d not in explorer_dis and len(dis_to_ind[d]) <= 3:
        explorer_dis.append(d)

# ------------------------------------------------------------------
# 3. Build Full 129,375-Node Weighted Biological PPR CSR (Column/Row Normalized!)
# ------------------------------------------------------------------
print("[prep_primekg] Building full 129,375-node biological PPR CSR (ZERO holdout treatment edges)...")
ppr_src_arr = np.array(ppr_src, dtype=np.int32)
ppr_dst_arr = np.array(ppr_dst, dtype=np.int32)
ppr_wt_arr  = np.array(ppr_wt,  dtype=np.float32)

# Sort by destination (or source; PrimeKG edges are symmetric undirected, so transpose == self!)
# We want pull-based SpMV: y[dst] = sum_{(src->dst)} P[src->dst] * x[src], where P[src->dst] = w(src,dst) / out_deg_w(src)
out_w = np.zeros(N_NODES, dtype=np.float64)
np.add.at(out_w, ppr_src_arr, ppr_wt_arr)
out_w = np.maximum(out_w, 1e-12)
ppr_prob = (ppr_wt_arr / out_w[ppr_src_arr]).astype(np.float32)

# Sort by dst for coalesced pull-based SpMV (zero atomics on GPU!)
order_dst = np.argsort(ppr_dst_arr, kind="mergesort")
ppr_dst_s = ppr_dst_arr[order_dst]
ppr_src_s = ppr_src_arr[order_dst]
ppr_val_s = ppr_prob[order_dst]

ppr_row_ptr = np.zeros(N_NODES + 1, dtype=np.int32)
counts = np.bincount(ppr_dst_s, minlength=N_NODES)
np.cumsum(counts, out=ppr_row_ptr[1:])
print(f"[prep_primekg] Full biological PPR CSR: {N_NODES:,} nodes, {len(ppr_src_s):,} directed edges")

# ------------------------------------------------------------------
# 4. Disease Biological Feature CSR (Genes + HPO Phenotypes + Disease Ontology)
#    for GPU Zero-Shot All-Pairs Disease-Similarity Transfer!
# ------------------------------------------------------------------
# Feature ID space: directly global node_index (0 .. N_NODES-1) with TF-IDF-like inverse-frequency weights!
feat_df = defaultdict(int)
dis_feats = []
for di in range(N_DIS):
    fmap = {}
    for g in dis_genes_global.get(di, ()):
        fmap[g] = 2.0  # shared causal gene = strong biological signal
    for p in dis_pheno_global.get(di, ()):
        fmap[p] = max(fmap.get(p, 0.0), 1.2)  # shared HPO phenotype
    for d2 in dis_dis_global.get(di, ()):
        fmap[dis_nodes[d2]] = max(fmap.get(dis_nodes[d2], 0.0), 1.8)  # disease ontology neighbor
    fmap[dis_nodes[di]] = 1.8  # self-ontology match with neighbors that point here
    dis_feats.append(fmap)
    for k in fmap:
        feat_df[k] += 1

df_row_ptr = np.zeros(N_DIS + 1, dtype=np.int32)
df_col_idx = []
df_val     = []
for di in range(N_DIS):
    fmap = dis_feats[di]
    items = sorted(fmap.items())
    vals = []
    for k, base_w in items:
        idf = np.log(1.0 + N_DIS / (1.0 + feat_df[k]))
        vals.append(base_w * idf)
    norm = float(np.sqrt(sum(v*v for v in vals))) if vals else 1.0
    for (k, _), v in zip(items, vals):
        df_col_idx.append(k)
        df_val.append(v / max(norm, 1e-12))
    df_row_ptr[di + 1] = len(df_col_idx)
df_col_idx = np.array(df_col_idx, dtype=np.int32)
df_val     = np.array(df_val, dtype=np.float32)

# Training-only indication & contraindication lists (STRICTLY excluding ALL holdout diseases!)
train_ind_dr, train_ind_di = [], []
hold_ind_dr,  hold_ind_di  = [], []
for dr, di in sorted(indication_pairs):
    if di in holdout_lookup:
        hold_ind_dr.append(dr); hold_ind_di.append(di)
    else:
        train_ind_dr.append(dr); train_ind_di.append(di)

train_con_dr, train_con_di = [], []
hold_con_dr,  hold_con_di  = [], []
for dr, di in sorted(contraind_pairs):
    if di in holdout_lookup:
        hold_con_dr.append(dr); hold_con_di.append(di)
    else:
        train_con_dr.append(dr); train_con_di.append(di)

off_dr, off_di = [], []
for dr, di in sorted(offlabel_pairs):
    off_dr.append(dr); off_di.append(di)

print(f"[prep_primekg] Train indications: {len(train_ind_dr):,} | Holdout (ZERO-SHOT) indications: {len(hold_ind_dr):,}")
print(f"[prep_primekg] Train contra     : {len(train_con_dr):,} | Holdout contra                 : {len(hold_con_dr):,}")

# ------------------------------------------------------------------
# 5. Write Compact Binary CSR Package (data/primekg_csr.bin)
# ------------------------------------------------------------------
with open("data/primekg_csr.bin", "wb") as f:
    header_ints = [
        0x504B4731,          # magic "PKG1"
        N_NODES,
        N_DRUGS,
        N_DIS,
        N_PPI,
        len(ppi_col_idx),
        N_BINS,
        len(drug_t_idx),
        len(dis_g_idx),
        len(ppr_src_s),
        len(df_col_idx),
        len(holdout_set),
        len(explorer_dis),
        len(train_ind_dr),
        len(hold_ind_dr),
        len(train_con_dr),
        len(hold_con_dr),
        len(off_dr),
    ]
    f.write(struct.pack(f"<{len(header_ints)}i", *header_ints))

    def warr(arr, dtype):
        a = np.ascontiguousarray(arr, dtype=dtype)
        f.write(a.tobytes())

    warr(drug_nodes, np.int32)
    warr(dis_nodes, np.int32)
    warr(ppi_global_ids, np.int32)
    warr(ppi_row_ptr, np.int32)
    warr(ppi_col_idx, np.int32)
    warr(ppi_bin_id, np.int32)
    warr(bin_offsets, np.int32)
    warr(bin_nodes, np.int32)
    warr(drug_t_ptr, np.int32)
    warr(drug_t_idx, np.int32)
    warr(dis_g_ptr, np.int32)
    warr(dis_g_idx, np.int32)
    warr(ppr_row_ptr, np.int32)
    warr(ppr_src_s, np.int32)
    warr(ppr_val_s, np.float32)
    warr(df_row_ptr, np.int32)
    warr(df_col_idx, np.int32)
    warr(df_val, np.float32)
    warr(holdout_set, np.int32)
    warr(explorer_dis, np.int32)
    warr(train_ind_dr, np.int32); warr(train_ind_di, np.int32)
    warr(hold_ind_dr,  np.int32); warr(hold_ind_di,  np.int32)
    warr(train_con_dr, np.int32); warr(train_con_di, np.int32)
    warr(hold_con_dr,  np.int32); warr(hold_con_di,  np.int32)
    warr(off_dr,       np.int32); warr(off_di,       np.int32)

# Save compact metadata JSON (names & pathways for human-readable mechanism chains)
meta = {
    "n_nodes": N_NODES,
    "n_drugs": N_DRUGS,
    "n_diseases": N_DIS,
    "n_ppi": N_PPI,
    "n_ppr_edges": len(ppr_src_s),
    "n_holdout": len(holdout_set),
    "n_rare_holdout": n_rare_holdout,
    "drug_names": [node_name[g] for g in drug_nodes],
    "drug_ids":   [node_id_str[g] for g in drug_nodes],
    "disease_names": [node_name[g] for g in dis_nodes],
    "ppi_names": [node_name[g] for g in ppi_global_ids],
    "ppi_pathways": [prot_pathways.get(g, []) for g in ppi_global_ids],
    "holdout_dis": holdout_set,
    "explorer_dis": explorer_dis,
}
with open("data/primekg_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f)

import os
print(f"[prep_primekg] Wrote data/primekg_csr.bin ({os.path.getsize('data/primekg_csr.bin')/1e6:.1f} MB) "
      f"and data/primekg_meta.json ({os.path.getsize('data/primekg_meta.json')/1e6:.1f} MB) in {time.time()-t0:.2f}s!")
