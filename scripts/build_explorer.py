#!/usr/bin/env python3
"""
Build self-contained zero-dependency interactive HTML Drug-Repurposing & Mechanism-Path Explorer
for primekg-gpu (web/primekg_explorer.html).
"""
import json

with open("results/primekg_gpu_results.json") as f:
    R = json.load(f)
with open("data/primekg_meta.json") as f:
    M = json.load(f)

diseases_payload = []
for e in R["explorer"]:
    dis_id = e["dis_id"]
    sim_list = [
        {"name": M["disease_names"][d], "sim": round(s, 3)}
        for d, s in e["sim_dis"]
    ]
    drugs_list = []
    for rank, td in enumerate(e["top_drugs"], 1):
        dr_id = td["dr_id"]
        path_nodes = [M["ppi_names"][p] for p in td["path"]]
        pathways = []
        for p in td["path"]:
            for pw in M["ppi_pathways"][p]:
                if pw not in pathways and len(pathways) < 3:
                    pathways.append(pw)
        drugs_list.append({
            "rank": rank,
            "name": M["drug_names"][dr_id],
            "db_id": M["drug_ids"][dr_id],
            "ens": round(td["ens"], 2),
            "ppr": round(td["ppr"], 2),
            "tx": round(td["tx"], 2),
            "z": round(td["z"], 2),
            "dc": round(td["dc"], 2),
            "status": td["status"],
            "path": path_nodes,
            "pathways": pathways,
        })
    diseases_payload.append({
        "name": M["disease_names"][dis_id],
        "n_genes": e["n_genes"],
        "n_fda": e["n_fda"],
        "is_holdout": bool(e["is_holdout"]),
        "sim_dis": sim_list,
        "drugs": drugs_list,
    })

summary = {
    "device": R["device"],
    "n_nodes": R["n_nodes"],
    "n_drugs": R["n_drugs"],
    "n_dis": R["n_dis"],
    "n_ppi": R["n_ppi"],
    "auroc": round(R["m_ensemble"]["auroc"], 4),
    "strict_auroc": round(R["m_strict_ens"]["auroc"], 4),
    "rare_auroc": round(R["m_rare_ensemble"]["auroc"], 4),
    "hits20": round(R["m_ensemble"]["hits20"] * 100, 1),
    "contra_auroc": round(R["contra_sep_auroc"], 4),
    "ms_bfs_gpu": round(R["ms_bfs_gpu"], 1),
    "ms_allpairs_gpu": round(R["ms_allpairs_gpu"], 1),
    "ms_ppr_gpu": round(R["ms_ppr_gpu"], 1),
    "diseases": diseases_payload,
}

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>primekg-gpu — Precision Medicine Zero-Shot Drug Repurposing Explorer</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #0d1117; color: #e6edf3; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; display: flex; height: 100vh; overflow: hidden; }}
  #sidebar {{ width: 310px; background: #161b22; border-right: 1px solid #30363d; display: flex; flex-direction: column; }}
  .sb-head {{ padding: 16px; border-bottom: 1px solid #30363d; }}
  .sb-head h1 {{ font-size: 18px; color: #58a6ff; font-family: monospace; }}
  .sb-head p {{ font-size: 11.5px; color: #8b949e; margin-top: 4px; line-height: 1.4; }}
  #search {{ width: 100%; margin-top: 10px; padding: 8px 10px; border-radius: 6px; border: 1px solid #30363d; background: #0d1117; color: #e6edf3; font-size: 12.5px; }}
  #disList {{ flex: 1; overflow-y: auto; padding: 8px; }}
  .dis-item {{ padding: 9px 11px; border-radius: 7px; cursor: pointer; margin-bottom: 4px; border: 1px solid transparent; transition: 0.12s; }}
  .dis-item:hover {{ background: #21262d; }}
  .dis-item.active {{ background: #1f324d; border-color: #58a6ff; }}
  .dis-name {{ font-size: 13px; font-weight: 600; color: #f0f6fc; }}
  .dis-meta {{ font-size: 11px; color: #8b949e; margin-top: 2px; }}
  #main {{ flex: 1; display: flex; flex-direction: column; overflow-y: auto; padding: 20px 26px; gap: 16px; }}
  .banner {{ background: rgba(210,153,34,0.12); border: 1px solid #d29922; border-radius: 8px; padding: 9px 14px; font-size: 12px; color: #e3b341; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; }}
  .kpi {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 11px 13px; }}
  .kpi .lbl {{ font-size: 10.5px; color: #8b949e; text-transform: uppercase; letter-spacing: 0.5px; }}
  .kpi .num {{ font-size: 19px; font-weight: 700; color: #3fb950; margin-top: 3px; font-family: monospace; }}
  .kpi .sub {{ font-size: 10.5px; color: #8b949e; margin-top: 2px; }}
  .header-row {{ display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 10px; }}
  .header-row h2 {{ font-size: 22px; color: #f0f6fc; }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 11px; font-weight: 600; font-family: monospace; }}
  .pill-fda {{ background: rgba(63,185,80,0.18); color: #3fb950; border: 1px solid #238636; }}
  .pill-novel {{ background: rgba(163,113,247,0.20); color: #d2a8ff; border: 1px solid #8957e5; }}
  .pill-off {{ background: rgba(88,166,255,0.18); color: #58a6ff; border: 1px solid #1f6feb; }}
  .pill-con {{ background: rgba(248,81,73,0.18); color: #f85149; border: 1px solid #da3633; }}
  .filters {{ display: flex; gap: 6px; }}
  .fbtn {{ background: #21262d; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 5px 10px; font-size: 11.5px; cursor: pointer; }}
  .fbtn.active {{ background: #1f6feb; color: #fff; border-color: #58a6ff; }}
  .panel {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px 16px; }}
  .panel h3 {{ font-size: 12.5px; text-transform: uppercase; letter-spacing: 0.7px; color: #8b949e; margin-bottom: 10px; }}
  #mechSvg {{ width: 100%; height: 145px; background: #0d1117; border-radius: 8px; border: 1px solid #21262d; }}
  .sim-chips {{ display: flex; flex-wrap: wrap; gap: 7px; margin-top: 6px; }}
  .chip {{ background: #0d1117; border: 1px solid #30363d; border-radius: 6px; padding: 4px 9px; font-size: 11.5px; color: #c9d1d9; }}
  .chip span {{ color: #58a6ff; font-family: monospace; font-weight: 600; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #30363d; color: #8b949e; font-size: 11px; text-transform: uppercase; }}
  td {{ padding: 8px 10px; border-bottom: 1px solid #21262d; }}
  tr.drow {{ cursor: pointer; transition: 0.1s; }}
  tr.drow:hover {{ background: #1f2937; }}
  tr.drow.selected {{ background: #1f324d; }}
  .mono {{ font-family: monospace; }}
  .z-good {{ color: #3fb950; font-weight: 700; }}
  .z-mid {{ color: #d29922; }}
  .z-hi {{ color: #8b949e; }}
</style>
</head>
<body>
<div id="sidebar">
  <div class="sb-head">
    <h1>primekg-gpu</h1>
    <p>Harvard PrimeKG (129,375 nodes • 8.1M edges)<br/>Exact Barabási Proximity + Zero-Shot Repurposing</p>
    <input id="search" type="text" placeholder="Filter diseases (e.g. Alzheimer, ALS)..."/>
  </div>
  <div id="disList"></div>
</div>

<div id="main">
  <div class="banner">
    <b>Experimental Research &amp; GPU Acceleration Demo — Not Clinical Advice:</b>
    All predictions below are computational research outputs from Harvard Medical School's public PrimeKG (CC0 1.0) with all held-out disease treatment edges strictly masked (zero-shot). Not validated for medical treatment.
  </div>

  <div class="kpi-row">
    <div class="kpi"><div class="lbl">Zero-Shot AUROC</div><div class="num">{summary['auroc']}</div><div class="sub">200 masked diseases • {summary['hits20']}% Hits@20</div></div>
    <div class="kpi"><div class="lbl">Strict Subtype-Excl.</div><div class="num" style="color:#58a6ff">{summary['strict_auroc']}</div><div class="sub">Zero ontology subtype leakage</div></div>
    <div class="kpi"><div class="lbl">Rare Diseases (≤3)</div><div class="num" style="color:#d2a8ff">{summary['rare_auroc']}</div><div class="sub">123 indication-sparse diseases</div></div>
    <div class="kpi"><div class="lbl">Ind vs. Contra</div><div class="num" style="color:#f0883e">{summary['contra_auroc']}</div><div class="sub">Zero-shot safety separation</div></div>
    <div class="kpi"><div class="lbl">RTX 2070 Speed</div><div class="num">{summary['ms_allpairs_gpu']} ms</div><div class="sub">34.6M pairs • {summary['ms_bfs_gpu']} ms APSP</div></div>
  </div>

  <div class="header-row">
    <div>
      <h2 id="disTitle">—</h2>
      <div id="disSub" style="font-size:12.5px; color:#8b949e; margin-top:3px;"></div>
    </div>
    <div class="filters">
      <button class="fbtn active" onclick="setFilter('ALL', this)">All Top 15</button>
      <button class="fbtn" onclick="setFilter('FDA_INDICATION', this)">✓ Recovered FDA</button>
      <button class="fbtn" onclick="setFilter('NOVEL_CANDIDATE', this)">★ Novel Candidates</button>
    </div>
  </div>

  <div class="panel">
    <h3>Exact Biological Mechanism Chain (Click any drug row below to inspect)</h3>
    <svg id="mechSvg" viewBox="0 0 920 145"></svg>
    <div id="pwInfo" style="font-size:11.5px; color:#8b949e; margin-top:8px;"></div>
  </div>

  <div class="panel">
    <h3>Top Biologically Similar Training Diseases (Genes + HPO Phenotypes + Ontology)</h3>
    <div id="simChips" class="sim-chips"></div>
  </div>

  <div class="panel">
    <h3>Top 15 Zero-Shot &amp; Deterministic Network-Medicine Drug Candidates</h3>
    <table>
      <thead>
        <tr>
          <th>#</th><th>Drug</th><th>Status (Masked Truth)</th><th>Zero-Shot Score</th>
          <th>Barabási z</th><th>129K PPR</th><th>Shortest PPI Mechanism</th>
        </tr>
      </thead>
      <tbody id="drugBody"></tbody>
    </table>
  </div>
</div>

<script>
const S = {json.dumps(summary, separators=(',', ':'))};
let curDisIdx = 0;
let curFilter = 'ALL';
let curDrugIdx = 0;

function renderSidebar(q='') {{
  const el = document.getElementById('disList');
  el.innerHTML = '';
  const ql = q.toLowerCase();
  S.diseases.forEach((d, i) => {{
    if (ql && !d.name.toLowerCase().includes(ql)) return;
    const div = document.createElement('div');
    div.className = 'dis-item' + (i === curDisIdx ? ' active' : '');
    div.innerHTML = `<div class="dis-name">${{d.name}}</div><div class="dis-meta">${{d.n_genes}} PPI genes • ${{d.n_fda}} FDA drugs ${{d.is_holdout ? '• Zero-Shot Masked' : ''}}</div>`;
    div.onclick = () => {{ curDisIdx = i; curDrugIdx = 0; renderSidebar(document.getElementById('search').value); renderDisease(); }};
    el.appendChild(div);
  }});
}}

function setFilter(f, btn) {{
  curFilter = f;
  document.querySelectorAll('.fbtn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderDisease();
}}

function pill(status) {{
  if (status === 'FDA_INDICATION') return '<span class="pill pill-fda">✓ HELD-OUT FDA</span>';
  if (status === 'NOVEL_CANDIDATE') return '<span class="pill pill-novel">★ NOVEL CANDIDATE</span>';
  if (status === 'OFF_LABEL') return '<span class="pill pill-off">OFF-LABEL</span>';
  return '<span class="pill pill-con">⚠ CONTRAINDICATED</span>';
}}

function drawMechanism(dis, dr) {{
  const svg = document.getElementById('mechSvg');
  const nodes = [
    {{label: dr.name, sub: 'Drug (' + dr.db_id + ')', col: '#1f6feb', stroke: '#58a6ff'}}
  ];
  if (dr.path && dr.path.length > 0) {{
    dr.path.forEach((p, idx) => {{
      const role = dr.path.length === 1 ? 'Direct Target & Disease Gene'
                 : (idx === 0 ? 'Drug Target' : (idx === dr.path.length - 1 ? 'Disease Gene' : 'PPI Bridge'));
      nodes.push({{label: p, sub: role, col: '#238636', stroke: '#3fb950'}});
    }});
  }} else {{
    nodes.push({{label: 'Multi-Hop Bio-PPR', sub: 'Pathways / Phenotypes', col: '#6e40c9', stroke: '#d2a8ff'}});
  }}
  nodes.push({{label: dis.name.slice(0, 26), sub: 'Zero-Shot Disease', col: '#b62324', stroke: '#f85149'}});

  const n = nodes.length;
  const W = 920, pad = 90;
  const step = n > 1 ? (W - 2*pad) / (n - 1) : 0;
  let out = '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#8b949e"/></marker></defs>';

  for (let i = 0; i < n - 1; i++) {{
    const x1 = pad + i * step + 62, x2 = pad + (i+1) * step - 62;
    out += `<line x1="${{x1}}" y1="70" x2="${{x2}}" y2="70" stroke="#8b949e" stroke-width="2" marker-end="url(#arr)"/>`;
  }}
  nodes.forEach((nd, i) => {{
    const cx = pad + i * step;
    const lbl = nd.label.length > 18 ? nd.label.slice(0, 17) + '…' : nd.label;
    out += `<rect x="${{cx-62}}" y="42" width="124" height="56" rx="10" fill="${{nd.col}}" fill-opacity="0.25" stroke="${{nd.stroke}}" stroke-width="1.8"/>`;
    out += `<text x="${{cx}}" y="66" text-anchor="middle" fill="#f0f6fc" font-size="12" font-weight="700">${{lbl}}</text>`;
    out += `<text x="${{cx}}" y="84" text-anchor="middle" fill="#c9d1d9" font-size="9.5">${{nd.sub}}</text>`;
  }});
  svg.innerHTML = out;

  const pw = dr.pathways && dr.pathways.length ? dr.pathways.join('  •  ') : 'Shared biological phenotype / multi-hop PrimeKG neighborhood';
  document.getElementById('pwInfo').innerHTML = `<b>Barabási Proximity:</b> z = <span class="mono">${{dr.z.toFixed(2)}}</span> (d_c = ${{dr.dc.toFixed(2)}}) &nbsp;|&nbsp; <b>Associated PrimeKG Pathways:</b> ${{pw}}`;
}}

function renderDisease() {{
  const d = S.diseases[curDisIdx];
  document.getElementById('disTitle').textContent = d.name;
  document.getElementById('disSub').textContent = `${{d.n_genes}} PPI disease genes • ${{d.n_fda}} FDA indications strictly masked during zero-shot inference`;

  const sc = document.getElementById('simChips');
  sc.innerHTML = d.sim_dis.map(s => `<div class="chip">${{s.name}} <span>(${{s.sim.toFixed(2)}})</span></div>`).join('');

  const list = d.drugs.filter(dr => curFilter === 'ALL' || dr.status === curFilter);
  if (curDrugIdx >= list.length) curDrugIdx = 0;

  const tb = document.getElementById('drugBody');
  tb.innerHTML = '';
  list.forEach((dr, idx) => {{
    const tr = document.createElement('tr');
    tr.className = 'drow' + (idx === curDrugIdx ? ' selected' : '');
    const zc = dr.z <= -1.5 ? 'z-good' : (dr.z < 0 ? 'z-mid' : 'z-hi');
    const pstr = dr.path.length ? dr.path.join(' → ') : 'Multi-Hop PPR / Bio-Sim';
    tr.innerHTML = `
      <td class="mono">#${{dr.rank}}</td>
      <td><b>${{dr.name}}</b> <span style="color:#8b949e;font-size:11px">(${{dr.db_id}})</span></td>
      <td>${{pill(dr.status)}}</td>
      <td class="mono">${{dr.ens.toFixed(2)}}</td>
      <td class="mono ${{zc}}">${{dr.z >= 0 ? '+' : ''}}${{dr.z.toFixed(2)}}</td>
      <td class="mono">${{dr.ppr.toFixed(2)}}</td>
      <td class="mono" style="color:#7ee787;font-size:11.5px">${{pstr}}</td>
    `;
    tr.onclick = () => {{ curDrugIdx = idx; renderDisease(); }};
    tb.appendChild(tr);
  }});

  if (list.length > 0) drawMechanism(d, list[curDrugIdx]);
}}

document.getElementById('search').oninput = e => renderSidebar(e.target.value);
renderSidebar();
renderDisease();
</script>
</body>
</html>
"""

with open("web/primekg_explorer.html", "w", encoding="utf-8") as f:
    f.write(html)
print(f"[build_explorer] Wrote web/primekg_explorer.html ({len(html)/1024:.1f} KB)")
