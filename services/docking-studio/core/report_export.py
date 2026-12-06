"""Standalone HTML scientific report and executable PyMOL (.pml) script exporters."""

from __future__ import annotations

import html
import json
import re
from typing import Any

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

from core.models import PipelineReport

_SCRIPT_TAG_RE = re.compile(r"<script\b[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL)
_EVENT_ATTR_RE = re.compile(r"""\s+on[a-z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""", re.IGNORECASE)
_JS_URI_RE = re.compile(r"""(?:href|xlink:href)\s*=\s*["']\s*javascript:[^"']*["']""", re.IGNORECASE)


def _esc(value: Any) -> str:
    if value is None:
        return "—"
    return html.escape(str(value), quote=True)


def _fmt_num(value: float | int | None, fmt: str = "{:.2f}", suffix: str = "") -> str:
    if value is None:
        return "—"
    try:
        return f"{fmt.format(value)}{suffix}"
    except Exception:
        return _esc(value)


def _sanitize_svg(svg_text: str) -> str:
    """Strip active script tags or event handlers from caller-supplied SVG markup."""
    if not svg_text:
        return ""
    cleaned = _SCRIPT_TAG_RE.sub("", svg_text)
    cleaned = _EVENT_ATTR_RE.sub("", cleaned)
    cleaned = _JS_URI_RE.sub("", cleaned)
    if "<svg" not in cleaned.lower():
        return ""
    return cleaned


def _render_smiles_svg(smiles: str, width: int = 180, height: int = 120) -> str:
    """Render a clean light-background 2D SVG for a SMILES string using RDKit."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ""
        drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
        opts = drawer.drawOptions()
        opts.clearBackground = False
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        return _sanitize_svg(drawer.GetDrawingText())
    except Exception:
        return ""


def _parse_residue_selector(raw_res: str) -> tuple[str | None, str | None, str | None]:
    """Parse 'CYS12' or 'GLY10:A' into (resn, resi, chain) safely."""
    text = (raw_res or "").strip()
    if not text:
        return None, None, None
    chain: str | None = None
    if ":" in text:
        base, ch = text.split(":", 1)
        ch_clean = re.sub(r"[^A-Za-z0-9]", "", ch)
        if ch_clean:
            chain = ch_clean[:4]
    else:
        base = text
    m = re.fullmatch(r"([A-Za-z]{1,4})?(\d{1,5})", re.sub(r"[^A-Za-z0-9]", "", base))
    if not m:
        return None, None, None
    resn = m.group(1).upper() if m.group(1) else None
    resi = m.group(2)
    return resn, resi, chain


def _pymol_residue_expr(obj_name: str, raw_res: str) -> str | None:
    _, resi, chain = _parse_residue_selector(raw_res)
    if not resi:
        return None
    if chain:
        return f"({obj_name} and polymer.protein and chain {chain} and resi {resi})"
    return f"({obj_name} and polymer.protein and resi {resi})"


def generate_html_report(report: PipelineReport, mol_svgs: dict[str, str] | None = None) -> str:
    """Generate a self-contained, XSS-safe, print-ready HTML scientific report for a PipelineReport."""
    svg_map = mol_svgs or {}
    target = report.target
    center_str = (
        f"({target.binding_site_center[0]:.2f}, {target.binding_site_center[1]:.2f}, {target.binding_site_center[2]:.2f}) Å"
        if target.binding_site_center
        else "Crystal Pocket Auto"
    )
    box_str = f"{target.box_size[0]:.1f} × {target.box_size[1]:.1f} × {target.box_size[2]:.1f} Å"

    funnel_labels = [
        ("generated", "1. 骨架生成"),
        ("adme_screened", "2. ADME 篩選"),
        ("adme_passed", "2b. 通過 ADME"),
        ("docked_poses", "3. 分子對接 Pose"),
        ("md_simulated", "4. MD 模擬"),
        ("free_energy_ranked", "5. 自由能排序"),
    ]
    funnel_cards_html = "\n".join(
        f"""<div class="kpi-card">
  <div class="kpi-label">{_esc(label)}</div>
  <div class="kpi-value">{_esc(report.funnel_counts.get(key, 0))}</div>
</div>"""
        for key, label in funnel_labels
    )

    lead_rows_html: list[str] = []
    for lead in report.lead_ranking:
        raw_svg = svg_map.get(lead.mol_id) or svg_map.get(lead.smiles) or ""
        safe_svg = _sanitize_svg(raw_svg) if raw_svg else _render_smiles_svg(lead.smiles)
        svg_cell = (
            f'<div class="svg-box">{safe_svg}</div>'
            if safe_svg
            else '<span class="muted">N/A</span>'
        )
        cov_str = _fmt_num(lead.covdocker_kcal, "{:.2f}")
        vina_str = _fmt_num(lead.autodock_kcal, "{:.2f}")
        lead_rows_html.append(
            f"""<tr>
  <td><strong>#{_esc(lead.rank)}</strong></td>
  <td><code>{_esc(lead.mol_id)}</code></td>
  <td>{svg_cell}</td>
  <td class="smiles-cell"><code>{_esc(lead.smiles)}</code></td>
  <td>{_esc(lead.warhead_type or "Non-covalent")}</td>
  <td><strong>{_fmt_num(lead.overall_lead_score, "{:.1f}")}</strong></td>
  <td>Cov: {_esc(cov_str)}<br>Vina: {_esc(vina_str)}</td>
  <td>{_fmt_num(lead.adme_score, "{:.1f}")}/100<br><span class="muted">LogS {_fmt_num(lead.esol_logs, "{:.2f}")}</span></td>
  <td>{_fmt_num(lead.md_ligand_rmsd_a, "{:.2f}", " Å")}<br><span class="muted">Stab {_fmt_num(lead.pocket_stability_score, "{:.1f}")}</span></td>
  <td><strong>{_fmt_num(lead.dg_fep_kcal, "{:.2f}")}</strong></td>
  <td>{_fmt_num(lead.predicted_kd_nm, "{:.2f}")}</td>
</tr>"""
        )

    adme_rows_html: list[str] = []
    for adme in report.adme_results:
        alerts = ", ".join(adme.pains_alerts) if adme.pains_alerts else "None"
        badge_cls = "badge-pass" if adme.passed_filter else "badge-fail"
        badge_txt = "PASS" if adme.passed_filter else "FAIL"
        adme_rows_html.append(
            f"""<tr>
  <td><code>{_esc(adme.mol_id)}</code></td>
  <td>{_fmt_num(adme.mw, "{:.1f}")}</td>
  <td>{_fmt_num(adme.logp, "{:.2f}")}</td>
  <td>{_fmt_num(adme.tpsa, "{:.1f}")}</td>
  <td>{_fmt_num(adme.esol_logs, "{:.2f}")} ({_esc(adme.solubility_class)})</td>
  <td>{_fmt_num(adme.hia_prob, "{:.2f}")} / {_fmt_num(adme.bbb_prob, "{:.2f}")}</td>
  <td>{_fmt_num(adme.herg_risk, "{:.2f}")} / {_fmt_num(adme.ames_prob, "{:.2f}")} / {_fmt_num(adme.dili_prob, "{:.2f}")}</td>
  <td>{_esc(alerts)}</td>
  <td><strong>{_fmt_num(adme.adme_score, "{:.1f}")}</strong> <span class="badge {badge_cls}">{badge_txt}</span></td>
</tr>"""
        )

    md_rows_html: list[str] = []
    for md in report.md_results:
        md_rows_html.append(
            f"""<tr>
  <td><code>{_esc(md.mol_id)}</code></td>
  <td>{_esc(md.engine)} ({_fmt_num(md.duration_ns, "{:.0f}")} ns @ {_fmt_num(md.temperature_k, "{:.0f}")} K)</td>
  <td>{_fmt_num(md.mean_protein_rmsd_a, "{:.2f}", " Å")}</td>
  <td>{_fmt_num(md.mean_ligand_rmsd_a, "{:.2f}", " Å")}</td>
  <td>{_fmt_num(md.ligand_rmsd_drift_a, "{:.2f}", " Å")}</td>
  <td>{_fmt_num(md.hbond_occupancy, "{:.2f}")}</td>
  <td><strong>{_fmt_num(md.pocket_stability_score, "{:.1f}")}/100</strong></td>
</tr>"""
        )

    fe_rows_html: list[str] = []
    for fe in report.free_energy_results:
        kin = _fmt_num(fe.kinact_ki_m_inv_s_inv, "{:.1f}") if fe.kinact_ki_m_inv_s_inv is not None else "—"
        fe_rows_html.append(
            f"""<tr>
  <td><code>{_esc(fe.mol_id)}</code></td>
  <td>{_esc(fe.method)}</td>
  <td><strong>{_fmt_num(fe.dg_fep_kcal, "{:.2f}")} ± {_fmt_num(fe.dg_fep_uncertainty_kcal, "{:.2f}")}</strong></td>
  <td>{_fmt_num(fe.dg_mmgbsa_kcal, "{:.2f}")}</td>
  <td>{_fmt_num(fe.vdw_term_kcal, "{:.2f}")} / {_fmt_num(fe.elec_term_kcal, "{:.2f}")}</td>
  <td>{_fmt_num(fe.predicted_kd_nm, "{:.2f}")} nM</td>
  <td>{_esc(kin)}</td>
</tr>"""
        )

    sar_text = report.claude_sar_summary.strip() or "（未啟用或無 Claude SAR 判讀摘要）"
    sar_html = "<br>".join(_esc(line) for line in sar_text.splitlines())

    nim_items = ", ".join(f"{_esc(k)}: {_esc(v)}" for k, v in (report.nim_provenance or {}).items()) or "disabled"

    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Docking Scientific Report - {_esc(report.project_name)} ({_esc(report.run_id)})</title>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --border: #cbd5e1;
    --accent: #0f766e;
    --accent-soft: #ccfbf1;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", Arial, sans-serif;
    color: var(--ink);
    background: var(--bg);
    line-height: 1.5;
    font-size: 13px;
  }}
  .container {{ max-width: 1180px; margin: 0 auto; }}
  .header-card, .section-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px 20px;
    margin-bottom: 18px;
  }}
  .header-top {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
    flex-wrap: wrap;
  }}
  h1 {{ margin: 0 0 6px 0; font-size: 20px; color: var(--ink); }}
  h2 {{
    margin: 0 0 12px 0;
    font-size: 15px;
    color: var(--accent);
    border-bottom: 2px solid var(--accent-soft);
    padding-bottom: 5px;
  }}
  .meta-line {{ color: var(--muted); font-size: 12px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
  }}
  .kpi-card {{
    background: #f1f5f9;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }}
  .kpi-label {{ font-size: 11px; color: var(--muted); }}
  .kpi-value {{ font-size: 20px; font-weight: 700; color: var(--ink); }}
  .target-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 8px 16px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
  }}
  th, td {{
    border: 1px solid var(--border);
    padding: 7px 8px;
    text-align: left;
    vertical-align: middle;
  }}
  th {{
    background: #f1f5f9;
    font-weight: 600;
    color: var(--ink);
  }}
  .smiles-cell {{
    max-width: 210px;
    word-break: break-all;
    font-size: 11px;
  }}
  .svg-box {{
    width: 180px;
    height: 120px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    overflow: hidden;
  }}
  .svg-box svg {{ max-width: 100%; max-height: 100%; display: block; }}
  .badge {{
    display: inline-block;
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
  }}
  .badge-pass {{ background: #dcfce7; color: #166534; }}
  .badge-fail {{ background: #fee2e2; color: #991b1b; }}
  .sar-box {{
    background: #f8fafc;
    border-left: 4px solid var(--accent);
    padding: 12px 14px;
    border-radius: 6px;
    font-size: 13px;
  }}
  .muted {{ color: var(--muted); font-size: 11px; }}
  code {{ font-family: Consolas, "Courier New", monospace; font-size: 11px; }}
  .print-btn {{
    padding: 7px 14px;
    border-radius: 6px;
    border: 1px solid var(--accent);
    background: var(--accent);
    color: #ffffff;
    font-weight: 600;
    cursor: pointer;
  }}
  @media print {{
    body {{ padding: 0; background: #ffffff; font-size: 11px; }}
    .print-btn {{ display: none; }}
    .header-card, .section-card {{
      border: 1px solid #cbd5e1;
      break-inside: avoid;
      page-break-inside: avoid;
      margin-bottom: 12px;
      padding: 12px 14px;
    }}
    tr {{ break-inside: avoid; page-break-inside: avoid; }}
  }}
</style>
</head>
<body>
<div class="container">
  <div class="header-card">
    <div class="header-top">
      <div>
        <h1>計算藥物開發科學報告 — {_esc(report.project_name)}</h1>
        <div class="meta-line">
          Run ID: <code>{_esc(report.run_id)}</code> · 建立時間: {_esc(report.created_at)} ·
          執行模式: <code>{_esc(report.execution_mode.value)}</code> · NIM: {nim_items}
        </div>
      </div>
      <button class="print-btn" onclick="window.print()">列印 / 匯出 PDF</button>
    </div>
  </div>

  <div class="section-card">
    <h2>靶點設定 (Target Configuration)</h2>
    <div class="target-grid">
      <div><strong>Target:</strong> {_esc(target.target_name)}</div>
      <div><strong>PDB ID:</strong> <code>{_esc(target.pdb_id)}</code></div>
      <div><strong>共價殘基:</strong> <code>{_esc(target.covalent_residue or "Non-covalent")}</code></div>
      <div><strong>結合口袋中心:</strong> {_esc(center_str)}</div>
      <div><strong>Grid Box:</strong> {_esc(box_str)}</div>
    </div>
  </div>

  <div class="section-card">
    <h2>5 階段探索漏斗統計 (Pipeline Funnel KPI)</h2>
    <div class="kpi-grid">
      {funnel_cards_html}
    </div>
  </div>

  <div class="section-card">
    <h2>Lead Ranking 綜合排序與 2D 結構</h2>
    <table>
      <thead>
        <tr>
          <th>Rank</th>
          <th>Mol ID</th>
          <th>2D Structure</th>
          <th>SMILES</th>
          <th>Warhead</th>
          <th>Score</th>
          <th>Docking (kcal/mol)</th>
          <th>ADME / LogS</th>
          <th>MD Stability</th>
          <th>ΔG(FEP)</th>
          <th>Kd (nM)</th>
        </tr>
      </thead>
      <tbody>
        {"".join(lead_rows_html) if lead_rows_html else '<tr><td colspan="11" class="muted">無排序候選分子</td></tr>'}
      </tbody>
    </table>
  </div>

  <div class="section-card">
    <h2>Module 3: 溶解度與 ADME-Tox 評估</h2>
    <table>
      <thead>
        <tr>
          <th>Mol ID</th>
          <th>MW</th>
          <th>LogP</th>
          <th>TPSA</th>
          <th>ESOL LogS</th>
          <th>HIA / BBB</th>
          <th>hERG / Ames / DILI</th>
          <th>PAINS</th>
          <th>ADME Score</th>
        </tr>
      </thead>
      <tbody>
        {"".join(adme_rows_html) if adme_rows_html else '<tr><td colspan="9" class="muted">無 ADME 紀錄</td></tr>'}
      </tbody>
    </table>
  </div>

  <div class="section-card">
    <h2>Module 4: MD 分子動力學穩定性摘要</h2>
    <table>
      <thead>
        <tr>
          <th>Mol ID</th>
          <th>Engine / Setup</th>
          <th>Protein RMSD</th>
          <th>Ligand RMSD</th>
          <th>RMSD Drift</th>
          <th>H-Bond Occ.</th>
          <th>Stability</th>
        </tr>
      </thead>
      <tbody>
        {"".join(md_rows_html) if md_rows_html else '<tr><td colspan="7" class="muted">無 MD 模擬紀錄</td></tr>'}
      </tbody>
    </table>
  </div>

  <div class="section-card">
    <h2>Module 5: 結合自由能與共價動力學摘要</h2>
    <table>
      <thead>
        <tr>
          <th>Mol ID</th>
          <th>Method</th>
          <th>ΔG(FEP) (kcal/mol)</th>
          <th>ΔG(MM-GBSA)</th>
          <th>vdW / Elec</th>
          <th>Predicted Kd</th>
          <th>kinact/KI (M⁻¹s⁻¹)</th>
        </tr>
      </thead>
      <tbody>
        {"".join(fe_rows_html) if fe_rows_html else '<tr><td colspan="7" class="muted">無自由能計算紀錄</td></tr>'}
      </tbody>
    </table>
  </div>

  <div class="section-card">
    <h2>Claude SAR 科學判讀與優化建議</h2>
    <div class="sar-box">{sar_html}</div>
  </div>
</div>
</body>
</html>
"""


def generate_pymol_script(
    pdb_block: str,
    mol_id: str = "MOL-001",
    target_name: str = "Target",
    covalent_residue: str | None = None,
    interacting_residues: list[str] | None = None,
) -> str:
    """Generate an executable PyMOL (.pml) visualization script with embedded PDB complex."""
    safe_mol = re.sub(r"[^A-Za-z0-9_-]+", "_", (mol_id or "MOL_001").strip()).strip("_") or "MOL_001"
    safe_target = re.sub(r"[^A-Za-z0-9_.-]+", "_", (target_name or "Target").strip()).strip("_") or "Target"
    obj_name = f"complex_{safe_mol}"
    pdb_literal = json.dumps(pdb_block or "")

    lines: list[str] = [
        f"# PyMOL Visualization Script for {safe_target} / {safe_mol}",
        "# Generated by Anthropic Claude + BioNeMo Open-Source Drug Discovery Platform",
        "reinitialize",
        "bg_color white",
        "",
        "python",
        f"pdb_data = {pdb_literal}",
        f'cmd.read_pdbstr(pdb_data, "{obj_name}")',
        "python end",
        "",
        f"hide everything, {obj_name}",
        f"select receptor, {obj_name} and polymer.protein",
        f"select ligand, {obj_name} and (hetatm and not resn HOH)",
        "",
        "# Receptor cartoon (semi-transparent gray)",
        "show cartoon, receptor",
        "color gray70, receptor",
        "set cartoon_transparency, 0.35, receptor",
        "",
        "# Ligand sticks",
        "show sticks, ligand",
        "color cyan, ligand and elem C",
        'util.cnc("ligand")',
        "set stick_radius, 0.22, ligand",
    ]

    key_exprs: list[str] = []
    for raw_res in (interacting_residues or []):
        expr = _pymol_residue_expr(obj_name, raw_res)
        if expr and expr not in key_exprs:
            key_exprs.append(expr)

    if key_exprs:
        joined_expr = " or ".join(key_exprs)
        lines.extend([
            "",
            "# Key interacting pocket residues",
            f"select key_residues, {joined_expr}",
            "show sticks, key_residues",
            "color paleyellow, key_residues and elem C",
            'util.cnc("key_residues")',
            'label key_residues and name CA, "%s-%s" % (resn, resi)',
        ])

    cov_expr = _pymol_residue_expr(obj_name, covalent_residue) if covalent_residue else None
    if cov_expr:
        lines.extend([
            "",
            f"# Covalent target residue ({covalent_residue})",
            f"select covalent_res, {cov_expr}",
            "show sticks, covalent_res",
            "color tv_orange, covalent_res and elem C",
            'util.cnc("covalent_res")',
            'label covalent_res and name CA, "%s-%s (COV)" % (resn, resi)',
            "distance covalent_bond, ligand, covalent_res and (name SG or name OG or name NZ), cutoff=3.2",
            "color magenta, covalent_bond",
            "set dash_width, 3.0, covalent_bond",
        ])

    lines.extend([
        "",
        "# Polar contacts / hydrogen bonds (dashed yellow lines)",
        "distance hbonds, ligand, receptor, mode=2, cutoff=3.6",
        "set dash_color, yellow, hbonds",
        "set dash_gap, 0.25, hbonds",
        "set dash_width, 2.2, hbonds",
        "hide labels, hbonds",
        "",
        "# Camera & label polish",
        "set label_size, 14",
        "set label_color, black",
        "orient ligand",
        "zoom ligand, 8",
        "deselect",
    ])
    return "\n".join(lines) + "\n"
