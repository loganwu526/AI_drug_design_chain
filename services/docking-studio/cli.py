"""Typer + Rich CLI & Workflow Runner for the Anthropic Claude + BioNeMo Drug Discovery Platform."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Optional

import typer
import uvicorn
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from core.executor import check_capabilities
from core.models import DockingPose, ExecutionMode, MDSimulationResult, PipelineRequest, TargetConfig
from core.pipeline import DATA_RUNS_DIR, DrugDiscoveryPipeline
from modules.biologics import analyze_biologic_sequence
from modules.docking import run_docking_suite
from modules.free_energy import FreeEnergyCalculator
from modules.md_simulation import MDSimulator
from modules.pocket_detection import detect_binding_pockets
from modules.virtual_screening import parse_compound_library, run_virtual_screening

load_dotenv()

app = typer.Typer(
    name="bionemo-platform",
    help="Anthropic Claude + NVIDIA BioNeMo Open-Source Drug Discovery CLI",
)
console = Console()


@app.command()
def status() -> None:
    """Inspect installed scientific packages, native binaries, and API credentials."""
    caps = check_capabilities()
    table = Table(title="Platform Capabilities & Environment Status")
    table.add_column("Category", style="cyan")
    table.add_column("Component", style="white")
    table.add_column("Available", style="green")

    for pkg, ok in caps["packages"].items():
        table.add_row("Python Package", pkg, "YES" if ok else "Fallback / Docker")
    for b, ok in caps["binaries"].items():
        table.add_row("CLI Binary", b, "YES" if ok else "Fallback / Docker")
    for k, ok in caps["api_keys"].items():
        table.add_row("API Key", k, "CONFIGURED" if ok else "Local Fallback Mode")

    console.print(table)


@app.command("run-workflow")
def run_workflow(
    config: Path = typer.Argument(..., help="Path to YAML workflow specification"),
    mode: ExecutionMode = typer.Option(ExecutionMode.LOCAL, "--mode", help="local | docker | remote_hpc"),
    out_json: Optional[Path] = typer.Option(None, "--out", help="Optional path to save full JSON report"),
) -> None:
    """Execute a complete 5-stage YAML drug discovery workflow."""
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["execution_mode"] = mode.value
    req = PipelineRequest(**raw)

    pipeline = DrugDiscoveryPipeline()
    report = pipeline.run_pipeline(req)

    console.print(
        Panel.fit(
            f"[bold cyan]{report.project_name}[/bold cyan] | Run ID: {report.run_id} | Mode: {report.execution_mode.value}\n"
            f"Target: {report.target.target_name} (PDB {report.target.pdb_id}, Covalent={report.target.covalent_residue})\n"
            f"Funnel: {report.funnel_counts}",
            title="Pipeline Summary",
        )
    )

    lead_table = Table(title="Top Ranked Lead Compounds (Modules 1-5)")
    lead_table.add_column("Rank", justify="right")
    lead_table.add_column("Mol ID")
    lead_table.add_column("Warhead")
    lead_table.add_column("CovDock", justify="right")
    lead_table.add_column("AutoDock", justify="right")
    lead_table.add_column("ADME", justify="right")
    lead_table.add_column("LogS", justify="right")
    lead_table.add_column("MD RMSD", justify="right")
    lead_table.add_column("dG FEP", justify="right")
    lead_table.add_column("Kd (nM)", justify="right")
    lead_table.add_column("Lead Score", justify="right", style="bold green")

    for lead in report.lead_ranking:
        lead_table.add_row(
            str(lead.rank),
            lead.mol_id,
            lead.warhead_type or "Non-covalent",
            f"{lead.covdocker_kcal:.2f}" if lead.covdocker_kcal is not None else "-",
            f"{lead.autodock_kcal:.2f}" if lead.autodock_kcal is not None else "-",
            f"{lead.adme_score:.1f}",
            f"{lead.esol_logs:.2f}",
            f"{lead.md_ligand_rmsd_a:.2f} A",
            f"{lead.dg_fep_kcal:.2f}",
            f"{lead.predicted_kd_nm:.2f}",
            f"{lead.overall_lead_score:.1f}",
        )

    console.print(lead_table)
    if report.claude_sar_summary:
        console.print(Panel(report.claude_sar_summary, title="Claude SAR Analysis"))

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[green]Saved full report to {out_json}[/green]")


def _resolve_pose_from_cli(
    pose_id: Optional[str],
    pose_json: Optional[Path],
    smiles: Optional[str],
    target: str,
    pdb_id: str,
    covalent_residue: Optional[str],
    mode: ExecutionMode,
) -> tuple[DockingPose, Optional[MDSimulationResult]]:
    """Resolve a DockingPose from a JSON file, persisted run pose_id, or fresh docking."""
    if pose_json is not None:
        raw = json.loads(pose_json.read_text(encoding="utf-8"))
        return DockingPose.model_validate(raw), None

    if pose_id and DATA_RUNS_DIR.is_dir():
        for run_file in sorted(DATA_RUNS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                raw_run = json.loads(run_file.read_text(encoding="utf-8"))
                matched_pose = next(
                    (p for p in raw_run.get("docking_poses", []) if p.get("pose_id") == pose_id),
                    None,
                )
                if matched_pose is not None:
                    matched_md = next(
                        (m for m in raw_run.get("md_results", []) if m.get("pose_id") == pose_id),
                        None,
                    )
                    return (
                        DockingPose.model_validate(matched_pose),
                        MDSimulationResult.model_validate(matched_md) if matched_md else None,
                    )
            except Exception:
                continue

    if not smiles:
        raise typer.BadParameter("Provide --smiles, --pose-json, or a persisted --pose-id in data/runs/.")

    cfg = TargetConfig(target_name=target, pdb_id=pdb_id, covalent_residue=covalent_residue or None)
    engines = ["CovDocker"] if cfg.covalent_residue else ["AutoDock-Vina"]
    poses = run_docking_suite("CLI-MOL", smiles, cfg, engines, mode)
    return poses[0], None


@app.command()
def dock(
    smiles: str = typer.Option(..., "--smiles", help="Ligand SMILES string"),
    target: str = typer.Option("KRAS-G12C", "--target", help="Target protein name"),
    pdb_id: str = typer.Option("6OIM", "--pdb-id", help="PDB identifier"),
    covalent_residue: Optional[str] = typer.Option("CYS12", "--covalent-residue", help="Target nucleophilic residue"),
    engine: str = typer.Option("CovDocker,AutoDock-Vina", "--engine", help="Comma-separated docking engines"),
    mode: ExecutionMode = typer.Option(ExecutionMode.LOCAL, "--mode", help="Execution mode"),
) -> None:
    """Run Module 1 (CovDocker / AutoDock Vina) directly from CLI."""
    engines = [e.strip() for e in engine.split(",") if e.strip()] or ["CovDocker", "AutoDock-Vina"]
    cfg = TargetConfig(target_name=target, pdb_id=pdb_id, covalent_residue=covalent_residue or None)
    try:
        poses = run_docking_suite("CLI-MOL", smiles, cfg, engines, mode)
    except ValueError as exc:
        console.print(f"[red]Docking error: {exc}[/red]")
        raise typer.Exit(code=1) from exc
    summary = [
        {
            "pose_id": p.pose_id,
            "engine": p.engine,
            "is_covalent": p.is_covalent,
            "warhead": p.warhead_type,
            "bond_dist_a": p.covalent_bond_distance_a,
            "binding_energy_kcal": p.binding_energy_kcal,
            "interacting_residues": p.interacting_residues,
        }
        for p in poses
    ]
    console.print_json(json.dumps(summary, indent=2))


@app.command()
def md(
    smiles: Optional[str] = typer.Option(None, "--smiles", help="Ligand SMILES string (if not passing --pose-json/--pose-id)"),
    pose_id: Optional[str] = typer.Option(None, "--pose-id", help="Persisted pose_id in data/runs/"),
    pose_json: Optional[Path] = typer.Option(None, "--pose-json", help="Path to DockingPose JSON file"),
    target: str = typer.Option("KRAS-G12C", "--target", help="Target protein name"),
    pdb_id: str = typer.Option("6OIM", "--pdb-id", help="PDB identifier"),
    covalent_residue: Optional[str] = typer.Option("CYS12", "--covalent-residue", help="Target nucleophilic residue"),
    duration_ns: float = typer.Option(50.0, "--duration-ns", help="MD duration in nanoseconds"),
    temperature_k: float = typer.Option(310.0, "--temperature-k", help="Simulation temperature in Kelvin"),
    engine: str = typer.Option("OpenMM", "--engine", help="OpenMM | GROMACS"),
    mode: ExecutionMode = typer.Option(ExecutionMode.LOCAL, "--mode", help="Execution mode"),
    out_json: Optional[Path] = typer.Option(None, "--out", help="Optional path to save full MD JSON result"),
) -> None:
    """Run Module 4 (OpenMM / GROMACS Langevin MD simulation) directly from CLI."""
    try:
        pose, _ = _resolve_pose_from_cli(pose_id, pose_json, smiles, target, pdb_id, covalent_residue, mode)
        md_res = MDSimulator().simulate(
            pose=pose,
            duration_ns=duration_ns,
            temperature_k=temperature_k,
            engine=engine,
            execution_mode=mode,
        )
    except ValueError as exc:
        console.print(f"[red]MD error: {exc}[/red]")
        raise typer.Exit(code=1) from exc

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(md_res.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[green]Saved MD result to {out_json}[/green]")

    summary = {
        "pose_id": md_res.pose_id,
        "engine": md_res.engine,
        "duration_ns": md_res.duration_ns,
        "temperature_k": md_res.temperature_k,
        "mean_protein_rmsd_a": md_res.mean_protein_rmsd_a,
        "mean_ligand_rmsd_a": md_res.mean_ligand_rmsd_a,
        "ligand_rmsd_drift_a": md_res.ligand_rmsd_drift_a,
        "hbond_occupancy": md_res.hbond_occupancy,
        "pocket_stability_score": md_res.pocket_stability_score,
    }
    console.print_json(json.dumps(summary, indent=2))


@app.command("free-energy")
def free_energy(
    smiles: Optional[str] = typer.Option(None, "--smiles", help="Ligand SMILES string (if not passing --pose-json/--pose-id)"),
    pose_id: Optional[str] = typer.Option(None, "--pose-id", help="Persisted pose_id in data/runs/"),
    pose_json: Optional[Path] = typer.Option(None, "--pose-json", help="Path to DockingPose JSON file"),
    md_json: Optional[Path] = typer.Option(None, "--md-json", help="Optional MDSimulationResult JSON file"),
    target: str = typer.Option("KRAS-G12C", "--target", help="Target protein name"),
    pdb_id: str = typer.Option("6OIM", "--pdb-id", help="PDB identifier"),
    covalent_residue: Optional[str] = typer.Option("CYS12", "--covalent-residue", help="Target nucleophilic residue"),
    duration_ns: float = typer.Option(50.0, "--duration-ns", help="MD duration if MD is run inline"),
    method: str = typer.Option("3D-MM-GBSA+Zwanzig-FEP", "--method", help="Free energy method identifier"),
    mode: ExecutionMode = typer.Option(ExecutionMode.LOCAL, "--mode", help="Execution mode"),
    out_json: Optional[Path] = typer.Option(None, "--out", help="Optional path to save full FreeEnergy JSON result"),
) -> None:
    """Run Module 5 (OpenFE ABFE + MM-GBSA + covalent kinetics) directly from CLI."""
    _ = method
    try:
        pose, md_res = _resolve_pose_from_cli(pose_id, pose_json, smiles, target, pdb_id, covalent_residue, mode)
        if md_json is not None:
            md_res = MDSimulationResult.model_validate_json(md_json.read_text(encoding="utf-8"))
        elif md_res is None:
            md_res = MDSimulator().simulate(pose=pose, duration_ns=duration_ns, execution_mode=mode)
        fe_res = FreeEnergyCalculator().calculate(pose=pose, md_result=md_res, execution_mode=mode)
    except ValueError as exc:
        console.print(f"[red]Free energy error: {exc}[/red]")
        raise typer.Exit(code=1) from exc

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(fe_res.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[green]Saved free energy result to {out_json}[/green]")

    summary = {
        "pose_id": fe_res.pose_id,
        "method": fe_res.method,
        "dg_mmgbsa_kcal": fe_res.dg_mmgbsa_kcal,
        "dg_fep_kcal": fe_res.dg_fep_kcal,
        "dg_fep_uncertainty_kcal": fe_res.dg_fep_uncertainty_kcal,
        "predicted_kd_nm": fe_res.predicted_kd_nm,
        "predicted_ic50_nm": fe_res.predicted_ic50_nm,
        "kinact_ki_m_inv_s_inv": fe_res.kinact_ki_m_inv_s_inv,
        "per_residue_decomposition": fe_res.per_residue_decomposition,
    }
    console.print_json(json.dumps(summary, indent=2))


@app.command("detect-pockets")
def detect_pockets_cmd(
    pdb_id: Optional[str] = typer.Option("6OIM", "--pdb-id", help="PDB identifier"),
    pdb_file: Optional[Path] = typer.Option(None, "--pdb-file", help="Optional local PDB file path"),
    top_k: int = typer.Option(5, "--top-k", help="Maximum number of pockets to return"),
    out_json: Optional[Path] = typer.Option(None, "--out", help="Optional path to save full JSON result"),
) -> None:
    """Run Blind 3D Binding Pocket Detection on a PDB ID or local PDB file."""
    pdb_content: Optional[str] = None
    if pdb_file is not None:
        if not pdb_file.is_file():
            console.print(f"[red]PDB file not found: {pdb_file}[/red]")
            raise typer.Exit(code=1)
        pdb_content = pdb_file.read_text(encoding="utf-8")
    try:
        pockets = detect_binding_pockets(
            pdb_id=None if pdb_content else pdb_id,
            pdb_content=pdb_content,
            top_k=top_k,
        )
    except (ValueError, FileNotFoundError) as exc:
        console.print(f"[red]Pocket detection error: {exc}[/red]")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"Detected Binding Pockets ({pdb_file.name if pdb_file else pdb_id})")
    table.add_column("Pocket ID", style="cyan")
    table.add_column("Center (A)", justify="right")
    table.add_column("Volume (A^3)", justify="right")
    table.add_column("Druggability", justify="right", style="bold green")
    table.add_column("Nucleophiles")

    for p in pockets:
        center = p.get("center", [0.0, 0.0, 0.0])
        nucs = ", ".join(p.get("nucleophilic_residues", [])[:6]) or "-"
        table.add_row(
            str(p.get("pocket_id", "-")),
            f"({center[0]:.1f}, {center[1]:.1f}, {center[2]:.1f})",
            f"{float(p.get('volume_a3', 0.0)):.1f}",
            f"{float(p.get('druggability_score', 0.0)):.2f}",
            nucs,
        )
    console.print(table)

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(pockets, ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"[green]Saved pocket detection result to {out_json}[/green]")


@app.command("virtual-screen")
def virtual_screen_cmd(
    library_file: Path = typer.Argument(..., help="Path to compound library (.csv, .sdf, or .smi)"),
    file_format: Optional[str] = typer.Option(None, "--format", help="csv | sdf | smi (auto-inferred from suffix)"),
    target: str = typer.Option("KRAS-G12C", "--target", help="Target protein name"),
    pdb_id: str = typer.Option("6OIM", "--pdb-id", help="PDB identifier"),
    covalent_residue: Optional[str] = typer.Option("CYS12", "--covalent-residue", help="Target nucleophilic residue"),
    min_adme: float = typer.Option(40.0, "--min-adme", help="Minimum ADME score"),
    min_logs: float = typer.Option(-6.5, "--min-logs", help="Minimum ESOL LogS"),
    max_lipinski: int = typer.Option(1, "--max-lipinski", help="Maximum Lipinski violations"),
    dock_top_k: int = typer.Option(5, "--dock-top-k", help="Top K compounds to dock"),
    max_compounds: int = typer.Option(100, "--max-compounds", help="Maximum compounds to parse"),
    ref_pharmacophore: Optional[str] = typer.Option(
        None, "--ref-pharmacophore", help="Optional reference SMILES for 3D pharmacophore scoring"
    ),
    mode: ExecutionMode = typer.Option(ExecutionMode.LOCAL, "--mode", help="Execution mode"),
    out_json: Optional[Path] = typer.Option(None, "--out", help="Optional path to save full JSON result"),
) -> None:
    """Run multi-stage Virtual Screening (ADME -> 3D Pharmacophore -> Docking) on an SDF/CSV/SMI library."""
    if not library_file.is_file():
        console.print(f"[red]Compound library file not found: {library_file}[/red]")
        raise typer.Exit(code=1)
    fmt = (file_format or library_file.suffix.lstrip(".") or "csv").strip().lower()
    content = library_file.read_text(encoding="utf-8")
    try:
        compounds = parse_compound_library(content=content, file_format=fmt, max_compounds=max_compounds)
        if not compounds:
            raise ValueError("No valid compounds parsed from library file")
        cfg = TargetConfig(target_name=target, pdb_id=pdb_id, covalent_residue=covalent_residue or None)
        result = run_virtual_screening(
            compounds=compounds,
            target=cfg,
            min_adme_score=min_adme,
            min_esol_logs=min_logs,
            max_lipinski=max_lipinski,
            dock_top_k=dock_top_k,
            reference_pharmacophore_smiles=ref_pharmacophore,
            execution_mode=mode,
        )
    except ValueError as exc:
        console.print(f"[red]Virtual screening error: {exc}[/red]")
        raise typer.Exit(code=1) from exc

    console.print(Panel.fit(f"Funnel: {result.get('funnel', {})}", title=f"Virtual Screening ({library_file.name})"))
    hit_table = Table(title="Top Virtual Screening Hits")
    hit_table.add_column("Rank", justify="right")
    hit_table.add_column("Mol ID", style="cyan")
    hit_table.add_column("ADME", justify="right")
    hit_table.add_column("LogS", justify="right")
    hit_table.add_column("Pharma Fit", justify="right")
    hit_table.add_column("Docking (kcal/mol)", justify="right")
    hit_table.add_column("Composite", justify="right", style="bold green")

    for hit in result.get("hits", [])[:20]:
        dock_val = hit.get("docking_kcal")
        pharma_val = hit.get("pharmacophore_fit")
        hit_table.add_row(
            str(hit.get("rank", "-")),
            str(hit.get("mol_id", "-")),
            f"{float(hit.get('adme_score', 0.0)):.1f}",
            f"{float(hit.get('esol_logs', 0.0)):.2f}",
            f"{float(pharma_val):.2f}" if pharma_val is not None else "-",
            f"{float(dock_val):.2f}" if dock_val is not None else "-",
            f"{float(hit.get('composite_score', 0.0)):.1f}",
        )
    console.print(hit_table)

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"[green]Saved virtual screening result to {out_json}[/green]")


@app.command("biologics")
def biologics_cmd(
    sequence: Optional[str] = typer.Option(None, "--sequence", help="Protein or antibody amino acid sequence"),
    fasta: Optional[Path] = typer.Option(None, "--fasta", help="Optional FASTA/text file containing sequence"),
    name: str = typer.Option("mAb-Candidate", "--name", help="Candidate biologic name"),
    is_antibody: bool = typer.Option(True, "--antibody/--protein", help="Apply antibody developability heuristics"),
    out_json: Optional[Path] = typer.Option(None, "--out", help="Optional path to save full JSON result"),
) -> None:
    """Run Biologics / Antibody Developability analysis (pI, PTM liabilities, SAP aggregation)."""
    raw_seq = sequence or ""
    if fasta is not None:
        if not fasta.is_file():
            console.print(f"[red]FASTA file not found: {fasta}[/red]")
            raise typer.Exit(code=1)
        lines = [ln.strip() for ln in fasta.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith(">")]
        raw_seq = "".join(lines)
    if not raw_seq.strip():
        raise typer.BadParameter("Provide --sequence or --fasta.")
    try:
        res = analyze_biologic_sequence(sequence=raw_seq, name=name, is_antibody=is_antibody)
    except ValueError as exc:
        console.print(f"[red]Biologics analysis error: {exc}[/red]")
        raise typer.Exit(code=1) from exc

    console.print(
        Panel.fit(
            f"[bold cyan]{res.get('name', name)}[/bold cyan] | Length: {res.get('length', '-')} aa\n"
            f"MW: {res.get('mw_kda', '-')} kDa | pI: {res.get('isoelectric_point', '-')} | "
            f"Charge (pH 7.4): {res.get('net_charge_ph74', '-')} | GRAVY: {res.get('gravy', '-')}\n"
            f"Developability Score: [bold green]{res.get('developability_score', '-')}[/bold green] | "
            f"Viscosity Risk: {res.get('viscosity_risk', '-')} | PTM Liabilities: {len(res.get('ptm_liabilities', []))}",
            title="Biologics Developability Summary",
        )
    )

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"[green]Saved biologics analysis to {out_json}[/green]")


def _find_available_port(host: str, preferred_port: int, max_attempts: int = 20) -> int:
    """Return preferred_port if free, otherwise step upward until an open port is found."""
    bind_host = "127.0.0.1" if host == "0.0.0.0" else host
    for offset in range(max_attempts):
        candidate = preferred_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((bind_host, candidate))
                return candidate
            except OSError:
                continue
    return preferred_port


def _get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


@app.command()
def serve(
    host: str = typer.Option(os.getenv("HOST", "127.0.0.1"), "--host", help="Bind address (use 0.0.0.0 for LAN/external access)"),
    port: int = typer.Option(int(os.getenv("PORT", "8088")), "--port", envvar="PORT"),
    public: bool = typer.Option(False, "--public", help="Bind 0.0.0.0 so non-localhost / cross-subnet users can connect"),
    token: Optional[str] = typer.Option(None, "--token", envvar="WEBUI_ACCESS_TOKEN", help="Optional access passcode for remote WebUI users"),
    reload: bool = typer.Option(False, "--reload"),
) -> None:
    """Start the FastAPI Web Dashboard + AI Copilot server."""
    bind_host = "0.0.0.0" if public else host
    if token is not None:
        os.environ["WEBUI_ACCESS_TOKEN"] = token.strip()

    selected_port = _find_available_port(bind_host, port)
    if selected_port != port:
        console.print(f"[yellow]Port {port} is busy; switching to available port {selected_port}.[/yellow]")

    auth_enabled = bool(os.getenv("WEBUI_ACCESS_TOKEN", "").strip())
    console.print(f"[bold green]Starting BioNeMo Drug Discovery Platform on http://{bind_host}:{selected_port}[/bold green]")
    if bind_host == "0.0.0.0":
        lan_ip = _get_lan_ip()
        console.print(f"[cyan]LAN / Cross-Subnet URL:[/cyan] http://{lan_ip}:{selected_port}")
        if not auth_enabled:
            console.print("[bold yellow]WARNING: Binding 0.0.0.0 without WEBUI_ACCESS_TOKEN! Set --token or WEBUI_ACCESS_TOKEN for remote security.[/bold yellow]")
        else:
            console.print("[cyan]Access Token Protection:[/cyan] ENABLED")
    uvicorn.run("app.main:app", host=bind_host, port=selected_port, reload=reload)


if __name__ == "__main__":
    app()
