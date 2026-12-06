"""MCP Server exposing Modules 1–5 and Full BioNeMo Pipeline to Claude Desktop / Claude Code."""

from __future__ import annotations

import json
from typing import Any

from mcp.server import MCPServer

from core.bionemo_client import BioNeMoClient
from core.models import ExecutionMode, GenerationMode, PipelineRequest, TargetConfig
from core.pipeline import DrugDiscoveryPipeline
from modules.biologics import analyze_biologic_sequence, simulate_point_mutations
from modules.docking import run_docking_suite
from modules.external_fetch import fetch_alphafold_pdb, fetch_pubchem_smiles, fetch_rcsb_pdb
from modules.free_energy import FreeEnergyCalculator
from modules.generative import SkeletonGenerator
from modules.md_simulation import MDSimulator
from modules.pharmacophore import (
    analyze_2d_interactions,
    extract_pharmacophore,
    extract_receptor_pharmacophore,
    screen_pharmacophore,
)
from modules.pocket_detection import detect_binding_pockets
from modules.sar_mmp import (
    analyze_matched_molecular_pairs,
    analyze_rgroup_decomposition,
    compute_enrichment_metrics,
    recompute_mpo_ranking,
)
from modules.screening import ADMEScreener
from modules.validation import run_redocking_validation
from modules.virtual_screening import parse_compound_library, run_virtual_screening

mcp = MCPServer(
    name="bionemo-drug-discovery",
    instructions=(
        "Unified Anthropic Claude + NVIDIA BioNeMo open-source drug discovery MCP server "
        "(CovDocker, AutoDock Vina, REINVENT4/MolMIM, ADMET-AI/RDKit, OpenMM/GROMACS, OpenFE/MM-GBSA, "
        "Blind Pocket Detection, 3D Pharmacophore, Virtual Screening, and Biologics Developability)."
    ),
)

_generator = SkeletonGenerator()
_bionemo = BioNeMoClient()
_md_sim = MDSimulator()
_fe_calc = FreeEnergyCalculator()
_pipeline = DrugDiscoveryPipeline()


def _parse_center(center: list[float] | None) -> tuple[float, float, float] | None:
    if center is None:
        return None
    if len(center) != 3:
        raise ValueError("binding_site_center must contain exactly 3 coordinates [x, y, z]")
    return (float(center[0]), float(center[1]), float(center[2]))


@mcp.tool()
def generate_molecular_scaffolds(
    seed_smiles: str,
    mode: str = "scaffold_hopping",
    num_candidates: int = 6,
    preserve_warhead: bool = True,
    use_bionemo_nim: bool = True,
) -> str:
    """Module 2: Generate novel molecular scaffolds/analogs using REINVENT4/DiffSBDD/BioNeMo MolMIM."""
    molmim_smiles: list[str] = []
    if use_bionemo_nim and _bionemo.is_configured:
        nim_resp = _bionemo.molmim_generate(seed_smiles, num_molecules=max(2, num_candidates // 2))
        molmim_smiles = nim_resp.get("molecules", [])
    results = _generator.generate(
        seed_smiles=seed_smiles,
        mode=mode,
        num_candidates=num_candidates,
        preserve_warhead=preserve_warhead,
        external_smiles=molmim_smiles,
    )
    return json.dumps([r.model_dump() for r in results], ensure_ascii=False, indent=2)


@mcp.tool()
def screen_solubility_and_adme(
    smiles_list: list[str],
    adme_min_score: float = 45.0,
    min_esol_logs: float = -6.5,
) -> str:
    """Module 3: Screen aqueous solubility (ESOL LogS, mg/mL) & ADME-Tox (ADMET-AI + RDKit)."""
    screener = ADMEScreener(adme_min_score=adme_min_score, min_esol_logs=min_esol_logs)
    pairs = [(f"MOL-{i:03d}", smi) for i, smi in enumerate(smiles_list, start=1)]
    results = screener.screen_batch(pairs)
    return json.dumps([r.model_dump() for r in results], ensure_ascii=False, indent=2)


@mcp.tool()
def run_molecular_docking(
    smiles: str,
    target_name: str = "KRAS-G12C",
    pdb_id: str = "6OIM",
    covalent_residue: str | None = "CYS12",
    engines: list[str] | None = None,
    binding_site_center: list[float] | None = None,
    include_pdb_block: bool = False,
    execution_mode: str = "local",
) -> str:
    """Module 1: Run CovDocker (covalent) & AutoDock Vina (non-covalent) docking."""
    target = TargetConfig(
        target_name=target_name,
        pdb_id=pdb_id,
        covalent_residue=covalent_residue,
        binding_site_center=_parse_center(binding_site_center),
    )
    poses = run_docking_suite(
        mol_id="MOL-001",
        smiles=smiles,
        target=target,
        engines=engines or (["CovDocker", "AutoDock-Vina"] if target.covalent_residue else ["AutoDock-Vina"]),
        execution_mode=ExecutionMode(execution_mode),
    )
    compact: list[dict[str, Any]] = []
    for p in poses:
        d = p.model_dump()
        d["pdb_lines_count"] = len(p.pdb_block.splitlines())
        if not include_pdb_block:
            d.pop("pdb_block", None)
        compact.append(d)
    return json.dumps(compact, ensure_ascii=False, indent=2)


@mcp.tool()
def run_md_simulation(
    smiles: str,
    target_name: str = "KRAS-G12C",
    pdb_id: str = "6OIM",
    covalent_residue: str | None = "CYS12",
    duration_ns: float = 50.0,
    temperature_k: float = 310.0,
    engine: str = "OpenMM",
    engines: list[str] | None = None,
    binding_site_center: list[float] | None = None,
    execution_mode: str = "local",
) -> str:
    """Module 4: Run OpenMM / GROMACS explicit-solvent MD complex stability simulation."""
    target = TargetConfig(
        target_name=target_name,
        pdb_id=pdb_id,
        covalent_residue=covalent_residue,
        binding_site_center=_parse_center(binding_site_center),
    )
    dock_engines = engines or (["CovDocker"] if target.covalent_residue else ["AutoDock-Vina"])
    poses = run_docking_suite(
        mol_id="MOL-001",
        smiles=smiles,
        target=target,
        engines=dock_engines,
        execution_mode=ExecutionMode(execution_mode),
    )
    best_pose = min(poses, key=lambda p: p.binding_energy_kcal)
    md_res = _md_sim.simulate(
        pose=best_pose,
        duration_ns=duration_ns,
        temperature_k=temperature_k,
        engine=engine,
        execution_mode=ExecutionMode(execution_mode),
    )
    return json.dumps(md_res.model_dump(), ensure_ascii=False, indent=2)


@mcp.tool()
def calculate_binding_free_energy(
    smiles: str,
    target_name: str = "KRAS-G12C",
    pdb_id: str = "6OIM",
    covalent_residue: str | None = "CYS12",
    duration_ns: float = 50.0,
    temperature_k: float = 310.0,
    md_engine: str = "OpenMM",
    engines: list[str] | None = None,
    binding_site_center: list[float] | None = None,
    execution_mode: str = "local",
) -> str:
    """Module 5: Calculate OpenFE ABFE + MM-GBSA free energy, Kd, IC50, and covalent k_inact/K_I."""
    target = TargetConfig(
        target_name=target_name,
        pdb_id=pdb_id,
        covalent_residue=covalent_residue,
        binding_site_center=_parse_center(binding_site_center),
    )
    dock_engines = engines or (["CovDocker"] if target.covalent_residue else ["AutoDock-Vina"])
    poses = run_docking_suite(
        mol_id="MOL-001",
        smiles=smiles,
        target=target,
        engines=dock_engines,
        execution_mode=ExecutionMode(execution_mode),
    )
    best_pose = min(poses, key=lambda p: p.binding_energy_kcal)
    md_res = _md_sim.simulate(
        pose=best_pose,
        duration_ns=duration_ns,
        temperature_k=temperature_k,
        engine=md_engine,
        execution_mode=ExecutionMode(execution_mode),
    )
    fe_res = _fe_calc.calculate(
        pose=best_pose,
        md_result=md_res,
        execution_mode=ExecutionMode(execution_mode),
    )
    return json.dumps(fe_res.model_dump(), ensure_ascii=False, indent=2)


@mcp.tool()
def run_full_bionemo_pipeline(
    seed_smiles: str,
    target_name: str = "KRAS-G12C",
    pdb_id: str = "6OIM",
    covalent_residue: str | None = "CYS12",
    generation_mode: str = "scaffold_hopping",
    num_candidates: int = 6,
    adme_min_score: float = 45.0,
    min_esol_logs: float = -6.5,
    docking_engines: list[str] | None = None,
    md_duration_ns: float = 50.0,
    md_top_k: int = 3,
    use_bionemo_nim: bool = True,
    llm_provider: str = "auto",
    local_model: str | None = None,
    binding_site_center: list[float] | None = None,
    execution_mode: str = "local",
) -> str:
    """Run the complete 5-stage Anthropic Claude + BioNeMo drug discovery pipeline."""
    target = TargetConfig(
        target_name=target_name,
        pdb_id=pdb_id,
        covalent_residue=covalent_residue,
        binding_site_center=_parse_center(binding_site_center),
    )
    resolved_engines = docking_engines or (
        ["CovDocker", "AutoDock-Vina"] if target.covalent_residue else ["AutoDock-Vina"]
    )
    req = PipelineRequest(
        project_name=f"MCP-{target_name}",
        seed_smiles=seed_smiles,
        target=target,
        generation_mode=GenerationMode(generation_mode),
        num_candidates=num_candidates,
        adme_min_score=adme_min_score,
        min_esol_logs=min_esol_logs,
        docking_engines=resolved_engines,
        md_duration_ns=md_duration_ns,
        md_top_k=md_top_k,
        use_bionemo_nim=use_bionemo_nim,
        llm_provider=llm_provider,
        local_model=local_model,
        execution_mode=ExecutionMode(execution_mode),
    )
    report = _pipeline.run_pipeline(req)
    summary = {
        "run_id": report.run_id,
        "target": report.target.model_dump(),
        "funnel_counts": report.funnel_counts,
        "nim_provenance": report.nim_provenance,
        "lead_ranking": [lead.model_dump() for lead in report.lead_ranking],
        "claude_sar_summary": report.claude_sar_summary,
    }
    return json.dumps(summary, ensure_ascii=False, indent=2)


@mcp.tool()
def detect_binding_pockets_tool(
    pdb_id: str | None = "6OIM",
    pdb_content: str | None = None,
    top_k: int = 5,
) -> str:
    """Blind 3D binding pocket detection from a PDB ID or raw PDB text (returns centers, volumes, druggability, nucleophiles)."""
    pockets = detect_binding_pockets(pdb_id=pdb_id, pdb_content=pdb_content, top_k=top_k)
    return json.dumps(
        {
            "pdb_id": pdb_id,
            "source": "custom_pdb" if pdb_content else "pdb_id",
            "count": len(pockets),
            "pockets": pockets,
        },
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool()
def analyze_pharmacophore_tool(
    reference_smiles: str,
    candidate_smiles: list[str] | None = None,
    min_fit_score: float = 0.4,
) -> str:
    """Extract 3D pharmacophore features from a reference ligand and optionally screen candidate SMILES."""
    pharma = extract_pharmacophore(reference_smiles)
    screening_results: list[dict[str, Any]] = []
    if candidate_smiles:
        candidates = [{"mol_id": f"CAND-{i:03d}", "smiles": smi} for i, smi in enumerate(candidate_smiles, start=1)]
        screening_results = screen_pharmacophore(
            reference_smiles=reference_smiles,
            candidates=candidates,
            min_fit_score=min_fit_score,
        )
    return json.dumps(
        {
            "reference_smiles": reference_smiles,
            "pharmacophore": pharma,
            "screening_results": screening_results,
        },
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool()
def run_virtual_screening_tool(
    library_text: str | None = None,
    file_format: str = "csv",
    smiles_list: list[str] | None = None,
    target_name: str = "KRAS-G12C",
    pdb_id: str = "6OIM",
    covalent_residue: str | None = "CYS12",
    min_adme_score: float = 40.0,
    min_esol_logs: float = -6.5,
    max_lipinski: int = 1,
    dock_top_k: int = 5,
    max_compounds: int = 100,
    reference_pharmacophore_smiles: str | None = None,
    docking_engines: list[str] | None = None,
    binding_site_center: list[float] | None = None,
    execution_mode: str = "local",
) -> str:
    """Run high-throughput Virtual Screening (CSV/SDF/SMI parsing -> ADME -> optional 3D Pharmacophore -> Docking)."""
    compounds: list[dict[str, str]] = []
    if library_text:
        compounds.extend(
            parse_compound_library(
                content=library_text,
                file_format=file_format,
                max_compounds=max_compounds,
            )
        )
    if smiles_list:
        remaining = max(0, max_compounds - len(compounds))
        for idx, smi in enumerate(smiles_list[:remaining], start=len(compounds) + 1):
            compounds.append({"mol_id": f"VS-{idx:03d}", "smiles": smi})
    if not compounds:
        raise ValueError("Provide library_text or smiles_list with at least one valid compound")

    target = TargetConfig(
        target_name=target_name,
        pdb_id=pdb_id,
        covalent_residue=covalent_residue,
        binding_site_center=_parse_center(binding_site_center),
    )
    result = run_virtual_screening(
        compounds=compounds,
        target=target,
        min_adme_score=min_adme_score,
        min_esol_logs=min_esol_logs,
        max_lipinski=max_lipinski,
        dock_top_k=dock_top_k,
        reference_pharmacophore_smiles=reference_pharmacophore_smiles,
        docking_engines=docking_engines,
        execution_mode=ExecutionMode(execution_mode),
    )
    return json.dumps(result, ensure_ascii=False, indent=2)


@mcp.tool()
def analyze_biologic_developability_tool(
    sequence: str,
    name: str = "mAb-Candidate",
    is_antibody: bool = True,
    light_chain_sequence: str | None = None,
    mutations: list[str] | None = None,
    pdb_content: str | None = None,
) -> str:
    """Analyze protein/antibody sequence developability (VH/VL, MW, pI, GRAVY, PTM, SAP, 3D SASA, point mutations)."""
    if mutations:
        result = simulate_point_mutations(
            sequence=sequence,
            mutations=mutations,
            name=name,
            is_antibody=is_antibody,
            light_chain_sequence=light_chain_sequence,
        )
    else:
        result = analyze_biologic_sequence(
            sequence=sequence,
            name=name,
            is_antibody=is_antibody,
            light_chain_sequence=light_chain_sequence,
            pdb_content=pdb_content,
        )
    return json.dumps(result, ensure_ascii=False, indent=2)


@mcp.tool()
def analyze_2d_interactions_tool(pdb_block: str, smiles: str) -> str:
    """Analyze 2D ligand-receptor interactions (covalent, H-bond, salt bridge, pi-stacking, hydrophobic) from a complex PDB."""
    result = analyze_2d_interactions(pdb_block=pdb_block, smiles=smiles)
    return json.dumps(result, ensure_ascii=False, indent=2)


@mcp.tool()
def extract_receptor_pharmacophore_tool(
    pdb_id: str | None = "6OIM",
    pdb_content: str | None = None,
    pocket_center: list[float] | None = None,
    radius: float = 8.0,
) -> str:
    """Derive a ligand-complementary 3D receptor pharmacophore around a binding pocket."""
    result = extract_receptor_pharmacophore(
        pdb_id=pdb_id,
        pdb_content=pdb_content,
        pocket_center=pocket_center,
        radius=radius,
    )
    return json.dumps(result, ensure_ascii=False, indent=2)


@mcp.tool()
def fetch_external_structure_tool(
    source: str = "rcsb",
    identifier: str = "6OIM",
    save: bool = True,
) -> str:
    """Fetch receptor structures or compound SMILES from RCSB PDB ('rcsb'), AlphaFold DB ('alphafold'), or PubChem ('pubchem')."""
    src = (source or "rcsb").strip().lower()
    if src == "rcsb":
        result = fetch_rcsb_pdb(pdb_id=identifier, save=save)
    elif src == "alphafold":
        result = fetch_alphafold_pdb(uniprot_id=identifier, save=save)
    elif src == "pubchem":
        result = fetch_pubchem_smiles(query=identifier)
    else:
        raise ValueError(f"Unsupported external source '{source}'. Expected 'rcsb', 'alphafold', or 'pubchem'.")
    return json.dumps(result, ensure_ascii=False, indent=2)


@mcp.tool()
def run_redocking_validation_tool(
    pdb_id: str = "6OIM",
    pdb_content: str | None = None,
    ligand_resname: str | None = None,
    reference_smiles: str | None = None,
    execution_mode: str = "local",
) -> str:
    """Run co-crystal ligand redocking validation with AutoDock-Vina and real-space RMSD traffic-light scoring."""
    result = run_redocking_validation(
        pdb_id=pdb_id,
        pdb_content=pdb_content,
        ligand_resname=ligand_resname,
        reference_smiles=reference_smiles,
        execution_mode=ExecutionMode(execution_mode),
    )
    return json.dumps(result, ensure_ascii=False, indent=2)


@mcp.tool()
def analyze_sar_mmp_tool(
    molecules: list[dict[str, Any]],
    core_smiles: str | None = None,
    max_pairs: int = 30,
    weights: dict[str, float] | None = None,
    active_ids: list[str] | None = None,
) -> str:
    """Run R-Group Decomposition, Matched Molecular Pair (MMP) analysis, optional MPO re-ranking, and VS enrichment."""
    rgroup = analyze_rgroup_decomposition(molecules=molecules, core_smiles=core_smiles)
    mmp_pairs = analyze_matched_molecular_pairs(molecules=molecules, max_pairs=max_pairs)
    payload: dict[str, Any] = {
        "rgroup": rgroup,
        "mmp_pairs": mmp_pairs,
    }
    if weights is not None or any(
        any(k in m for k in ("dg_fep_kcal", "overall_lead_score", "adme_score"))
        for m in molecules
    ):
        payload["mpo_ranking"] = recompute_mpo_ranking(leads=molecules, weights=weights)
    if active_ids:
        payload["enrichment"] = compute_enrichment_metrics(hits=molecules, active_ids=active_ids)
    return json.dumps(payload, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    mcp.run(transport="stdio")
