---
name: bionemo-drug-discovery
description: Anthropic Claude + NVIDIA BioNeMo open-source drug discovery skill integrating CovDocker, AutoDock Vina, REINVENT4/MolMIM, ADMET-AI/RDKit, OpenMM/GROMACS, and OpenFE/MM-GBSA.
---

# BioNeMo + Open-Source Drug Discovery Skill

Use this skill when designing, screening, docking, simulating, and scoring small-molecule or covalent inhibitors via Anthropic Claude Science and NVIDIA BioNeMo.

## Integrated 5-Module Toolchain
1. **Docking (`CovDocker`, `AutoDock Vina/GPU`, `BioNeMo DiffDock`)**
   - Supports both covalent warhead docking (`Acrylamide`, `Chloroacetamide`, `Cyanoacrylamide`, `Vinyl sulfone`, `Sulfonyl fluoride`, `Epoxide`, `Boronic acid`, `Nitrile`) against nucleophilic residues (`CYS12`, `CYS797`, `CYS145`, `SER`, `LYS`) and non-covalent AutoDock Vina scoring.
2. **Skeleton Generation (`REINVENT 4`, `DiffSBDD`, `BioNeMo MolMIM`)**
   - Supports `scaffold_hopping`, `r_group`, `linker`, and `covalent_focused` generation with QED, SA Score, and Tanimoto diversity tracking.
3. **Solubility & ADME-Tox Screening (`ADMET-AI`, `RDKit ESOL`)**
   - Computes Delaney ESOL $\log S$, aqueous solubility ($\text{mg/mL}$), Lipinski violations, PAINS alerts, HIA, BBB, Caco-2, CYP450 panel, hERG, Ames, and DILI.
4. **Molecular Dynamics (`OpenMM`, `GROMACS`)**
   - Evaluates complex equilibration, protein/ligand RMSD, H-bond occupancy, and pocket stability, and exports runnable `OpenMM` Python & `Slurm` GPU batch scripts.
5. **Binding Affinity & Free Energy (`OpenFE ABFE/RBFE`, `MM-GBSA/MM-PBSA`)**
   - Computes $\Delta G_{\text{bind}}$ energy components ($\Delta E_{\text{vdW}}, \Delta E_{\text{elec}}, \Delta G_{\text{polar}}, \Delta G_{\text{SASA}}, -T\Delta S$), predicted $K_d/\text{IC}_{50}$, per-residue hot-spots, and two-step covalent kinetics ($K_I, k_{\text{inact}}, k_{\text{inact}}/K_I$).

## Quick Invocation
- **MCP Server**: `python -m mcp_server.server`
- **Web Dashboard + API**: `python cli.py serve --port 8088`
- **Workflow CLI**: `python cli.py run-workflow workflows/kras_g12c_covalent_discovery.yaml --mode local`
