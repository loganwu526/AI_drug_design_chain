# Anthropic Claude × NVIDIA BioNeMo Open-Source Drug Discovery Platform

將 **Anthropic Claude / Local LLM (Ollama · OpenRouter · Groq · Gemini)** 與 **NVIDIA BioNeMo (NIM Microservices + Agent Toolkit)** 串接 **8 大開源藥物探索與生物製劑模組（對標 Discovery Studio 等級）** 的統一計算平台：

1. **Docking Software (分子對接)**：`CovDocker`（共價彈頭對接至 `CYS/SER/LYS`）+ `AutoDock Vina v1.2.5 / AutoDock-GPU`（多核平行非共價對接）+ `BioNeMo DiffDock`
2. **Skeleton Generative Software (骨架生成)**：`REINVENT 4` / `DiffSBDD` + `RDKit SMARTS/BRICS` + `BioNeMo MolMIM`（Scaffold Hopping、R-Group Decoration、共價彈頭保留）
3. **Screening Software (溶解度與 ADME 篩選)**：`ADMET-AI` + `RDKit`（Delaney ESOL $\log S$、水溶性 $\text{mg/mL}$、Lipinski、PAINS/Brenk、BOILED-Egg HIA/BBB、CYP450、hERG/Ames/DILI）
4. **MD Simulation (分子動力學)**：3D Velocity-Verlet Langevin (BAOAB) + Kabsch SVD RMSD + `OpenMM` / `GROMACS` 顯式溶劑腳本匯出
5. **Binding Affinity & Free Energy (親和力與自由能計算)**：`OpenFE` 多視窗 Zwanzig FEP + 3D Pairwise `MM-GBSA` 能量拆解、預測 $K_d / \text{IC}_{50}$、逐殘基熱點貢獻與共價動力學 $k_{\text{inact}}/K_I$
6. **Pocket Detection, 3D Pharmacophore & 2D Interaction (口袋探測、藥效團與 2D 互動圖)**：Blind 3D 凹腔網格偵測（`cKDTree` + 7 軸 PSP + 記憶體快取 + 自訂 `.pdb` 上傳閉環）、`ETKDGv3` 多構象 3D 藥效團比對與 Discovery Studio 風格 SVG 2D 配體-殘基交互作用圖
7. **High-Throughput Virtual Screening (化合物庫虛擬篩選)**：支援 `.sdf` / `.csv` / `.smi` 上傳、ADME → 3D 藥效團 → 多核平行容錯對接漏斗，以及 CSV 命中表 / SDF(PDB) 構型一鍵匯出
8. **Biologics & Antibody Developability (生物製劑與抗體可開發性評估)**：支援 **VH + VL 雙鏈輸入**、IMGT/Kabat CDR1–CDR3 區段切分、PTM 降解熱點（CDR 區自動升級風險權重與徽章標註）、7-mer 類 SAP 疏水聚集曲線、黏度風險與工程突變建議

> 📘 **完整操作手冊**：請參閱 **[USER_GUIDE.md (8 大科學模組完整使用教學文件)](file:///d:/AI_docking/USER_GUIDE.md)**，內含 3Dmol.js 完整蛋白質緞帶/表面/口袋球體教學、背景任務進度佇列、AI 科學助手設定、全套 CLI/YAML/10 大 MCP 工具指南，以及跨網段與 Railway 雲端部署教學。

---

## 快速啟動

### 1. 設定環境變數（可選；零設定即可完全離線執行全部 8 大模組）
複製 [.env.example](file:///d:/AI_docking/.env.example) 為 `.env`：
- **Local LLM / OpenAI 相容雲端模型**：設定 `LOCAL_LLM_BASE_URL` 與 `LOCAL_LLM_MODEL`（本機 Ollama 如 `http://127.0.0.1:11434` + `gemma4:e4b` 免金鑰）；若串接 **OpenRouter / Groq / Google Gemini (OpenAI 相容端點)**，補填 `LOCAL_LLM_API_KEY` 即可自動附帶 Bearer 驗證。
- **Anthropic Claude**：填入 `ANTHROPIC_API_KEY` 即啟用雲端 Claude SAR 判讀與多輪科學助手；未填時自動切換 Local LLM 或本地藥物化學推論引擎。
- **NVIDIA BioNeMo NIM**：填入 `NGC_API_KEY` 即時呼叫 MolMIM / DiffDock NIM；未填時無縫使用本地開源計算引擎。
- **跨網段與雲端安全**：設定 `WEBUI_ACCESS_TOKEN` 啟用密碼解鎖與 API Bearer 驗證；必要時可透過 `CORS_ALLOW_ORIGINS` 指定允許來源網域。

### 2. 啟動 Web 視覺化儀表板 + 3Dmol.js + AI 科學助手
```powershell
# 本機啟動（內建非阻塞背景任務進度佇列與 3Dmol.js 蛋白質緞帶/口袋檢視）
python cli.py serve --port 8088

# 跨網段公開啟動並啟用密碼保護
python cli.py serve --public --port 8088 --token MySecretToken
```
開啟瀏覽器前往 `http://127.0.0.1:8088`。跨網段外網 HTTPS 通道可使用 [scripts/expose_webui.ps1](file:///d:/AI_docking/scripts/expose_webui.ps1)（支援 `-Mode ssh-tunnel` / `cloudflared` / `firewall`）。

### 3. Railway 雲端一鍵部署 (Dockerfile + Volume)
專案根目錄已內建 [Dockerfile](file:///d:/AI_docking/Dockerfile)（Python 3.12 + RDKit + Linux x86_64 AutoDock Vina v1.2.5）與 [railway.json](file:///d:/AI_docking/railway.json)（`/api/health` 健康檢查）：
1. 在 Railway 匯入此 Repository（自動以 Dockerfile 建置）。
2. 於 **Variables** 設定 `WEBUI_ACCESS_TOKEN`（必設保護），並選設 `LOCAL_LLM_BASE_URL` + `LOCAL_LLM_MODEL` + `LOCAL_LLM_API_KEY`（如 OpenRouter / Groq / Gemini）或 `ANTHROPIC_API_KEY`。
3. 掛載 **Railway Volume** 至 `/app/data/runs`（或 `/app/data`）持久化歷史實驗報告與上傳的自訂靶點 `.pdb`。詳細步驟見 [USER_GUIDE.md 第 7 章](file:///d:/AI_docking/USER_GUIDE.md#7-跨網段安全存取railway-雲端部署與-docker--slurm-hpc)。

### 4. 命令列工具 (CLI Workflow & 8 大模組指令)
```powershell
# 查看系統能力與開源引擎狀態
python cli.py status

# 執行 KRAS G12C 共價抑制劑完整 5 階段 YAML 管線
python cli.py run-workflow workflows/kras_g12c_covalent_discovery.yaml --mode local --out report_kras.json

# 單獨執行分子對接 / 動力學 / 自由能
python cli.py dock --smiles "C=CC(=O)N1CCN(c2nc(=O)n3cc(C)c(c4c(O)cccc4)cc3n2)CC1" --target KRAS-G12C --covalent-residue CYS12
python cli.py md --smiles "C=CC(=O)N1CCN(c2nc(=O)n3cc(C)c(c4c(O)cccc4)cc3n2)CC1" --target KRAS-G12C --duration-ns 50
python cli.py free-energy --smiles "C=CC(=O)N1CCN(c2nc(=O)n3cc(C)c(c4c(O)cccc4)cc3n2)CC1" --target KRAS-G12C

# 模組 6–8：盲探結合口袋、化合物庫虛擬篩選、抗體/生物製劑可開發性
python cli.py detect-pockets --pdb-id 6OIM --top-k 5
python cli.py virtual-screen library.csv --target KRAS-G12C --pdb-id 6OIM --dock-top-k 5
python cli.py biologics --name Trastuzumab-VH --sequence "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
```

### 5. 啟動 MCP Server（10 大工具，供 Claude Desktop / Claude Code 調用）
```powershell
python -m mcp_server.server
```
涵蓋 `generate_molecular_scaffolds`、`screen_solubility_and_adme`、`run_molecular_docking`、`run_md_simulation`、`calculate_binding_free_energy`、`run_full_bionemo_pipeline`、`detect_binding_pockets_tool`、`analyze_pharmacophore_tool`、`run_virtual_screening_tool` 與 `analyze_biologic_developability_tool`。

Claude Desktop 設定範例（`claude_desktop_config.json`）：
```json
{
  "mcpServers": {
    "bionemo-drug-discovery": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "d:/AI_docking"
    }
  }
}
```

### 6. 本機 Docker / WSL2 與 Remote HPC GPU 部署
- **Docker / WSL2 完整生科環境**：
  ```powershell
  docker compose -f deploy/docker-compose.yml up --build
  ```
- **Remote Linux GPU Slurm 叢集**：參閱 [deploy/slurm_template.sh](file:///d:/AI_docking/deploy/slurm_template.sh) 或在 UI / CLI 選擇 `--mode remote_hpc` 自動產出 Slurm 批次腳本。

### 7. 執行自動化測試
```powershell
python -m pytest -v
```
