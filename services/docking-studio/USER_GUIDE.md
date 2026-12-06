# Anthropic Claude × NVIDIA BioNeMo 藥物開發平台完整使用教學 (User Guide)

本教學文件提供 `d:\AI_docking` 平台的完整操作指南，涵蓋 **8 大真實科學計算模組（對標 Discovery Studio 等級）**、**環境與 Local LLM / OpenAI 相容金鑰設定**、**Web 視覺化儀表板（3Dmol.js 緞帶/表面/口袋球體 + 背景任務進度條 + AI Copilot）**、**CLI 命令列與 YAML 自動化工作流**、**10 大 Anthropic MCP 工具串接**、**自訂蛋白質靶點 (.pdb) 上傳閉環**，以及 **跨網段安全公開、Railway 雲端部署與 HPC 叢集部署**。

---

## 目錄
1. [平台架構與 8 大真實科學計算模組](#1-平台架構與-8-大真實科學計算模組)
2. [環境需求與 `.env` 設定（含 Local LLM / API Key / CORS）](#2-環境需求與-env-設定含-local-llm--api-key--cors)
3. [介面一：Web 視覺化儀表板與 AI 科學助手教學](#3-介面一web-視覺化儀表板與-ai-科學助手教學)
4. [介面二：CLI 命令列工具與 YAML 工作流教學](#4-介面二cli-命令列工具與-yaml-工作流教學)
5. [介面三：Anthropic MCP Server（10 大工具）與 Agent Skill 串接](#5-介面三anthropic-mcp-server10-大工具與-agent-skill-串接)
6. [進階實戰：自訂蛋白質靶點 (.pdb) 上傳閉環與自動口袋偵測](#6-進階實戰自訂蛋白質靶點-pdb-上傳閉環與自動口袋偵測)
7. [跨網段安全存取、Railway 雲端部署與 Docker / Slurm HPC](#7-跨網段安全存取railway-雲端部署與-docker--slurm-hpc)
8. [常見問題與故障排除 (FAQ & Troubleshooting)](#8-常見問題與故障排除-faq--troubleshooting)

---

## 1. 平台架構與 8 大真實科學計算模組

本平台將 **Anthropic Claude / Local LLM（Ollama 或 OpenAI 相容雲端模型）** 與 **NVIDIA BioNeMo NIM** 及 **8 大開源真實計算化學與生物製劑模組** 整合於單一工作台，涵蓋從小分子靶點口袋探測、骨架生成、ADME 篩選、共價/非共價分子對接、分子動力學模擬、結合自由能計算、化合物庫高通量虛擬篩選，到抗體/生物製劑可開發性評估之完整研發鏈路：

```
靶點晶體結構 (RCSB PDB / 自訂 .pdb 上傳) + 種子分子 / 化合物庫 / 抗體序列
   │
   ├─► [模組 6] 口袋探測、3D 藥效團與 2D 交互作用圖
   │     Blind 3D 網格凹腔偵測 (cKDTree + 7 軸 PSP + 快取) + ETKDGv3 多構象 3D 藥效團 + DS 風格 2D 互動圖
   │
   ├─► [模組 2] 骨架生成 (Skeleton Generative)
   │     RDKit SMARTS 反應轉換 + BRICS 逆合成碎裂重組 + BioNeMo MolMIM
   │
   ├─► [模組 3] 溶解度與 ADME 篩選 (Screening & ADME)
   │     RDKit 精確理化描述符 + Delaney ESOL logS + PAINS/Brenk + BOILED-Egg + ADMET-AI
   │
   ├─► [模組 1] 分子對接 (Molecular Docking: CovDocker + AutoDock Vina)
   │     AutoDock Vina v1.2.5 真實晶體口袋對接（多核平行）+ CovDocker 共價反應座標弛豫 (CYS/SER/LYS)
   │
   ├─► [模組 4] 分子動力學模擬 (Molecular Dynamics)
   │     3D Velocity-Verlet Langevin (BAOAB) 顯式力場積分 + Kabsch SVD RMSD + OpenMM / GROMACS 腳本
   │
   ├─► [模組 5] 結合自由能與親和力 (Binding Affinity & Free Energy)
   │     3D Pairwise MM-GBSA (vdW/Elec/GB/SASA/-TΔS) + Zwanzig 多 λ 煉金術 FEP + 共價 k_inact/K_I
   │
   ├─► [模組 7] 化合物庫高通量虛擬篩選 (Virtual Screening)
   │     SDF / CSV / SMI 上傳解析 → ADME/Lipinski → 3D 藥效團 → 多核平行容錯對接 → CSV / SDF 匯出
   │
   └─► [模組 8] 生物製劑與抗體可開發性評估 (Biologics Developability)
         VH + VL 雙鏈輸入 + IMGT/Kabat CDR1–CDR3 切分與 PTM 熱點標註 + 7-mer 類 SAP 疏水聚集曲線
```

### 各模組真實科學運算明細

| 模組 | 核心檔案 | 真實科學計算方法與物理模型 |
| :--- | :--- | :--- |
| **1. 分子對接** | [modules/docking.py](file:///d:/AI_docking/modules/docking.py) | 使用 `RDKit ETKDGv3 + MMFF94s` 產生 3D 最低能量構型並轉為帶 Gasteiger 電荷與可旋轉鍵樹的 `.pdbqt`；從 [data/targets/](file:///d:/AI_docking/data/targets) 的真實晶體結構裁切 `12.0 Å` 口袋，呼叫 AutoDock Vina v1.2.5（Windows [bin/vina.exe](file:///d:/AI_docking/bin/vina.exe) 或 Linux `/usr/local/bin/vina`）進行受限多核平行對接；共價模式 (`CovDocker`) 對 `CYS/SER/LYS` 親核原子執行多構型旋轉搜尋與受約束弛豫，收斂至共價鍵長 `~1.82 Å`。 |
| **2. 骨架生成** | [modules/generative.py](file:///d:/AI_docking/modules/generative.py) | 執行 RDKit `AllChem.ReactionFromSmarts` 芳香雜環等排體置換 (`scaffold_hopping`)、官能基修飾 (`r_group`)、共價彈頭安裝 (`covalent_focused`) 與 `BRICS.BRICSDecompose/Build` (`linker` / `de_novo`)，並可串接 BioNeMo MolMIM；即時計算 `MurckoScaffold`、Bickerton `QED`、Ertl `SA Score` 與 `MorganGenerator` (ECFP4, 2048-bit) Tanimoto 相似度。 |
| **3. 溶解度與 ADME** | [modules/screening.py](file:///d:/AI_docking/modules/screening.py) | 計算 RDKit 精確理化性質 (`ExactMolWt`, `MolLogP`, `CalcTPSA`, `FractionCSP3`)、Delaney ESOL 水溶性 $\log S = 0.16 - 0.63\log P - 0.0062\text{MW} + 0.066\text{RB} - 0.74\text{AP}$、NIH `FilterCatalog` (`PAINS_A/B/C` + `Brenk`)、Egan `BOILED-Egg` (HIA/BBB) 與電離態 hERG / CYP450 / Ames / DILI 預測。 |
| **4. 分子動力學 (MD)** | [modules/md_simulation.py](file:///d:/AI_docking/modules/md_simulation.py) | 在晶體口袋 3D 座標建立諧波約束、軟核 Lennard-Jones 12-6 與庫倫靜電勢能面，執行向量化 **Velocity-Verlet Langevin (BAOAB)** 積分；每幀經 **Kabsch SVD 剛體疊合** 計算真實配體與蛋白骨架 RMSD (Å)、位能曲線、瞬時氫鍵佔有率與口袋穩定度評分，並產出可執行 OpenMM / GROMACS 腳本。 |
| **5. 自由能與親和力** | [modules/free_energy.py](file:///d:/AI_docking/modules/free_energy.py) | 計算 3D Pairwise **MM-GBSA** 四大能量項（$\Delta E_{\text{vdW}}$、$\Delta E_{\text{elec}}$、$\Delta G_{\text{GB}}$、$\Delta G_{\text{SASA}}$ 與準諧波熵 $-T\Delta S$），並透過 **Zwanzig 公式** $\Delta G = -RT \ln \langle \exp(-\Delta U / RT) \rangle$ 沿 6 個 $\lambda$ 視窗計算煉金術自由能 $\Delta G_{\text{FEP}}$、預測 $K_d / \text{IC}_{50}$、逐殘基能量分解與共價雙步動力學 ($K_I, k_{\text{inact}}, k_{\text{inact}}/K_I$)。 |
| **6. 口袋探測、3D 藥效團與 2D 交互作用** | [modules/pocket_detection.py](file:///d:/AI_docking/modules/pocket_detection.py)<br>[modules/pharmacophore.py](file:///d:/AI_docking/modules/pharmacophore.py) | **盲探結合口袋**：以 3D 網格結合 `scipy.spatial.cKDTree` 與 7 軸 Protein-Solvent-Protein (PSP) 射線包覆度偵測連通凹腔，計算體積 ($\text{Å}^3$)、成藥性分數 (`druggability_score`)、疏水/極性比例與親核殘基 (`CYS/SER/LYS`)，並內建執行緒安全記憶體快取（上限 64 筆）加速重複查詢。<br>**多構象 3D 藥效團**：透過 RDKit `BaseFeatures.fdef` 擷取 6 大特徵（Donor / Acceptor / Aromatic / Hydrophobe / PosIonizable / NegIonizable），使用 `ETKDGv3` 產生多組 3D 構型（預設 `num_confs=5`）比對 3D 距離直方圖並結合 Gobbi 2D 藥效團指紋取最佳分數。<br>**2D 交互作用圖**：從 3D 複合物 PDB 自動解析共價鍵、鹽橋、氫鍵、鹵鍵、π-π 堆積與疏水接觸並以 SVG 平面圖視覺化。 |
| **7. 化合物庫虛擬篩選** | [modules/virtual_screening.py](file:///d:/AI_docking/modules/virtual_screening.py) | 支援 `.sdf`、`csv`、`.smi` 化合物庫上傳與自動 RDKit 結構淨化；依序通過 **ADME / ESOL / Lipinski → 選用 3D 藥效團 → Top-K 受限執行緒池多核平行對接**；內建**單分子容錯保護**（單一分子對接異常僅記入 `docking_errors` 與 `docking_error`，不中斷整批任務），並支援 `export_hits_csv` 與前端一鍵匯出 CSV / SDF（PDB 構型）。 |
| **8. 生物製劑與抗體可開發性** | [modules/biologics.py](file:///d:/AI_docking/modules/biologics.py) | 支援單鏈或 **VH + VL 雙鏈抗體**評估；以 ExPASy ProtParam 與 Henderson-Hasselbalch 計算分子量 (kDa)、等電點 `pI`、pH 7.4 淨電荷、Kyte-Doolittle `GRAVY` 與 Guruprasad 不穩定指數；依 IMGT/Kabat 保守框架基序自動切分 `FR1–FR4` 與 `CDR-H1..H3 / CDR-L1..L3` 區段；掃描 PTM 熱點（去醯胺化 `NG/NS/NT`、異構化 `DG/DS/DD`、N-糖基化 `N-X-S/T`、Met/Trp 氧化、游離 Cys），**落於 CDR 區時自動提升風險與扣分權重**；繪製 7-mer 類 SAP 疏水聚集曲線並提供定點突變工程建議。 |

---

## 2. 環境需求與 `.env` 設定（含 Local LLM / API Key / CORS）

### 2.1 檢查環境與引擎狀態
在專案根目錄 `d:\AI_docking` 開啟終端機，執行：

```powershell
python cli.py status
```

確認核心科學運算套件與執行檔就緒（`rdkit`、`scipy`、`numpy`、`vina` 等）。本平台在**完全離線、不填寫任何 API Key** 時即可 100% 執行全部 8 大模組的真實科學計算。

### 2.2 設定 `.env` 環境變數
將範本檔案 [.env.example](file:///d:/AI_docking/.env.example) 複製為 `.env`：

```powershell
Copy-Item .env.example .env
```

[.env.example](file:///d:/AI_docking/.env.example) 完整欄位說明：

```ini
# 1. Anthropic Claude API（選填：啟用雲端 Claude SAR 判讀與科學助手）
ANTHROPIC_API_KEY=
ANTHROPIC_MODEL=claude-sonnet-4-20250514

# 2. Local LLM / OpenAI 相容端點（支援 Ollama、LM Studio、vLLM、OpenRouter、Groq、Gemini）
LOCAL_LLM_BASE_URL=http://127.0.0.1:11434
LOCAL_LLM_MODEL=gemma4:e4b
# 選填：串接 OpenRouter / Groq / Google Gemini 等 OpenAI 相容 API 時填入；本機 Ollama 留空即可
LOCAL_LLM_API_KEY=

# 3. NVIDIA BioNeMo NIM API（選填：雲端或自架 MolMIM / DiffDock 容器）
NGC_API_KEY=
BIONEMO_BASE_URL=https://health.api.nvidia.com/v1/biology
BIONEMO_LOCAL_NIM_URL=

# 4. 執行模式、伺服器與安全存取保護
EXECUTION_MODE=local
HOST=127.0.0.1
PORT=8088
# 跨網段或雲端公開部署時強烈建議設定：保護所有 /api/* 端點（Bearer Token 驗證 + 登入彈窗）
WEBUI_ACCESS_TOKEN=
# 選填：以逗號分隔的允許 CORS 來源（未設時預設允許 localhost/127.0.0.1 的 8088 與 3000 埠）
# 範例：CORS_ALLOW_ORIGINS=https://your-app.up.railway.app,http://127.0.0.1:8088
CORS_ALLOW_ORIGINS=

# 5. Remote HPC Slurm 叢集參數（當 EXECUTION_MODE=remote_hpc 時填入腳本範本）
HPC_SSH_HOST=hpc-gpu.example.org
HPC_SSH_USER=researcher
HPC_WORK_DIR=/scratch/bionemo_jobs
HPC_PARTITION=gpu-a100
HPC_ACCOUNT=drug_discovery
```

#### Local LLM 與 OpenAI 相容雲端 API 常見範例

| 供應商 / 引擎 | `LOCAL_LLM_BASE_URL` | `LOCAL_LLM_MODEL` 範例 | `LOCAL_LLM_API_KEY` |
| :--- | :--- | :--- | :--- |
| **本機 Ollama** | `http://127.0.0.1:11434` | `gemma4:e4b` / `qwen2.5:7b` | 留空 |
| **OpenRouter** | `https://openrouter.ai/api/v1` | `google/gemini-2.5-flash` | `sk-or-v1-...` |
| **Groq** | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` | `gsk_...` |
| **Google Gemini (OpenAI 相容)** | `https://generativelanguage.googleapis.com/v1beta/openai` | `gemini-2.5-flash` | `AIza...` |
| **自架 vLLM / LM Studio** | `http://127.0.0.1:1234/v1` | 依已載入模型名稱 | 選填 |

> **運作原理**：當設定 `LOCAL_LLM_API_KEY` 時，後端 [core/claude_agent.py](file:///d:/AI_docking/core/claude_agent.py) 會自動在連線探測與對話請求標頭中附帶 `Authorization: Bearer <LOCAL_LLM_API_KEY>`，因此在 Railway 等雲端環境也能零改動接入各類免費或低成本 OpenAI 相容推論 API。

---

## 3. 介面一：Web 視覺化儀表板與 AI 科學助手教學

### 3.1 啟動 Web 伺服器
```powershell
python cli.py serve --port 8088
```
> 若 `8088` 埠被佔用，`cli.py` 會自動順延偵測下一個可用埠號（如 `8089`）並印出實際網址。若需開放跨網段連線，請使用 `--public --token <你的密碼>`（詳見第 7 章）。

開啟瀏覽器前往 `http://127.0.0.1:8088`。若啟用了 `WEBUI_ACCESS_TOKEN`，畫面會彈出「遠端存取驗證」解鎖視窗，輸入正確密碼後即可進入工作台（右上角可隨時點擊 **「重設 Token」** 登出清除本機憑證）。

---

### 3.2 左側控制面板與背景任務進度佇列

1. **快速載入內建靶點預設集 (`Target Preset`)**：
   - **`KRAS-G12C`** (`6OIM`，Sotorasib 種子，`CYS12` 共價對接)
   - **`EGFR-T790M`** (`4I24`，Osimertinib 種子，`CYS797` 共價對接)
   - **`SARS-CoV-2-Mpro`** (`6LU7`，Nirmatrelvir 類似物，`CYS145` 共價對接)
   - **`BCR-ABL`** (`2HYY`，非共價激酶抑制劑對接)
   - 若您在 **分頁 6** 上傳了自訂 `.pdb` 並點擊套用口袋，左側 `PDB ID` 與口袋標籤會自動同步為該自訂蛋白與座標！

2. **設定管線參數**：
   - **Seed SMILES**、**Covalent Residue**（留空則純執行非共價 AutoDock Vina）、**PDB ID**。
   - **生成策略 (`Module 2`)**：支援 `Scaffold Hopping`、`R-Group Decoration`、`Covalent Warhead`、`Linker / BRICS`、`BioNeMo MolMIM`、`De Novo`。
   - **生成數量 (`1–30`)**、**ADME 門檻 (`0–100`)**、**最低 ESOL LogS**、**MD 時長 (`1–500 ns`)**、**MD / FEP Top-K (`1–10`)**。
   - **對接引擎**：可勾選 `CovDocker`、`AutoDock Vina`、`BioNeMo DiffDock`。

3. **非阻塞背景任務佇列與即時進度條**：
   - 點擊右上角 **「執行完整 5 階段管線」** 後，前端會透過 `POST /api/jobs/pipeline` 提交背景任務，並每 1.5 秒輪詢 `GET /api/jobs/{job_id}`。
   - 主畫面頂部會即時呈現 **5 階段進度條（百分比 + 目前運算階段說明）**，避免跨網段或雲端 Proxy 連線逾時。
   - 運算過程中可隨時點擊 **「取消運算」**（呼叫 `POST /api/jobs/{job_id}/cancel`）安全中止任務；完成後自動渲染全部圖表並刷新上方 **「歷史實驗紀錄」** 下拉清單。

---

### 3.3 中央儀表板：8 大分析分頁判讀與操作指南

#### 分頁 1：`綜合先導化合物排名 (Lead Ranking)`
- 顯示五階段漏斗 KPI 與所有候選分子的綜合評分排序表（含 `CovDocker`、`AutoDock`、`ADME / ESOL LogS`、`MD Lig RMSD`、`ΔG FEP`、`Pred Kd (nM)`、`k_inact/K_I` 與總分）。
- **互動連動**：點擊表中任一分子，分頁 2–4 的 3D/2D 結構、ADME 雷達圖與 MD/FEP 圖表會同步聚焦該分子；下方同步顯示 AI SAR 綜合科學判讀。

#### 分頁 2：`1. 分子對接 & 3D 口袋`（3Dmol.js 升級 + DS 風格 2D 交互作用圖）
- **3Dmol.js WebGL 分子檢視器**（工具列與操作）：
  - 系統自動向 `GET /api/targets/{pdb_id}/pdb` 載入**完整蛋白質晶體結構**（前端以 `Map` 快取避免重複下載），呈現連續半透明 **蛋白質緞帶 (`Cartoon / Ribbon`)**，並在結合區域疊加 **結合口袋表面 (`Surface`)**、**配體 Stick 棒狀模型**、**共價鍵 (~1.82 Å) 與關鍵殘基標註**。
  - **偵測口袋球體檢視**：若您已在分頁 6 執行過盲探口袋偵測，可於工具列勾選 **「顯示偵測口袋球體」**，在 3D 結構上直接檢視 Top-K 結合口袋的半透明球體範圍與編號標籤。
  - **離線備援切換**：工具列提供 **「切換 Canvas」** 按鈕，無 WebGL 或離線環境時可無縫切換至內建 HTML5 Canvas 3D 檢視器。
  - **滑鼠操作**：左鍵拖曳旋轉、Shift / 右鍵平移、滾輪縮放，並支援下載對接複合物 `.pdb` 檔。
- **Discovery Studio 風格 2D 配體-殘基交互作用平面圖**：
  - 切換任一對接 Pose 時自動呼叫 `POST /api/modules/interaction-2d`，以向量 SVG 繪製配體 2D 拓撲結構與環繞胺基酸殘基，以不同顏色與虛線標示 **共價鍵 (`Covalent`)、氫鍵 (`H-Bond`)、鹽橋 (`Salt Bridge`)、π-π 堆積 (`Pi-Stacking`)、鹵鍵 (`Halogen`)、疏水接觸 (`Hydrophobic`)** 與鍵長距離 (Å)。

#### 分頁 3：`2. 骨架生成 & 3. 溶解度/ADME`
- 檢視生成分子的引擎來源、保留彈頭類型、QED、SA Score、與種子分子之 Tanimoto 相似度。
- 透過多參數 ADME 雷達圖與完整理化表格判讀 MW、LogP、TPSA、Delaney ESOL $\log S$ / 水溶性 ($\text{mg/mL}$)、HIA、hERG、CYP3A4 抑制與通過狀態。

#### 分頁 4：`4. MD 軌跡 & 5. 自由能計算`
- **MD 軌跡分析**：可切換檢視 **`RMSD (Å)`**（配體與蛋白骨架波動，配體 $< 2.0\text{ Å}$ 代表結合穩定）或 **`Potential Energy (kcal/mol)`**（位能收斂曲線），並檢視氫鍵佔有率與口袋穩定度評分。
- **自由能能量拆解與熱點殘基**：以視覺化圖表呈現 MM-GBSA 各能量項、$\Delta G_{\text{FEP}}$、預測 $K_d / \text{IC}_{50}$、共價 $k_{\text{inact}}/K_I$ 與正負貢獻之逐殘基能量分解。

#### 分頁 5：`Docker / Slurm 部署腳本`
- 自動針對當前最佳先導分子產出可直接複製執行的：
  1. Docker / WSL2 Worker 指令；
  2. OpenMM 顯式溶劑 MD 獨立腳本 (`run_openmm.py`)；
  3. Remote HPC Slurm GPU `#SBATCH` 批次提交腳本。

#### 分頁 6：`6. 口袋探測 & 3D 藥效團`（模組 6）
- **上半部：自動結合口袋偵測 (Blind Pocket Detection + 自訂 PDB 上傳閉環)**：
  - 可直接輸入內建 PDB ID（如 `6OIM`、`4I24`、`6LU7`、`2HYY`），或**上傳/貼上自訂 `.pdb` 檔案**，設定 Top-K 凹腔數量 (`1–10`) 後點擊 **「偵測 Top-K 結合口袋」**。
  - 上傳自訂 `.pdb` 時，前端會先透過 `POST /api/targets/upload` 驗證並持久化至後端 `data/targets/{clean_id}.pdb`，並自動同步 `PDB ID` 至左側控制面板；表格列出每個口袋的中心座標、體積 ($\text{Å}^3$)、成藥性分數、疏水/極性組成與親核殘基 (`CYS/SER/LYS`)。
  - 點擊任一口袋列的 **「套用為對接口袋」**，系統會自動將該口袋中心與親核殘基寫入左側管線設定，並在分頁 2 的 3Dmol.js 中呈現口袋球體，完成「自訂蛋白上傳 → 盲探口袋 → 一鍵對接與 MD/FEP」完整閉環。
- **下半部：多構象 3D 藥效團擷取與候選比對 (3D Pharmacophore)**：
  - 輸入參考配體 SMILES（或一鍵帶入左側 Seed SMILES）與候選分子清單（支援一鍵載入當前管線候選分子），設定最低 Fit Score 門檻後點擊 **「擷取 3D 藥效團 & 比對」**。
  - 系統以 RDKit `ETKDGv3` 為每個候選分子生成多組 3D 構象（預設 `num_confs=5`），取最佳構象計算 3D 距離直方圖相似度、特徵覆蓋率與 2D Gobbi 指紋混合 `Fit Score`，列出各特徵計數與排名表。

#### 分頁 7：`7. 化合物庫虛擬篩選 (SDF/CSV)`（模組 7）
- **化合物庫匯入**：支援上傳 `.sdf`、`.csv`（自動偵測 `mol_id`/`smiles` 欄位）或 `.smi` 檔案，亦可點擊 **「載入內建範例化合物庫」** 立即試用。
- **多階段篩選漏斗**：設定最低 ADME 分數、最低 ESOL LogS、最大 Lipinski 違規數、選用的參考 3D 藥效團 SMILES 與 Top-K 對接數量 (`1–20`)。
- **多核平行對接與容錯保護**：Stage 3 採用受限執行緒池平行呼叫對接引擎；若個別化合物因結構異常導致對接失敗，系統會於上方顯示錯誤警告條而不中斷整批篩選，其餘正常分子仍完整產出分數與排名。
- **一鍵報表匯出**：篩選完成後，點擊 **「⬇ 匯出 CSV 命中表」** 可下載完整數值報表，點擊 **「⬇ 匯出 SDF/PDB 構型」** 可匯出對接 3D 結構供 PyMOL / ChimeraX / Discovery Studio 後續分析。

#### 分頁 8：`8. 生物製劑 / 抗體開發 (Biologics)`（模組 8）
- **單鏈或 VH + VL 雙鏈抗體分析**：
  - 支援輸入重鏈 (`VH`) 或一般蛋白質序列，並可於選用的 **「輕鏈序列 (VL / Light Chain)」** 欄位填入配對輕鏈；內建 **Trastuzumab VH / VL 與雙鏈範例** 一鍵載入按鈕。
  - 勾選「抗體 / CDR 區域強化分析」後，系統會依據 IMGT/Kabat 保守框架基序自動切分 `FR1–FR4` 與 `CDR-H1/H2/H3`、`CDR-L1/L2/L3`。
- **KPI 與 7-mer 類 SAP 聚集曲線**：
  - 頂部卡片顯示（合併雙鏈或單鏈之）序列長度、分子量 (kDa)、等電點 (`pI`)、pH 7.4 淨電荷、GRAVY 疏水性與綜合可開發性評分 (`/100`)。
  - 左圖繪製 **7-mer 滑動視窗類 SAP 疏水聚集風險曲線** 與黏度風險警示；右卡片列出具體的工程突變優化建議。
- **PTM 化學降解熱點表（含 `鏈 / 區域` CDR 徽章）**：
  - 完整標示每處去醯胺化、異構化、N-糖基化、氧化與游離半胱胺酸熱點的位置、基序、PTM 類型、所屬 **`鏈 / 區域`**（落於 `CDR-*` 區域的熱點會自動提升風險權重並以醒目徽章標記）、風險等級與定點突變建議。

---

### 3.4 右側面板：AI 科學助手（全 8 模組工具呼叫 + 多輪對話）

右側 AI 科學助手同時整合 **Anthropic Claude**、**Local LLM（Ollama / OpenRouter / Groq / Gemini）** 與**離線規則推論引擎**，具備以下特性：
1. **彈性切換引擎與模型**：上方下拉選單可切換 `自動`、`Local LLM`、`Anthropic Claude` 或 `離線規則模式`，並從模型下拉選單挑選偵測到的本機 Ollama 模型。
2. **多輪上下文對話記憶**：系統會保留多輪對話歷史進行連貫 SAR 追問，可隨時點擊右上角 **「清除」** 重置對話記憶。
3. **自然語言直接驅動全部 8 大模組**：
   - **完整 5 階段管線**：「*針對 KRAS G12C 設計具有丙烯醯胺彈頭的共價抑制劑，執行完整 5 階段對接與自由能計算*」
   - **單一化學模組**：「*針對這個 SMILES 計算 ESOL 水溶性與 ADME 風險*」、「*對 EGFR T790M 執行 CYS797 共價對接*」
   - **模組 6 口袋偵測 (`detect_pockets`)**：「*幫我偵測 6OIM 的前 5 個結合口袋與親核殘基*」
   - **模組 6 藥效團擷取 (`pharmacophore`)**：「*請擷取目前種子分子的 3D 藥效團特徵*」
   - **模組 8 抗體可開發性 (`biologics`)**：「*幫我分析這段抗體序列的 pI、PTM 熱點與聚集風險：`EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS`*」

---

## 4. 介面二：CLI 命令列工具與 YAML 工作流教學

所有 8 大科學模組皆可透過 [cli.py](file:///d:/AI_docking/cli.py) 在終端機或 CI/自動化腳本中執行。

### 4.1 檢視環境與啟動伺服器
```powershell
# 檢視 Python 套件、AutoDock Vina 執行檔與 API 金鑰狀態
python cli.py status

# 本機啟動 Web 儀表板
python cli.py serve --port 8088

# 跨網段公開啟動並強制啟用密碼保護
python cli.py serve --public --port 8088 --token MyStrongSecret2026
```

### 4.2 執行 YAML 宣告式 5 階段管線 (`run-workflow`)
內建範例檔位於 [workflows/kras_g12c_covalent_discovery.yaml](file:///d:/AI_docking/workflows/kras_g12c_covalent_discovery.yaml)：

```powershell
python cli.py run-workflow workflows/kras_g12c_covalent_discovery.yaml --mode local --out report_kras.json
```

#### 自訂 YAML 工作流格式範例（完全對齊 `PipelineRequest`）
```yaml
project_name: EGFR-T790M-Osimertinib-Optimization
seed_smiles: "C=CC(=O)Nc1cc(Nc2nccc(-c3cn(C)c4ccccc34)n2)c(OC)cc1N(C)CCN(C)C"
target:
  target_name: EGFR-T790M
  pdb_id: "4I24"
  binding_site_center: [12.4, -5.2, 21.8]
  box_size: [22.0, 22.0, 22.0]
  covalent_residue: CYS797
generation_mode: r_group          # scaffold_hopping | r_group | covalent_focused | linker | bionemo_molmim | de_novo
num_candidates: 8
adme_min_score: 45.0
min_esol_logs: -6.5
docking_engines:
  - CovDocker
  - AutoDock-Vina
md_duration_ns: 50.0
md_top_k: 3
execution_mode: local             # local | docker | remote_hpc
use_bionemo_nim: true
ask_claude_analysis: true
```

### 4.3 單獨執行分子對接 (`dock`)、動力學 (`md`) 與自由能 (`free-energy`)
```powershell
# 1. 分子對接 (CovDocker + AutoDock Vina)
python cli.py dock `
  --smiles "C=CC(=O)N1CCN(c2nc(=O)n3cc(C)c(c4c(O)cccc4)cc3n2)CC1" `
  --target KRAS-G12C `
  --pdb-id 6OIM `
  --covalent-residue CYS12 `
  --engine "CovDocker,AutoDock-Vina"

# 2. 分子動力學模擬 (支援 --smiles、--pose-id 或 --pose-json)
python cli.py md `
  --smiles "C=CC(=O)N1CCN(c2nc(=O)n3cc(C)c(c4c(O)cccc4)cc3n2)CC1" `
  --target KRAS-G12C `
  --pdb-id 6OIM `
  --covalent-residue CYS12 `
  --duration-ns 50 `
  --temperature-k 310 `
  --engine OpenMM `
  --out md_result.json

# 3. 結合自由能與共價動力學 (3D MM-GBSA + Zwanzig FEP)
python cli.py free-energy `
  --smiles "C=CC(=O)N1CCN(c2nc(=O)n3cc(C)c(c4c(O)cccc4)cc3n2)CC1" `
  --target KRAS-G12C `
  --pdb-id 6OIM `
  --covalent-residue CYS12 `
  --duration-ns 50 `
  --out fe_result.json
```

### 4.4 模組 6–8 新指令：`detect-pockets`、`virtual-screen`、`biologics`
```powershell
# 1. 模組 6：自動盲探 3D 結合口袋（支援 --pdb-id 或本地 --pdb-file）
python cli.py detect-pockets --pdb-id 6OIM --top-k 5 --out pockets_6oim.json
python cli.py detect-pockets --pdb-file data/targets/4I24.pdb --top-k 5

# 2. 模組 7：化合物庫多階段虛擬篩選 (.csv / .sdf / .smi)
python cli.py virtual-screen library.csv `
  --target KRAS-G12C `
  --pdb-id 6OIM `
  --covalent-residue CYS12 `
  --min-adme 40 `
  --min-logs -6.5 `
  --max-lipinski 1 `
  --dock-top-k 5 `
  --out vs_hits.json

# 3. 模組 8：生物製劑 / 抗體可開發性評估（支援 --sequence 或 --fasta）
python cli.py biologics `
  --name Trastuzumab-VH `
  --sequence "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS" `
  --antibody `
  --out bio_report.json
```

---

## 5. 介面三：Anthropic MCP Server（10 大工具）與 Agent Skill 串接

本專案實作了符合 **MCP 2.0 (`from mcp.server import MCPServer`)** 標準的伺服器（[mcp_server/server.py](file:///d:/AI_docking/mcp_server/server.py)）與專用技能規範（[skills/bionemo-drug-discovery/SKILL.md](file:///d:/AI_docking/skills/bionemo-drug-discovery/SKILL.md)），提供 **10 個同步計算化學與生物製劑工具** 供 **Claude Desktop**、**Claude Code** 或任何 MCP 相容 Agent 直接呼叫。

### 5.1 掛載至 Claude Desktop / Claude Code
在 `claude_desktop_config.json`（Windows 通常位於 `%APPDATA%\Claude\claude_desktop_config.json`）加入：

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

### 5.2 全部 10 大 MCP 科學工具清單

| # | MCP 工具名稱 | 對應模組 | 功能說明 | 主要參數 |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `generate_molecular_scaffolds` | 模組 2 | RDKit SMARTS / BRICS / BioNeMo MolMIM 骨架躍遷與修飾 | `seed_smiles`, `mode`, `num_candidates`, `preserve_warhead`, `use_bionemo_nim` |
| 2 | `screen_solubility_and_adme` | 模組 3 | 批次計算 Delaney ESOL $\log S$、Lipinski、PAINS 與 ADME-Tox | `smiles_list`, `adme_min_score`, `min_esol_logs` |
| 3 | `run_molecular_docking` | 模組 1 | 執行 `CovDocker` 共價與 `AutoDock Vina` 非共價分子對接 | `smiles`, `target_name`, `pdb_id`, `covalent_residue`, `engines`, `binding_site_center` |
| 4 | `run_md_simulation` | 模組 4 | 執行 3D Langevin MD 穩定度模擬並產出 OpenMM / GROMACS 腳本 | `smiles`, `target_name`, `pdb_id`, `covalent_residue`, `duration_ns`, `temperature_k`, `engine` |
| 5 | `calculate_binding_free_energy` | 模組 5 | 計算 3D MM-GBSA、Zwanzig FEP $\Delta G$、$K_d/\text{IC}_{50}$ 與共價 $k_{\text{inact}}/K_I$ | `smiles`, `target_name`, `pdb_id`, `covalent_residue`, `duration_ns`, `md_engine` |
| 6 | `run_full_bionemo_pipeline` | 模組 1–5 | 一鍵執行端到端 5 階段藥物探索管線並回傳排名與 SAR 摘要 | `seed_smiles`, `target_name`, `pdb_id`, `covalent_residue`, `generation_mode`, `num_candidates`, `md_top_k` |
| 7 | `detect_binding_pockets_tool` | 模組 6 | 對指定 PDB ID 或自訂 PDB 內容執行盲探 3D 結合口袋偵測 | `pdb_id`, `pdb_content`, `top_k` |
| 8 | `analyze_pharmacophore_tool` | 模組 6 | 擷取參考分子 3D 藥效團並對候選 SMILES 進行多構象比對 | `reference_smiles`, `candidate_smiles`, `min_fit_score` |
| 9 | `run_virtual_screening_tool` | 模組 7 | 執行 SDF / CSV / SMI 化合物庫多階段虛擬篩選（ADME → 藥效團 → 對接） | `library_text`, `file_format`, `smiles_list`, `target_name`, `pdb_id`, `min_adme_score`, `dock_top_k`, `reference_pharmacophore_smiles` |
| 10 | `analyze_biologic_developability_tool` | 模組 8 | 評估抗體/蛋白序列之 MW、pI、GRAVY、PTM 熱點、SAP 聚集與黏度風險 | `sequence`, `name`, `is_antibody` |

---

## 6. 進階實戰：自訂蛋白質靶點 (.pdb) 上傳閉環與自動口袋偵測

平台內建 4 個臨床靶點晶體結構（位於 [data/targets/](file:///d:/AI_docking/data/targets)）：
- [6OIM.pdb](file:///d:/AI_docking/data/targets/6OIM.pdb) (`KRAS-G12C`，共價位點 `CYS12`)
- [4I24.pdb](file:///d:/AI_docking/data/targets/4I24.pdb) (`EGFR-T790M`，共價位點 `CYS797`)
- [6LU7.pdb](file:///d:/AI_docking/data/targets/6LU7.pdb) (`SARS-CoV-2 Mpro`，共價位點 `CYS145`)
- [2HYY.pdb](file:///d:/AI_docking/data/targets/2HYY.pdb) (`BCR-ABL`，非共價)

### 方法 A：WebUI 零程式碼上傳閉環（推薦）
1. 切換至 **分頁 6（`6. 口袋探測 & 3D 藥效團`）**。
2. 透過檔案選擇器上傳您從 RCSB PDB 或 AlphaFold 下載的 `.pdb` 檔（或直接貼上 PDB 座標文字），點擊 **「偵測 Top-K 結合口袋」**。
3. 前端自動呼叫 `POST /api/targets/upload`（內建路徑穿越防護、ID 淨化 `[A-Za-z0-9_-]{1,32}`、至少 10 筆 `ATOM` 檢查與 `15 MB` 大小上限），將結構持久化至 `data/targets/{PDB_ID}.pdb`。
4. 在偵測結果表格中挑選成藥性最高的凹腔並點擊 **「套用為對接口袋」**，系統即自動將自訂 `PDB ID`、口袋中心座標與親核殘基帶入左側管線設定。
5. 點擊 **「執行完整 5 階段管線」** 即可對該自訂蛋白執行全套生成、ADME、對接、MD 與 FEP，並在分頁 2 透過 `GET /api/targets/{pdb_id}/pdb` 渲染完整蛋白質 Ribbon 緞帶與偵測口袋球體！

### 方法 B：手動放置檔案
將 `.pdb` 檔案直接放入 [data/targets/](file:///d:/AI_docking/data/targets)（例如 `data/targets/5XYZ.pdb`），在 WebUI、CLI 或 YAML 中將 `pdb_id` 設為 `5XYZ` 即可立即使用。若為共價對接，系統會自動定位目標親核殘基（`CYS SG` / `SER OG` / `LYS NZ`）；非共價模式則自動取共晶配體質心或手動指定的 `binding_site_center`。

---

## 7. 跨網段安全存取、Railway 雲端部署與 Docker / Slurm HPC

### 7.1 本機安全防護與跨網段公開存取 (`WEBUI_ACCESS_TOKEN` + `expose_webui.ps1`)
當您需要將 WebUI 分享給實驗室同事或外部跨網段使用者時，**務必啟用存取密碼保護**：

1. **啟動帶密碼保護的公開伺服器**：
   ```powershell
   python cli.py serve --public --port 8088 --token YourStrongPasscode123
   ```
   - 所有 `/api/*`（除 `/api/health` 與 `/api/auth/verify`）皆受 `Authorization: Bearer <token>` 中介層保護，並內建防暴力破解的滑動視窗 Rate Limiter（每分鐘 10 次驗證上限）與嚴格安全標頭（`CSP`、`X-Frame-Options: DENY`、`X-Content-Type-Options: nosniff`）。
   - 若前端與後端部署於不同網域，請在 `.env` 設定 `CORS_ALLOW_ORIGINS=https://your-domain.example`。

2. **使用 [scripts/expose_webui.ps1](file:///d:/AI_docking/scripts/expose_webui.ps1) 快速公開連線**：
   ```powershell
   # 方式 1（推薦、免安裝）：透過 Windows 內建 OpenSSH 建立免費 HTTPS 加密通道 (localhost.run)
   .\scripts\expose_webui.ps1 -Mode ssh-tunnel -Port 8088

   # 方式 2：透過 Cloudflare Quick Tunnel 建立 HTTPS 網址（需安裝 cloudflared）
   .\scripts\expose_webui.ps1 -Mode cloudflared -Port 8088

   # 方式 3：開放區網 / 跨網段 Windows 防火牆 TCP 8088 埠（需系統管理員權限）
   .\scripts\expose_webui.ps1 -Mode firewall -Port 8088
   ```

### 7.2 Railway 雲端一鍵部署（Dockerfile + Volume 持久化）
專案根目錄已備妥雲端生產環境所需的 [Dockerfile](file:///d:/AI_docking/Dockerfile) 與 [railway.json](file:///d:/AI_docking/railway.json)：
- **容器內容**：基於 `python:3.12-slim`，自動安裝 `requirements.txt`、`RDKit` 與 Linux x86_64 原生 **AutoDock Vina v1.2.5** (`/usr/local/bin/vina`)，啟動 `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8088}`。
- **健康檢查**：[railway.json](file:///d:/AI_docking/railway.json) 已設定 `healthcheckPath: "/api/health"`（60 秒超時）與失敗自動重啟策略。
- **防雲端 Proxy 超時**：WebUI 管線預設採用背景任務佇列（`POST /api/jobs/pipeline` + `GET /api/jobs/{job_id}` 輪詢），確保長時間對接/MD/FEP 運算不會觸發 Railway 反向代理超時斷線。

#### 部署步驟：
1. 在 [Railway](https://railway.com/) 建立新專案並連結此 GitHub Repository（Railway 會自動偵測 [railway.json](file:///d:/AI_docking/railway.json) 與 [Dockerfile](file:///d:/AI_docking/Dockerfile)）。
2. 在 Railway Service 的 **Variables** 分頁加入環境變數：
   - **必設（強烈建議）**：`WEBUI_ACCESS_TOKEN=<您的存取密碼>`
   - **AI 助手（擇一或併用）**：
     - 接 OpenRouter / Groq / Gemini：`LOCAL_LLM_BASE_URL`、`LOCAL_LLM_MODEL`、`LOCAL_LLM_API_KEY`
     - 接 Anthropic Claude：`ANTHROPIC_API_KEY`、`ANTHROPIC_MODEL`
   - **選設**：`CORS_ALLOW_ORIGINS=https://<你的服務>.up.railway.app`、`NGC_API_KEY`
3. **掛載 Railway Volume 實現資料持久化**：
   - 在 Service 中新增一個 **Volume**，將 **Mount Path** 設為 **`/app/data`**（或分別掛載 `/app/data/runs` 與 `/app/data/targets`）。
   - **注意**：若掛載整個 `/app/data`，請確保內建靶點 `.pdb` 檔已複製至該 Volume 的 `targets/` 子目錄，或僅掛載 `/app/data/runs` 保存歷史實驗紀錄；掛載後重新部署仍可保留所有歷史管線報告與上傳的自訂靶點結構。
4. 在 Railway **Networking** 生成公開網域（`https://*.up.railway.app`），開啟後輸入 `WEBUI_ACCESS_TOKEN` 即可從任何裝置存取完整 8 大模組工作台！

### 7.3 Docker / WSL2 與遠端 Linux GPU 叢集 (Slurm HPC)
- **本機 Docker / WSL2 完整生科環境**（含 GPU 版 OpenMM / GROMACS / OpenFE，定義於 [deploy/docker-compose.yml](file:///d:/AI_docking/deploy/docker-compose.yml) 與 [deploy/Dockerfile.worker](file:///d:/AI_docking/deploy/Dockerfile.worker)）：
  ```powershell
  docker compose -f deploy/docker-compose.yml up --build -d
  ```
- **遠端 Linux GPU 叢集 (Slurm HPC)**：
  1. 在 WebUI 上方將執行模式切換為 `Execution: Remote HPC (Slurm)`，或在 CLI 加上 `--mode remote_hpc`。
  2. 切換至 **分頁 5（`Docker / Slurm 部署腳本`）** 複製自動填入參數的 `#SBATCH` 腳本（範本位於 [deploy/slurm_template.sh](file:///d:/AI_docking/deploy/slurm_template.sh)）與 `run_openmm.py`。
  3. 於叢集提交：`sbatch submit_bionemo_pipeline.slurm`。

---

## 8. 常見問題與故障排除 (FAQ & Troubleshooting)

### Q1：執行完整 5 階段管線需要等待多久？畫面會卡住嗎？
**A**：不會卡住。WebUI 已升級為**背景任務進度佇列 (`POST /api/jobs/pipeline`)**，主畫面頂部會每 1.5 秒即時更新目前執行的科學階段與進度百分比，且支援隨時點擊「取消運算」。因平台已對每個候選分子進行真實 `ETKDGv3/MMFF94s` 構型最小化、多核平行 `AutoDock Vina` / `CovDocker` 對接、3D Langevin MD 積分與 6 視窗 Zwanzig FEP 計算，預設 6 個候選分子約需 10 ~ 30 秒完成。

### Q2：為什麼瀏覽器中的 3Dmol.js 檢視器沒有顯示蛋白質緞帶？
**A**：
1. 請確認網路可載入 `https://3dmol.org/build/3Dmol-min.js`（CSP 已預設放行 `https://3dmol.org` 與 `worker-src 'self' blob:`）；若處於完全離線環境，系統會自動切換或由您點擊「切換 Canvas」改用離線 HTML5 3D 檢視器。
2. 若為自訂靶點蛋白，請確認已透過分頁 6 上傳（呼叫 `POST /api/targets/upload`）或將 `.pdb` 檔放置於 `data/targets/{PDB_ID}.pdb`，使 `GET /api/targets/{pdb_id}/pdb` 能讀取完整晶體結構。

### Q3：如何在沒有 GPU 或本機 Ollama 的雲端主機（如 Railway）使用 AI 科學助手？
**A**：在環境變數填入 OpenAI 相容端點與金鑰即可，例如設定 `LOCAL_LLM_BASE_URL=https://openrouter.ai/api/v1`、`LOCAL_LLM_MODEL=google/gemini-2.5-flash`、`LOCAL_LLM_API_KEY=<你的金鑰>`，或直接設定 `ANTHROPIC_API_KEY`。即使完全不設任何金鑰，平台仍提供內建的離線規則推論模式並支援直接執行全部 8 大科學模組工具。

### Q4：啟動 `python cli.py serve` 時出現連接埠佔用怎麼辦？
**A**：[cli.py](file:///d:/AI_docking/cli.py) 內建自動埠號偵測機制，若 `8088` 已被佔用會自動切換至下一個可用埠號（例如 `8089`），亦可自行指定 `python cli.py serve --port 8090`。

### Q5：如何執行自動化測試驗證全部 8 大模組與 API 契約？
**A**：在 `d:\AI_docking` 根目錄執行：
```powershell
python -m pytest -v
```
測試套件 [tests/test_platform.py](file:///d:/AI_docking/tests/test_platform.py) 會完整驗證模組 1–8、自訂 PDB 上傳、口袋快取、多構象藥效團、虛擬篩選容錯、雙鏈抗體 CDR 標註、背景任務佇列、AI Agent 與全部 FastAPI/MCP 介面。
