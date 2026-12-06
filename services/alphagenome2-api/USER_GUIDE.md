# AlphaGenome 2 Drug Target Studio 平台完整使用教學指南 (User Guide)

> **版本**：v2.0.0 · **基因組參考座標**：GRCh38 / hg38 · **上下文視窗**：1.00 Mb Multi-Modal Context
> **介面雙語規範**：繁體中文操作導覽 + 標準英文生物醫學術語（HGNC / Ensembl / ChEMBL / Open Targets）

---

## 目錄 (Table of Contents)

1. [平台簡介與系統架構](#1-平台簡介與系統架構)
   - [1.1 核心定位與解決痛點](#11-核心定位與解決痛點)
   - [1.2 混合三模推論架構 (Hybrid Inference Architecture)](#12-混合三模推論架構-hybrid-inference-architecture)
   - [1.3 外部生醫知識庫與離線高可用快取](#13-外部生醫知識庫與離線高可用快取)
   - [1.4 專案目錄結構](#14-專案目錄結構)
2. [環境需求與快速啟動指南](#2-環境需求與快速啟動指南)
   - [2.1 軟硬體與執行環境需求](#21-軟硬體與執行環境需求)
   - [2.2 啟動後端 FastAPI 服務 (`http://127.0.0.1:8000`)](#22-啟動後端-fastapi-服務-http1270018000)
   - [2.3 啟動前端 Vite 互動工作站 (`http://localhost:5173`)](#23-啟動前端-vite-互動工作站-httplocalhost5173)
   - [2.4 停止服務與常見環境注意事項](#24-停止服務與常見環境注意事項)
3. [頂部全域導覽與推論引擎設定 (`HeaderBar` & `SettingsModal`)](#3-頂部全域導覽與推論引擎設定-headerbar--settingsmodal)
   - [3.1 四大標竿疾病案例一鍵切換 (Benchmark Cases)](#31-四大標竿疾病案例一鍵切換-benchmark-cases)
   - [3.2 萬用變異與基因搜尋列 (Universal Variant & Gene Search)](#32-萬用變異與基因搜尋列-universal-variant--gene-search)
   - [3.3 推論引擎熱切換與 API 設定 (`SettingsModal`)](#33-推論引擎熱切換與-api-設定-settingsmodal)
   - [3.4 頂部引擎狀態標籤與優雅降級判讀](#34-頂部引擎狀態標籤與優雅降級判讀)
4. [五大核心互動工作台分步實戰教學](#4-五大核心互動工作台分步實戰教學)
   - [4.1 工作台 ①：基因組軌道與 E2G (`LocusTrackViewer`)](#41-工作台-基因組軌道與-e2g-locustrackviewer)
   - [4.2 工作台 ②：單細胞圖譜與條件化 (`SingleCellAtlas`)](#42-工作台-單細胞圖譜與條件化-singlecellatlas)
   - [4.3 工作台 ③：ISM 歸因與干預模擬 (`ISMWorkbench`)](#43-工作台-ism-歸因與干預模擬-ismworkbench)
   - [4.4 工作台 ④：成藥性與模態決策 (`DruggabilityDashboard`)](#44-工作台-成藥性與模態決策-druggabilitydashboard)
   - [4.5 工作台 ⑤：VCF 批次變異篩選 (`BatchScreeningCenter`)](#45-工作台-vcf-批次變異篩選-batchscreeningcenter)
5. [靶點評估報告 (Dossier) 匯出與 REST API 速查表](#5-靶點評估報告-dossier-匯出與-rest-api-速查表)
   - [5.1 一鍵匯出靶點報告 (`Markdown` / `JSON` / `CSV`)](#51-一鍵匯出靶點報告-markdown--json--csv)
   - [5.2 後端 `/api/v1/*` REST API 端點完整速查表](#52-後端-apiv1-rest-api-端點完整速查表)
   - [5.3 命令列 `curl` / Python 呼叫範例](#53-命令列-curl--python-呼叫範例)

---

## 1. 平台簡介與系統架構

### 1.1 核心定位與解決痛點

超過 90% 的全基因組關聯分析（GWAS）疾病風險變異位於**非編碼區（Non-coding cis-regulatory regions）**。傳統外顯子定序或單一組織 eQTL 分析難以回答三個轉譯醫學最關鍵的問題：
1. **哪一個遠端增強子（Enhancer）在調控哪一個目標基因（Target Gene）？**
2. **該風險變異在哪一種特定疾病微環境的單細胞狀態（Single-Cell State）中真正發揮作用？**
3. **該變異導致目標基因「上調（Upregulation）」還是「下調（Downregulation）」，對應應選擇何種藥物模態（抑制劑、PROTAC、抗體、siRNA 或激動劑）才不會選錯方向？**

**AlphaGenome 2 Drug Target Studio** 將 **1.00 Mb 長程多模態基因組序列建模**、**24 種單細胞狀態圖譜與免重訓 Few-Shot scRNA-seq 條件化**、**±25bp 單鹼基飽和突變歸因（In Silico Mutagenesis, ISM）與 CRISPRi/a 干預模擬**，以及**作用方向耦合（Direction-Coupled）之成藥性與器官毒性評估**整合於單一高對比深色科研儀表板中，提供從「GWAS 非編碼變異」到「藥物靶點立項報告（Target Dossier）」的端到端工作流程。

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                   AlphaGenome 2 Drug Target Studio (Frontend)                   │
│   HeaderBar (4 大標竿案例 / 萬用搜尋 / 模式設定 / Dossier 匯出)                 │
│   ┌──────────────┬──────────────┬──────────────┬──────────────┬──────────────┐  │
│   │ ① 1Mb 軌道與 │ ② 24 單細胞  │ ③ ±25bp ISM  │ ④ 六軸成藥性 │ ⑤ 高通量 VCF │  │
│   │   E2G 弧線   │   UMAP/條件化│   & CRISPRi/a│   & 模態矩陣 │   批次篩選   │  │
│   └──────────────┴──────────────┴──────────────┴──────────────┴──────────────┘  │
└───────────────────────────────────────┬─────────────────────────────────────────┘
                                        │ Vite Proxy (/api -> http://127.0.0.1:8000)
┌───────────────────────────────────────▼─────────────────────────────────────────┐
│                        FastAPI Backend (/api/v1/*)                              │
│  ┌────────────────────────────────────┐  ┌───────────────────────────────────┐  │
│  │ AlphaGenome2Adapter (Engine)       │  │ Druggability & Batch Services     │  │
│  │ • simulation (高擬真生物物理引擎)  │  │ • Open Targets GraphQL API        │  │
│  │ • cloud_api  (alphagenome.models.v2│  │ • Ensembl REST API (hg38)         │  │
│  │ • local_jax  (本地 Orbax/JAX 權重) │  │ • ChEMBL REST API & ClinVar       │  │
│  └────────────────────────────────────┘  │ • SQLite WAL (alphagenome2.db)    │  │
│                                          └───────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### 1.2 混合三模推論架構 (Hybrid Inference Architecture)

後端核心 `AlphaGenome2Adapter` (`backend/engine/adapter.py`) 採用**混合三模推論設計**，支援執行期動態熱切換：

| 推論模式代碼 | 介面顯示名稱 | 運作機制與適用情境 | 優雅降級行為 (`degraded` 保護) |
| :--- | :--- | :--- | :--- |
| `simulation` | **生物物理模擬引擎 (Biophysical Sim)** | **預設模式（開箱即用）**。採用經真實單細胞多組學與 GWAS 位點校準之確定性順式調控動力學模型，零延遲產生 1Mb 120 點三模態軌道、E2G 弧線、24 細胞效應與 51bp ISM。 | 無需外部金鑰或 GPU，`degraded = false`。 |
| `cloud_api` | **Cloud API · AlphaGenome v2** | 串接官方 `alphagenome.models.v2` Python SDK 與 Google Cloud / Vertex AI 雲端推論服務（需填入 `ALPHA_GENOME_API_KEY`）。 | 若環境未安裝 `alphagenome` 套件或未提供金鑰，系統自動標記 `degraded = true`、將 `effective_mode` 降級至 `simulation` 並在狀態列提示原因，確保研究流程不中斷。 |
| `local_jax` | **Local JAX Engine** | 載入本地端 GPU/TPU 節點上的 JAX / Flax / Orbax 權重檢查點（需設定 `jax_checkpoint_path`）。 | 若未安裝 `jax` 或檢查點路徑不存在，自動優雅降級至 `simulation` 並回報詳細狀態。 |

### 1.3 外部生醫知識庫與離線高可用快取

成藥性評估與批次管線 (`backend/services/external_apis.py`、`druggability_engine.py`) 整合四大權威生醫資料庫：
- **Open Targets Platform GraphQL API**：查詢遺傳關聯分數（`open_targets_score`）與疾病表現型。
- **Ensembl REST API (GRCh38 / hg38)**：驗證基因標準 Ensembl ID（如 `ETS2` → `ENSG00000157557`）、轉錄起始位點（TSS）與股向。
- **ChEMBL REST API**：檢索已知靶向化合物、作用機制（Mechanism of Action）、最高臨床階段（`max_phase`）與活性指標（`pChEMBL`）。
- **GWAS Catalog / MyVariant / ClinVar**：整合致病性註解與孟德爾遺傳證據。

> **關鍵容錯與快取設計**：所有外部 API 請求均設定短逾時（`3.0 秒`）並自動寫入本地 SQLite 資料庫 (`backend/data/alphagenome2.db` 之 `api_cache` 表)。在無外網連線或防火牆隔離環境下，系統會無縫切換至內建高品質預載知識庫（涵蓋 `ETS2`, `BIN1`, `TCF7L2`, `TOX`, `PDCD1`, `TREM2`, `IL23R`, `NOD2`, `APOE`, `PCSK9`, `TNF`, `JAK1` 等核心靶點，並對任意未知基因提供確定性結構化評估）。

### 1.4 專案目錄結構

```text
d:\AlphaGenome2\
├── USER_GUIDE.md                         # 本使用教學文件
├── backend\
│   ├── requirements.txt                  # Python 後端依賴套件清單
│   ├── app\
│   │   └── main.py                       # FastAPI REST 伺服器與端點路由
│   ├── engine\
│   │   ├── schemas.py                    # Pydantic v2 嚴格資料契約模型
│   │   ├── benchmark_cases.py            # 4 大標竿疾病案例與 24 種單細胞圖譜基準
│   │   └── adapter.py                    # AlphaGenome2Adapter 混合推論與 ISM/條件化引擎
│   ├── db\
│   │   └── storage.py                    # SQLite WAL 持久化管理 (api_cache, batch_jobs, custom_scrna_profiles)
│   ├── services\
│   │   ├── external_apis.py              # Open Targets / Ensembl / ChEMBL 串接與離線知識庫
│   │   ├── druggability_engine.py        # 六軸成藥性評分與「作用方向→藥物模態」決策引擎
│   │   └── batch_pipeline.py             # 高通量 VCF 批次篩選與 Markdown/JSON/CSV Dossier 匯出器
│   └── tests\
│       └── test_api.py                   # 端到端 FastAPI 自動化測試套件 (12 項完整測試)
└── frontend\
    ├── package.json                      # React 18 + TypeScript + TailwindCSS + Lucide 設定
    ├── vite.config.ts                    # Vite 設定 (含 /api -> http://127.0.0.1:8000 代理)
    └── src\
        ├── types\api.ts                  # 與後端 Pydantic 完全對齊之 TypeScript 型別定義
        ├── services\apiClient.ts         # 封裝 /api/v1/* 通訊之強型別 API 客戶端
        ├── App.tsx                       # 主應用程式狀態管理與五大工作台路由
        └── components\
            ├── HeaderBar.tsx             # 頂部導覽列、標竿切換、搜尋框與 Dossier 下拉匯出
            ├── SettingsModal.tsx         # 推論引擎模式熱切換與金鑰/權重設定彈窗
            ├── LocusTrackViewer.tsx      # 工作台 ①：1Mb 多模態基因組軌道與 E2G 弧線瀏覽器
            ├── SingleCellAtlas.tsx       # 工作台 ②：24 單細胞 UMAP 圖譜與 Few-Shot 條件化面板
            ├── ISMWorkbench.tsx          # 工作台 ③：±25bp ISM 鹼基歸因與 CRISPRi/a 干預模擬器
            ├── DruggabilityDashboard.tsx # 工作台 ④：六軸成藥性雷達圖、模態決策矩陣與器官毒性
            └── BatchScreeningCenter.tsx  # 工作台 ⑤：高通量 VCF 批次變異篩選與任務佇列中心
```

---

## 2. 環境需求與快速啟動指南

### 2.1 軟硬體與執行環境需求

- **作業系統**：Windows 10/11、macOS 或 Linux
- **Python 環境**：Python `3.10+`（建議 `3.11` ~ `3.13`），核心依賴包含 `fastapi`、`uvicorn[standard]`、`pydantic>=2.5`、`httpx`、`pytest`
- **Node.js 環境**：Node.js `18.0+`（建議 `20+` 或 `22+`）與 `npm 9+`
- **瀏覽器**：Chrome、Edge、Firefox 或 Safari 最新版本（支援高解析度 SVG 互動渲染）

### 2.2 啟動後端 FastAPI 服務 (`http://127.0.0.1:8000`)

開啟第一個 PowerShell 或終端機視窗，切換至專案根目錄 `d:\AlphaGenome2`：

```powershell
# 1. 進入專案根目錄
cd d:\AlphaGenome2

# 2. (首次執行若尚未安裝依賴) 安裝後端套件
pip install -r backend/requirements.txt

# 3. 啟動 FastAPI 伺服器 (綁定 127.0.0.1:8000)
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

啟動成功後，可於瀏覽器造訪：
- **健康狀態檢查**：`http://127.0.0.1:8000/api/v1/health`
- **Swagger UI 互動式 API 文件**：`http://127.0.0.1:8000/docs`

### 2.3 啟動前端 Vite 互動工作站 (`http://localhost:5173`)

開啟第二個 PowerShell 或終端機視窗，切換至前端目錄 `d:\AlphaGenome2\frontend`：

```powershell
# 1. 進入前端目錄
cd d:\AlphaGenome2\frontend

# 2. (首次執行若尚未安裝 node_modules) 安裝前端套件
npm install

# 3. 啟動 Vite 開發伺服器
npm run dev
```

開啟瀏覽器前往 **`http://localhost:5173`**，即可進入 **AlphaGenome 2 Drug Target Studio**（系統啟動時會自動載入旗艦標竿案例 `case_ibd_ets2` 並同步完成 ISM 與成藥性推論）。

若需執行生產環境型別檢查與靜態打包：

```powershell
cd d:\AlphaGenome2\frontend
npm run build
```

### 2.4 停止服務與常見環境注意事項

- **停止服務**：在執行 `uvicorn` 或 `npm run dev` 的終端機視窗按下 `Ctrl + C` 即可乾淨關閉服務。
- **前端 API 代理（Proxy）**：`frontend/vite.config.ts` 已設定將所有 `/api/*` 請求自動轉發至 `http://127.0.0.1:8000`。請確認後端確實運行於 `8000` 連接埠。
- **SQLite 資料庫位置**：後端啟動時會自動建立 `d:\AlphaGenome2\backend\data\alphagenome2.db`（採用 SQLite WAL 高並行模式）。若想重置所有歷史批次任務與快取，只需在後端停止時刪除該 `.db` 檔案即可。

---

## 3. 頂部全域導覽與推論引擎設定 (`HeaderBar` & `SettingsModal`)

頂部全域導覽列 (`HeaderBar.tsx`) 常駐於畫面最上方，無論目前位於哪一個工作台皆可隨時切換案例、搜尋新變異、調整推論設定或匯出報告。

### 3.1 四大標竿疾病案例一鍵切換 (Benchmark Cases)

導覽列第二排提供四個經過深度文獻與臨床驗證的**標竿案例（Benchmark Cases）**快速切換鈕，點擊任一按鈕會立即呼叫 `GET /api/v1/cases/{case_id}` 並自動連動更新五大工作台：

| 按鈕標籤 | Case ID | 疾病領域 (`disease`) | 目標基因 (`symbol`) | 風險變異 (`hg38` / `rsID`) | 主要致病細胞狀態 (`primary_cell_state`) | 表達方向与變化 (`log2_fc`) | 因果機率 (`causal_prob`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **IBD · ETS2** (`Macrophage ↑`) | `case_ibd_ets2` | 發炎性腸病 (Inflammatory Bowel Disease) | **ETS2** (`ENSG00000157557`) | `chr21:39099950 T>C` (`rs2836882`) | `Inflammatory_Macrophage` (`SPP1+ IL1B+`) | **上調 `upregulation`** (`+2.84`) | **97.0%** (`0.97`) |
| **AD · BIN1** (`DAM Microglia ↑`) | `case_ad_bin1` | 阿茲海默症 (Alzheimer's Disease) | **BIN1** (`ENSG00000136717`) | `chr2:127135234 C>T` (`rs6733839`) | `DAM_Microglia` (`APOE+ TREM2+`) | **上調 `upregulation`** (`+1.92`) | **94.0%** (`0.94`) |
| **T2D · TCF7L2** (`Beta Cell ↓`) | `case_t2d_tcf7l2` | 第二型糖尿病 (Type 2 Diabetes) | **TCF7L2** (`ENSG00000148737`) | `chr10:112998590 C>T` (`rs7903146`) | `Beta_Cell_Stressed` (`INS+ PDX1lo`) | **下調 `downregulation`** (`-1.65`) | **96.0%** (`0.96`) |
| **IO · TOX** (`Exhausted T ↑`) | `case_io_tox` | 腫瘤免疫耗竭 (Immuno-Oncology) | **TOX** (`ENSG00000198846`) | `chr8:59725400 G>A` (`rs11780547_enh`) | `Exhausted_CD8_T_Cell` (`PD1hi TIM3+`) | **上調 `upregulation`** (`+2.45`) | **95.0%** (`0.95`) |

導覽列右下角會即時顯示目前活動變異的座標膠囊標籤，例如：
`chr21:39,099,950 T>C` | `rs2836882` | `ETS2 +2.84 log₂FC (P=97%)`。

### 3.2 萬用變異與基因搜尋列 (Universal Variant & Gene Search)

在頂部中央搜尋框中，您可以輸入以下任一格式並點擊 **「預測變異」**（呼叫 `POST /api/v1/predict/variant`）：
1. **HGNC 基因名稱**：例如輸入 `IL23R`、`NOD2`、`JAK1`、`PCSK9`、`TREM2`、`APOE`、`TNF`、`PDCD1`，或任意新基因名稱（引擎會自動定位其 hg38 基因座並合成確定性 1Mb 多模態調控預測）。
2. **dbSNP rsID**：例如輸入 `rs2836882`、`rs6733839`、`rs7903146`、`rs10889677`、`rs11591147`。
3. **hg38 基因組座標字串**：支援 `chr21:39099950:T:C`、`chr21:39099950 T>C` 或 `21:39099950:T:C` 格式。

### 3.3 推論引擎熱切換與 API 設定 (`SettingsModal`)

點擊右上角 **「推論與 API 設定」** 按鈕，會開啟 `SettingsModal` 設定視窗：
1. **選擇推論模式**：
   - 點選 **「生物物理模擬引擎 (Biophysical Simulation)」**：無需任何金鑰，立即以本地高擬真模型運作。
   - 點選 **「AlphaGenome Cloud API (Official v2 SDK)」**：下方會展開 `ALPHA_GENOME_API_KEY` 密碼輸入框與 `Google Cloud Vertex AI Project ID` 欄位。若後端已設定過金鑰，標籤會顯示 `已設定 (ag2_...xxxx)`。
   - 點選 **「Local JAX Checkpoint (On-Premise GPU/TPU)」**：下方會展開 `Local JAX / Orbax Checkpoint Path` 路徑輸入框（例如 `/models/alphagenome2-1mb-v2.orbax`）。
2. 點擊 **「套用推論引擎設定」**（呼叫 `POST /api/v1/config`），系統會即刻熱切換推論模式，並自動重新整理當前分析案例。

### 3.4 頂部引擎狀態標籤與優雅降級判讀

- **翠綠色標籤 (`模擬引擎 · Biophysical Sim`)**：目前運行於預設高擬真模擬模式。
- **青藍色標籤 (`Cloud API · AlphaGenome v2`)**：已成功連接雲端 SDK 推論。
- **琥珀色標籤 (`Local JAX Engine`)**：已載入本地端 JAX 權重推論。
- **`已降級` 警示微章**：若您選擇了 `cloud_api` 或 `local_jax`，但環境未安裝對應 SDK 或未輸入金鑰，`config.degraded` 為 `true`，系統會自動降級至 `simulation` 並顯示琥珀色 `已降級` 標籤；將滑鼠移至標籤上可檢視詳細的 `status_message` 診斷說明。

---

## 4. 五大核心互動工作台分步實戰教學

主畫面下方設有五個大型頁籤（`①` 至 `⑤`），對應藥物靶點發現的五個核心階段。

### 4.1 工作台 ①：基因組軌道與 E2G (`LocusTrackViewer`)

**核心目的**：在 1.00 Mb（1,000,000 bp）的廣域基因組視窗內，直觀檢視非編碼風險變異如何透過遠端增強子（Enhancer）跨越數萬至數十萬鹼基調控目標基因的轉錄起始位點（TSS）。

#### 操作步驟與視覺解讀：
1. **頂部機轉摘要卡**：
   - 左卡顯示疾病分類標籤、案例標題、1.00 Mb 視窗範圍（如 `chr21:38.60–39.60 Mb`）、核心結論（`headline`）與詳細分子機轉（`mechanism`）。
   - 右卡顯示主要致病細胞與靶點基因（如 `ETS2` `ENSG00000157557`）、調控方向標籤（玫瑰紅 **上調 Upregulation** 或青藍色 **下調 Downregulation**）、`log₂FC` 以及因果後驗機率 `PIP`。
2. **圖層開關控制列**：
   - 可自由勾選/取消勾選：**`E2G 調控弧線`**、**`Ref 對偶基因`**（灰色虛線）、**`Alt 風險對偶基因`**（實線與半透明面積填色）、**`Delta 差異條形`**（Alt − Ref）。
3. **五層同步對齊 SVG 基因組瀏覽器**：
   - **紅色垂直虛線與頂部紅底標籤**：貫穿所有軌道，精確標示風險變異所在的 hg38 座標（如 `rs2836882 (T>C)`）。
   - **第一層 `E2G 調控弧線 (Enhancer-to-Gene)`**：以 SVG 二次貝茲曲線連接遠端增強子中點與目標基因 TSS。**翠綠色弧線**代表風險對偶基因增強了 E2G 接觸強度（`delta_score >= 0`），**青藍色弧線**代表接觸減弱；弧線粗細正比於 `|delta_score|`。將滑鼠移至任一弧線上，上方資訊列會顯示精確的 Enhancer 起訖座標、Ref/Alt E2G 分數與 Δ 值。
   - **第二層 `基因與外顯子 (hg38 TSS / Strand)`**：繪製 1Mb 視窗內所有基因的外顯子區塊、轉錄方向（`+`/`-`）與 TSS 圓點；目標靶點基因以高亮青藍色與綠色 TSS 標出。
   - **第三至五層多模態波形與 Delta 軌道**：
     - **`scRNA-seq`（轉錄表達訊號 CPM，翠綠色）**
     - **`scATAC-seq`（染色質開放度 Accessibility，青藍色）**
     - **`H3K27ac ChIP`（活性增強子組蛋白修飾，琥珀色）**
     - 每層上方為 Ref（虛線）與 Alt（彩色實線）疊加波形，下方為 120 個空間分箱（Bins）的 `Δ (Alt - Ref)` 差異柱狀圖（正值為翠綠向上、負值為玫瑰紅向下）。
4. **即時十字游標懸停讀數（Synchronized Crosshair）**：
   - 在軌道圖任意位置移動滑鼠，藍色垂直十字線會同步對齊所有軌道，並在上方黑底讀數列即時顯示：`游標座標: chr21:39,099,950 | scRNA Ref → Alt (Δ) | scATAC Δ | H3K27ac Δ | Bin #`。

---

### 4.2 工作台 ②：單細胞圖譜與條件化 (`SingleCellAtlas`)

**核心目的**：鑑定風險變異在人體不同組織與免疫/實質細胞譜系中的**細胞狀態特異性（Cell-State Specificity）**，並允許研究人員將自己實驗室的病患 `scRNA-seq` 表達譜直接投射至 AlphaGenome 2 圖譜中進行**免重訓（Few-Shot）條件化預測**。

#### 左側面板：24 種單細胞狀態互動式 UMAP 圖譜
- **視覺編碼**：
  - **節點顏色**：依目標基因在該細胞狀態下的 `log₂FC` 著色（玫瑰紅/橘紅代表強烈上調，青藍/天藍代表下調，灰藍代表無顯著變化）。
  - **氣泡半徑**：正比於該細胞狀態的因果機率 `Causal PIP (causal_prob)`。
  - **外圈環標記**：主要致病細胞狀態（`is_primary`）與目前選取的細胞節點會顯示高亮外環。
- **互動操作**：
  - 點擊任一 UMAP 氣泡（或右側排名列），下方 **「選取細胞狀態詳情卡」** 會立即更新該細胞的組織來源（`Tissue`）、譜系（`Lineage`）、`Ref 表達`、`Alt 表達`、`log₂FC` 與 `ATAC Δ / PIP`。
  - 點擊詳情卡右上角的 **「以此細胞進行 ISM 與干預模擬 →」** 按鈕，可直接帶著該細胞狀態跳轉至工作台 ③ 執行特異性突變與 CRISPR 模擬！

#### 右側上方：細胞狀態特異性排名熱圖 (Cell-State Specificity Ranking)
- 依 `|log₂FC|` 由大至小排列全部 24 種單細胞狀態，同步呈現水平長條熱圖、組織標籤、數值與因果機率百分比。點擊任一列即可與左側 UMAP 雙向連動高亮。

#### 右側下方：自訂 Few-Shot scRNA-seq 條件化推論面板
當您擁有臨床檢體或特定亞群的單細胞轉錄組數據時，可透過兩種方式輸入（呼叫 `POST /api/v1/predict/scrna-condition`）：
1. **方式 A：`Marker 滑桿` 模式**
   - 輸入 **「自訂細胞狀態名稱」**（例如 `Patient_Inflamed_Colon_Mac_v1`）並選擇 **「來源組織 (Tissue Context)」**（如 `Colon (結腸黏膜)`、`Brain`、`Pancreas`、`Tumor_TME` 等）。
   - 直接拖曳 9 個關鍵譜系 Marker 基因（`SPP1`, `IL1B`, `TNF`, `SPI1`, `TREM2`, `APOE`, `PDCD1`, `TOX`, `INS`）的表達量滑桿（`0.0` ~ `12.0` log1p CPM）。
2. **方式 B：`CSV 貼上/上傳` 模式**
   - 切換至 **「CSV 貼上/上傳」**，可直接貼上 `gene,expression` 格式之文字、點擊 **「上傳 .csv」** 載入本地 CSV 檔，或點擊 **「重設範例 CSV」**。
3. **執行投射與判讀結果**：
   - 點擊琥珀色 **「投射並預測靶點變化」** 按鈕。
   - 後端會計算自訂表達譜與 24 種參考細胞狀態的**餘弦相似度（Cosine Similarity）**，在面板下方列出 Top 3 最相近的參考細胞狀態及預測的靶點 `log₂FC` 與 `PIP`。
   - **UMAP 即時視覺投射**：左側 UMAP 圖譜上會立即出現一顆醒目的 **★ 黃色菱形星標（含光暈外圈）**，標示您的自訂細胞在單細胞潛在空間中的精確落點！

---

### 4.3 工作台 ③：ISM 歸因與干預模擬 (`ISMWorkbench`)

**核心目的**：將解析度從 1Mb 放大至風險變異周圍 **±25bp（共 51 個單一核苷酸位置）**，透過飽和突變掃描（In Silico Saturation Mutagenesis）找出決定轉錄因子結合的關鍵鹼基，並模擬四種基因編輯/表觀遺傳干預手段能否將病態基因表達救援回健康基準。

#### 操作步驟與視覺解讀：
1. **±25bp 單鹼基飽和突變歸因圖譜 (Nucleotide Attribution Sequence Logo)**：
   - 橫軸為以風險變異為中心（`offset = 0`，以**紅色高亮外框**標示）的 `-25bp` 至 `+25bp` 共 51 個基因組位置；底部顯示 hg38 參考序列鹼基（`A` 翠綠、`C` 天藍、`G` 琥珀、`T` 玫瑰紅）。
   - 每個位置的垂直堆疊色塊代表將該處鹼基突變為 `A / C / G / T` 時對目標基因表達的預測貢獻分數（正值在零軸上方、負值在零軸下方）。
   - **滑鼠懸停檢視**：將滑鼠移至任一鹼基柱上，上方讀數列會即時顯示該位置的精確 `Offset`、hg38 座標、參考鹼基 `Ref` 以及突變為 `A`、`C`、`G`、`T` 四種鹼基各自的精確分數（精確至小數點後三位）。
2. **左下：轉錄因子 Motif 結合變化 (`TF Binding Shifts`)**：
   - 自動掃描並列出橫跨變異位點的轉錄因子結合模體（例如 IBD *ETS2* 案例中，`rs2836882 T>C` 產生了高親和力的 **`PU.1 / SPI1`** 與 **`NF-kB`** 結合位點，標示為翠綠色 `GAIN` 或 `STRENGTHENED`；若變異破壞原有結合則標示為玫瑰紅 `DISRUPTION` 或 `WEAKENED`）。
   - 顯示每個 Motif 的家族（`tf_family`）、共識序列（`consensus_seq`）、相對位移區間（`offset`）及 `Ref → Alt (Δ)` 結合分數變化。
3. **右上與右下：治療干預模擬器 (`CRISPRi` / `CRISPRa` / `BaseEdit` / `EnhancerDelete`)**：
   - 點擊頂部四個干預按鈕即可即時呼叫 `POST /api/v1/predict/ism` 切換干預策略：
     - **`CRISPRi 增強子抑制`**：模擬 dCas9-KRAB 靶向該致病增強子進行表觀靜默（適用於 `upregulation` 過度活化靶點，如 *ETS2*、*BIN1*、*TOX*）。
     - **`CRISPRa 啟動子激活`**：模擬 dCas9-VP64/p300 強化轉錄活性（適用於 `downregulation` 功能缺失靶點，如 *TCF7L2*）。
     - **`BaseEdit 精準鹼基編輯`**：模擬 ABE/CBE 單鹼基編輯器將風險對偶基因直接逆轉回健康參考鹼基（通常可達最高的救援效率與專一性）。
     - **`EnhancerDelete 增強子切除`**：模擬 Cas9 雙切移除整個核心增強子片段。
   - **三維度表達比較長條圖**：直觀對比 **「疾病風險基準 (Disease Baseline, 玫瑰紅)」**、**「干預後表達 (Post-Intervention, 翠綠)」** 與 **「健康對偶基準 (Healthy Reference, 青藍)」** 的 CPM 表達量。
   - **救援指標膠囊**：右上角顯示 **`Rescue: XX.X%`（表達救援百分比）** 與 **`Specificity: XX.X%`（靶向專一性指標）**。
   - **鄰近基因順式脫靶風險指標 (`Cis Off-Target Genes`)**：底部列出 1Mb 視窗內鄰近基因（如 `PSMG1`, `BRWD1` 等）在該干預下的連帶表達偏移量 `Δ log₂FC`、距離（kb）與風險等級（`Low` / `Moderate` / `High`），協助評估干預安全性。

---

### 4.4 工作台 ④：成藥性與模態決策 (`DruggabilityDashboard`)

**核心目的**：解決新藥研發中常見的「找到基因卻選錯藥物模態或作用方向」問題。系統根據前一步驟推導出的目標基因與**致病調控方向（`upregulation` vs `downregulation`）**，呼叫 `GET /api/v1/targets/{gene_symbol}/druggability` 進行六軸成藥性評估與模態決策。

#### 1. 頂部靶點總覽與外部權威連結
- 顯示基因符號、Ensembl ID、蛋白質功能分類（`protein_class`，如 `ETS Family Transcription Factor`、`Intracellular Dual-Specificity Kinase`）、致病方向標籤、**「綜合靶點優先級分數 (`overall_priority_score / 100`)」**，以及一鍵開啟 **Open Targets** 與 **ChEMBL Target** 官方頁面的外部連結。

#### 2. 左側：六軸靶點成藥性雷達圖 & Open Targets 遺傳證據卡
- **六軸 SVG 雷達圖 (`0` ~ `100` 分)**：
  1. **遺傳因果 (`Genetic Causality`)**：結合 AlphaGenome 2 因果機率與 Open Targets 遺傳分數。
  2. **細胞特異性 (`Cell Spec`)**：致病效應是否高度集中於特定疾病細胞狀態。
  3. **小分子成藥 (`SM Tractability`)**：是否具備傳統小分子可結合之催化口袋或變構位點。
  4. **生物製劑/PROTAC (`Biologics / PROTAC`)**：是否適合標靶蛋白降解劑（PROTAC / Molecular Glue）、單株抗體或核酸藥物（siRNA/ASO）。
  5. **安全窗口 (`Safety Margin`)**：重要生命器官之基礎表達與潛在毒性安全邊際。
  6. **臨床先例 (`Clinical Precedence`)**：ChEMBL 中是否已有進入臨床階段的同靶點或同通路化合物。
- **Open Targets & GWAS 遺傳證據卡**：顯示 `OT Score`、`ClinVar / eQTL` 註解、孟德爾遺傳證據、相關 GWAS 性狀標籤以及資料來源狀態（Live API 或 Offline Curated KB）。

#### 3. 右側：「作用方向 → 藥物模態」決策矩陣 (Direction-Coupled Modality Matrix)
這是平台最具轉譯價值的核心決策面板——**同一基因在不同調控方向下，推薦與禁忌的藥物模態截然不同**：
- **當致病方向為 `upregulation`（病理性過度活化，如 IBD *ETS2*、AD *BIN1*、IO *TOX*）時**：
  - 🟢 **`Primary 推薦`**：依蛋白質結構域推薦 **PROTAC / Molecular Glue 標靶蛋白降解劑**、**小分子抑制劑 (Small Molecule Inhibitor)**、**siRNA / ASO 核酸沉默療法** 或 **單株抗體阻斷劑**（消除過度活化的致病蛋白）。
  - 🟡 **`Secondary 備選`**：**Enhancer CRISPRi 表觀靜默** 或下游通路抑制劑。
  - 🔴 **`Contraindicated 禁忌`**：明確標記 **Small Molecule Agonist（小分子激動劑）** 與 **CRISPRa / mRNA 補充療法** 為禁忌（`Fit: 5`），因為激活已過度表達的靶點會直接惡化疾病表型！
- **當致病方向為 `downregulation`（病理性表達缺失，如 T2D *TCF7L2*、保護性失活或功能不足靶點）時**：
  - 🟢 **`Primary 推薦`**：**Small Molecule Activator / Positive Allosteric Modulator (正向變構穩定劑/激動劑)**、**Enhancer CRISPRa / 表觀激活劑** 或 **mRNA 替代療法**。
  - 🔴 **`Contraindicated 禁忌`**：明確將 **PROTAC 降解劑 / siRNA 敲低 / 小分子抑制劑** 列為禁忌，避免進一步加深功能缺失病理。

#### 4. 下方：ChEMBL 已知化合物表格 & 四大器官脫靶毒性預警
- **ChEMBL 已知化合物與臨床階段表**：列出相關化合物名稱、`chembl_id`、作用機制、最高臨床試驗階段（`Phase 1` ~ `Phase 4`）、`pChEMBL` 親和力，並自動比對該化合物的作用極性是否與當前疾病所需方向吻合（顯示翠綠色 **`相符 Match`** 或玫瑰紅 **`反向 Mismatch`**）。
- **心 / 肝 / 腎 / 腦 脫靶毒性風險預警卡**：針對藥物安全性審查最關鍵的四大器官（**Heart 心肌細胞**、**Liver 肝細胞**、**Kidney 腎小管上皮**、**CNS 中樞神經元/膠質細胞**），呈現該基因的基礎表達量（`Expr`）、染色質開放度（`ATAC`）、毒性風險等級（`Low` / `Moderate` / `High Risk`）與具體安全建議。

---

### 4.5 工作台 ⑤：VCF 批次變異篩選 (`BatchScreeningCenter`)

**核心目的**：面對 GWAS 篩出的數十至數百個候選變異位點，提供標準 **VCF v4.2** 批次匯入管線，結合指定目標細胞狀態的調控效應與成藥性評分，自動產出候選靶點綜合優先級排行榜，並持久化儲存於 SQLite 任務佇列中。

#### 分步操作教學：
1. **載入或輸入 VCF 變異資料（三種方式任選）**：
   - **一鍵載入範例**：點擊左上角青藍色 **「載入範例 GWAS VCF」** 按鈕（呼叫 `GET /api/v1/batch/sample-vcf`），文字框會自動填入包含 8 個真實 GWAS 標竿與臨床靶點變異（`ETS2 rs2836882`、`BIN1 rs6733839`、`TCF7L2 rs7903146`、`TOX rs11780547`、`IL23R rs10889677`、`NOD2 rs2066844`、`PCSK9 rs11591147`、`TNF rs1800629`）的標準 VCF v4.2 內容。
   - **上傳本地檔案**：點擊 **「上傳 .vcf」** 選擇您的 `.vcf` 或 `.txt` 檔案。
   - **手動貼上**：直接在文字框貼上任意符合 `#CHROM POS ID REF ALT` 欄位格式之變異清單（即使不含 `INFO` 註解欄位，引擎亦會自動推論最近基因與順式調控效應）。
2. **設定篩選條件並提交**：
   - 在 **「目標細胞狀態 (Cell State)」** 下拉選單選擇您關注的致病細胞（如 `Inflammatory_Macrophage (SPP1+ IL1B+)`）。
   - 在 **「疾病研究情境 (Disease Context)」** 輸入適應症名稱（如 `Inflammatory Bowel Disease`；系統會針對與該適應症 GWAS 性狀吻合的靶點給予疾病關聯加權）。
   - 點擊翠綠色 **「提交 VCF 批次靶點篩選」** 按鈕（呼叫 `POST /api/v1/batch/submit`）。
3. **檢視任務佇列與候選靶點優先級排序表**：
   - 左下角 **「批次任務佇列 (SQLite Persisted Jobs)」** 會記錄每一次提交的 `job_id`、疾病情境、目標細胞與完成進度，點擊任一歷史任務可隨時調閱結果。
   - 右側 **「候選靶點綜合優先級排序表」** 依 `綜合評分 (priority_score)` 由高至低排序所有變異，完整列出：`排名 #`、`變異 / rsID`、`靶點基因`（及代表性先導化合物 `Lead`）、`方向 / log₂FC`、`Causal PIP`、`推薦藥物模態` 與 `綜合評分`。
4. **一鍵跳轉深度機轉剖析**：
   - 點擊排序表中的**任一變異列**或右側 **「剖析 ↗」** 按鈕，系統會立即對該變異執行完整 1Mb 預測，並自動切換回 **「工作台 ① 基因組軌道瀏覽器」**，同時連動更新工作台 ②、③、④ 的所有圖表！

---

## 5. 靶點評估報告 (Dossier) 匯出與 REST API 速查表

### 5.1 一鍵匯出靶點報告 (`Markdown` / `JSON` / `CSV`)

完成變異與靶點分析後，點擊頂部導覽列最右側的翠綠色 **「匯出靶點報告 (Dossier) ▾」** 下拉按鈕（呼叫 `POST /api/v1/export/dossier`），可選擇三種格式直接下載至本地電腦：

1. **`Markdown 完整報告 (.md)`**：
   - 產出結構完整的轉譯醫學立項報告，內含：執行摘要、變異與目標基因規格表、成藥性六軸雷達分數表、作用方向耦合之藥物模態建議表、ChEMBL 已知化合物清單、四大器官安全性評估，以及 ±25bp ISM 轉錄因子 Motif 與 CRISPR 干預救援效率摘要。可直接貼入 Notion、GitHub、Confluence 或轉為 PDF 供靶點立項會議使用。
2. **`JSON 結構化數據 (.json)`**：
   - 匯出包含 `case_analysis`、`druggability_assessment` 與 `ism_perturbation` 完整巢狀結構的標準 JSON 檔案，適合生信管線或下游機器學習模型串接。
3. **`CSV 靶點摘要表 (.csv)`**：
   - 匯出扁平化指標欄位（基因、變異、細胞狀態、log2FC、PIP、六軸成藥性分數、首選模態、干預救援率等），可直接以 Microsoft Excel、Google Sheets 或 R/Pandas 開啟。

### 5.2 後端 `/api/v1/*` REST API 端點完整速查表

| HTTP 方法 | 端點路徑 (Path) | 功能說明 | 關鍵請求參數 / Body | 回傳主要結構 |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/health` | 服務健康狀態與推論引擎模式檢查 | 無 | `{status, mode, effective_mode, version, sdk_available, jax_available, degraded, details}` |
| `GET` | `/api/v1/config` | 取得目前推論引擎設定與能力旗標 | 無 | `EngineConfig` (`mode`, `effective_mode`, `api_key_configured`, `degraded`, `status_message`...) |
| `POST` | `/api/v1/config` | 熱切換推論模式或更新 API Key / JAX 路徑 | `{mode, api_key?, vertex_project?, jax_checkpoint_path?}` | 更新後之 `EngineConfig` |
| `GET` | `/api/v1/cases` | 列出 4 大標竿疾病驗證案例摘要 | 無 | ` list[BenchmarkCaseSummary]` |
| `GET` | `/api/v1/cases/{case_id}` | 取得指定標竿案例之完整 1Mb 多模態預測 | Path: `case_id` (`case_ibd_ets2` 等) | `VariantPredictionResponse` |
| `POST` | `/api/v1/predict/variant` | 萬用變異/基因/rsID/座標 1Mb 多模態預測 | `{query?, case_id?, gene_symbol?, rsid?, chrom?, pos?, ref?, alt?, cell_state_id?}` | `VariantPredictionResponse` (含 120 點 `tracks`, `e2g_links`, 24 種 `cell_state_effects`) |
| `POST` | `/api/v1/predict/ism` | 執行 ±25bp (51bp) ISM 歸因與 CRISPR 干預模擬 | `{variant_id?, chrom, pos, ref, alt, gene_symbol, cell_state_id, intervention_type, window_bp}` | `ISMResponse` (`sequence_window`, `motif_hits`, `perturbation_result`) |
| `POST` | `/api/v1/predict/scrna-condition` | 自訂 Few-Shot scRNA-seq 表達譜投射與條件化預測 | `{profile_name, tissue, gene_symbol, chrom, pos, ref, alt, marker_expression?, csv_text?}` | `ScRNAConditionResponse` (`projected_umap`, `matched_reference_states`, `predicted_target_effect`) |
| `GET` | `/api/v1/targets/{gene_symbol}/druggability` | 六軸成藥性、方向耦合模態矩陣與器官毒性評估 | Path: `gene_symbol`; Query: `direction`, `cell_state`, `causal_prob` | `DruggabilityResponse` (`radar_scores`, `modality_recommendations`, `known_compounds`, `organ_safety_profile`) |
| `GET` | `/api/v1/batch/sample-vcf` | 取得內建 8 個真實 GWAS 變異之範例 VCF v4.2 | 無 | `{filename, variant_count, vcf_text}` |
| `POST` | `/api/v1/batch/submit` | 提交 VCF 批次變異篩選並持久化至 SQLite | `{vcf_text, target_cell_state, disease_context}` | `BatchJob` (`job_id`, `status`, `total_variants`, `results` 排序清單) |
| `GET` | `/api/v1/batch/jobs` | 列出歷史 VCF 批次篩選任務清單 | Query: `limit` (預設 50) | `list[BatchJob]` |
| `GET` | `/api/v1/batch/jobs/{job_id}` | 依 `job_id` 查詢單一批次篩選任務詳情 | Path: `job_id` | `BatchJob` |
| `POST` | `/api/v1/export/dossier` | 產生 Markdown / JSON / CSV 靶點評估報告 | `{case_data, druggability_data?, ism_data?, fmt}` | `{filename, mime_type, content}` |

### 5.3 命令列 `curl` / Python 呼叫範例

您也可以直接透過 Python 腳本或命令列自動化呼叫後端 API：

```python
import httpx

BASE_URL = "http://127.0.0.1:8000/api/v1"

# 1. 查詢任意基因或變異 (例如 IL23R)
pred = httpx.post(f"{BASE_URL}/predict/variant", json={"query": "IL23R"}).json()
print(f"Target: {pred['target_gene']['symbol']} | log2FC: {pred['target_gene']['log2_fc']} | PIP: {pred['target_gene']['causal_prob']}")

# 2. 根據預測之調控方向查詢成藥性與推薦藥物模態
gene = pred["target_gene"]["symbol"]
direction = pred["target_gene"]["direction"]
cell_state = pred["primary_cell_state"]["cell_state_id"]
drug = httpx.get(
    f"{BASE_URL}/targets/{gene}/druggability",
    params={"direction": direction, "cell_state": cell_state, "causal_prob": pred["target_gene"]["causal_prob"]},
).json()

print("Overall Priority Score:", drug["overall_priority_score"])
for rec in drug["modality_recommendations"]:
    print(f"  [{rec['priority']}] {rec['modality']} (Fit={rec['fit_score']}): {rec['required_action']}")
```

---
*AlphaGenome 2 Drug Target Studio — Precision Cis-Regulatory Genomics & Translational Target Validation Platform.*
