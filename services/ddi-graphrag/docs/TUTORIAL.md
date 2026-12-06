# 台灣健保藥物知識圖譜與 GraphRAG 臨床 AI 藥師 — 完整教學手冊

本文件提供從 **零基礎環境建置**、**知識圖譜架構解析**、**WebUI 四大功能實戰操作**、**跨網路遠端部署**，到 **擴充自訂健保藥品與 API 串接** 的完整手把手教學。

---

## 目錄

1. [環境安裝與啟動教學](#1-環境安裝與啟動教學)
2. [知識圖譜資料模型 (Graph Schema) 解析](#2-知識圖譜資料模型-graph-schema-解析)
3. [四階段 Multi-Hop GraphRAG 推論原理](#3-四階段-multi-hop-graphrag-推論原理)
4. [WebUI 四大功能分頁操作指南](#4-webui-四大功能分頁操作指南)
5. [多人共用與跨網路部署教學 (LAN & Cloudflare Tunnel)](#5-多人共用與跨網路部署教學-lan--cloudflare-tunnel)
6. [如何擴充更多台灣健保藥物](#6-如何擴充更多台灣健保藥物)
7. [REST API 開發者串接指南](#7-rest-api-開發者串接指南)
8. [自動化測試與常見問題排除](#8-自動化測試與常見問題排除)

---

## 1. 環境安裝與啟動教學

### 1.1 系統需求
- **作業系統**：Windows 10/11、macOS 或 Linux
- **Python 版本**：Python 3.11 以上（建議 Python 3.12 / 3.13）
- **本地端 LLM（推薦）**：[Ollama](https://ollama.com/)（預設使用 `gemma4:e4b`，亦可於介面動態切換為 `gemma4:26b` 或其他模型）
- **圖譜資料庫（選配）**：Neo4j 5.x（若未啟動 Neo4j，系統會自動使用內建的 **同步記憶體圖譜鏡像引擎**，所有功能與多跳檢索皆可 100% 正常運作）

### 1.2 安裝步驟

1. **進入專案目錄並安裝依賴套件**：
   ```powershell
   cd d:\AI_drug_knowledge_graph
   pip install -r requirements.txt
   ```

2. **檢查環境設定檔 (`.env`)**：
   專案根目錄已附帶 `.env` 與 `.env.example`，預設內容如下：
   ```ini
   NEO4J_URI=bolt://localhost:7687
   NEO4J_USER=neo4j
   NEO4J_PASSWORD=password123
   NEO4J_DATABASE=neo4j

   OLLAMA_BASE_URL=http://localhost:11434
   OLLAMA_MODEL=gemma4:e4b

   APP_HOST=0.0.0.0
   APP_PORT=8000
   ```

3. **啟動本地端 Ollama 模型服務**：
   確認 Ollama 已在背景執行，並檢查可用模型：
   ```powershell
   ollama list
   ```
   > 💡 若想切換其他本地模型，直接於 WebUI 右上角或「管理後台」下拉選單切換即可，無須重啟程式。

4. **（選配）使用 Docker 啟動 Neo4j 5 圖譜資料庫**：
   若電腦已安裝 Docker Desktop，可一鍵啟動含 APOC 外掛的 Neo4j 5 容器：
   ```powershell
   docker compose up -d
   ```
   - Neo4j Browser 介面：`http://localhost:7474`（帳號 `neo4j` / 密碼 `password123`）
   - 即使不執行此步驟，FastAPI 啟動時也會自動載入 `data/tw_nhi_drugs_curated.json` 並建立完整的記憶體知識圖譜。

5. **啟動 FastAPI + WebUI 伺服器**：
   ```powershell
   python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
   看到 `Application startup complete.` 後，即可打開瀏覽器訪問 **`http://127.0.0.1:8000`**。

---

## 2. 知識圖譜資料模型 (Graph Schema) 解析

本系統將台灣健保藥品、代謝途徑與臨床風險建模為由 **5 種節點 (Nodes)** 與 **5 種有向/雙向關聯邊 (Relationships)** 構成的屬性圖 (Property Graph)：

```mermaid
erDiagram
    DRUG ||--o{ INTERACTS_WITH : "1-Hop 直接交互作用 (CONTRAINDICATED/MAJOR/MODERATE/MINOR)"
    DRUG }o--o{ ENZYME : "METABOLIZED_BY (受質 Substrate)"
    DRUG }o--o{ ENZYME : "MODULATES (抑制 Inhibitor / 誘導 Inducer)"
    DRUG }o--o{ CONDITION : "TREATS (核准適應症)"
    DRUG }o--o{ ATCCLASS : "BELONGS_TO_CLASS (WHO ATC 分類)"
    DRUG }o--o{ ADVERSE_EVENT : "CAUSES_RISK (潛在嚴重不良反應)"
```

### 2.1 五大節點類型 (Node Labels)
| 節點標籤 | 目前數量 | 核心屬性 | 實例 |
| :--- | :---: | :--- | :--- |
| `:Drug` | **130** | `id`, `name_zh`, `name_en`, `brand_names_tw`, `nhi_codes`, `atc_code`, `category_zh`, `nhi_note`, `dosage_note_zh` | `clopidogrel` (保栓通, `BC22543100`) |
| `:Enzyme` | **10** | `id`, `name`, `name_zh`, `type` (`Enzyme`/`Transporter`), `description_zh` | `CYP3A4`, `CYP2C19`, `CYP2D6`, `UGT1A1`, `P-gp`, `OCT2` |
| `:Condition` | **233** | `name` (臨床適應症名稱) | `高血壓`, `心房顫動`, `第二型糖尿病`, `痛風` |
| `:ATCClass` | **77** | `code`, `name_zh`, `therapeutic_group` | `B01AC` (抗血小板凝集劑), `C10AA` (Statin) |
| `:AdverseEvent` | **240** | `name` (交互作用引發之不良事件) | `橫紋肌溶解症`, `重大出血`, `QT 間期延長`, `高血鉀` |

### 2.2 臨床交互作用四級嚴重度 (`severity`)
1. 🔴 **`CONTRAINDICATED`（禁忌併用）**：絕對禁止同時開立，可能導致致命性心律不整、休克低血壓、橫紋肌溶解或嚴重出血（如：`Paxlovid + Ivabradine`、`寬胸 + 威而鋼`、`適撲諾 + 素果`）。
2. 🟠 **`MAJOR`（嚴重交互作用）**：具高度臨床風險，強烈建議更換替代藥、調整劑量或嚴密監測（如：`保栓通 + 百抑潰`、`可邁丁 + 痛風利仙`、`氧化鎂 + 獨克士黴素`）。
3. 🟡 **`MODERATE`（中度交互作用）**：可能影響藥效或增加副作用，需注意服藥間隔（如錯開 2~4 小時）或追蹤生化指標（如：`普達錠 + 百抑潰`、`瑞倍適 + 昂特欣`）。
4. 🟢 **`MINOR`（輕度交互作用 / 臨床協同留意）**：風險較低或屬臨床常見合理併用，僅需常規衛教觀察（如：`波斯卡 + 活路利淨`、`怡妥錠 + 立普妥`）。

---

## 3. 四階段 Multi-Hop GraphRAG 推論原理

當使用者輸入自然語言提問（例如：*「阿公有吃保栓通跟立普妥，最近胃痛想吃百抑潰可以嗎？有什麼替代胃藥？」*），系統不會只做關鍵字搜尋，而是依序執行以下四個圖譜推論階段：

```mermaid
sequenceDiagram
    autonumber
    actor User as 使用者 / 醫師 / 藥師
    participant Linker as 1. 台灣健保實體連結器
    participant Graph as 2. 雙引擎知識圖譜 (1~3 Hop)
    participant LLM as 3. 本地 Ollama (gemma4)

    User->>Linker: 輸入自然語言或處方藥單 (含台灣商品名/健保碼/症狀)
    Linker->>Linker: 解析藥品 ID (clopidogrel, atorvastatin, omeprazole) 與意圖 (胃潰瘍)
    Linker->>Graph: 觸發 4-Stage Multi-Hop 檢索
    Graph-->>Graph: Stage 1 (1-Hop): 查詢 :INTERACTS_WITH 直接交互作用
    Graph-->>Graph: Stage 2 (2-Hop): 追蹤 Omeprazole -[MODULATES]-> CYP2C19 <-[METABOLIZED_BY]- Clopidogrel
    Graph-->>Graph: Stage 3 (2-Hop): 檢查同 ATC 分類重複用藥 & 疊加不良反應風險
    Graph-->>Graph: Stage 4 (3-Hop): 搜尋同屬 A02B 且與保栓通/立普妥無嚴重衝突之安全替代藥 (Famotidine, Pantoprazole, Rabeprazole)
    Graph->>LLM: 注入結構化圖譜證據 (Serialized Graph Context) + 執行的 Cypher 紀錄
    LLM-->>User: 輸出具圖譜實證根據之繁體中文臨床藥師建議 + 互動式子圖視覺化
```

---

## 4. WebUI 四大功能分頁操作指南

開啟瀏覽器進入主畫面後，左側為功能導覽與操作區，右側為 **D3.js 互動式知識圖譜畫布** 與 **即時 Cypher 查詢追蹤器**。

### 4.1 💬 分頁一：AI 藥師對話 (GraphRAG Chat)
- **功能說明**：用台灣日常口語、藥品商品名、學名或症狀直接向 AI 藥師提問。
- **使用技巧**：
  1. **快速範例按鈕**：點擊對話框上方的預設情境按鈕（例如：*「保栓通 + 百抑潰 (CYP2C19)」*、*「倍拉維 (Paxlovid) + 素果 + 脈優」*、*「長期吃可邁丁頭痛止痛藥選擇」*）即可體驗多跳推論。
  2. **目前用藥記憶列 (`目前處方背景`)**：若先在「處方檢查器」或「健保藥典」加入了病人的常規慢箋藥物，對話框上方會顯示目前背景處方，您可以直接追問：*「那我感冒流鼻水可以吃什麼抗過敏藥？」*，AI 藥師會自動將背景慢箋納入比對。
  3. **查看圖譜檢索證據**：每則 AI 回覆下方皆可展開 **「查看 GraphRAG 檢索證據與替代方案」**，同時右側圖譜會自動聚焦於該次對話涉及的藥品、酵素與不良反應節點。

#### 推薦測試提問範例：
- `吃倍拉維 (Paxlovid) 治療新冠，原本有吃康立來 (Ivabradine) 怎麼辦？可以改用莫納皮拉韋嗎？`
- `病人有吃百憂解 (Fluoxetine)，心臟科開耐比洛 (Nebivolol) 會有什麼酵素交互作用？`
- `服用福善美 (Alendronate) 或獨克士黴素 (Doxycycline) 可以跟氧化鎂一起吃嗎？要間隔多久？`
- `吃開羅理黴素期間想吃止吐促蠕動胃藥，摩吐琳 (Domperidone) 安全嗎？改用摩暢 (Mosapride) 可以嗎？`

---

### 4.2 📋 分頁二：多藥處方交互作用檢查器 (Prescription DDI Checker)
- **功能說明**：專為多科別慢箋整合設計，一次輸入 2～10 種藥物，瞬間產出完整處方安全評估報告。
- **操作步驟**：
  1. 在搜尋框輸入 **中文學名**、**英文學名**、**台灣商品名**（如：`健安心`、`寬胸`、`威而鋼`、`痛風利仙`）或 **10 碼健保代碼**（如：`BC24621100`）。
  2. 點擊下拉建議項目將藥品加入處方清單（亦可點擊「帶入高風險慢箋範例」快速測試）。
  3. 點擊 **「執行多跳圖譜處方檢查」**。
  4. 系統會立即列出：
     - **最高風險等級警示橫幅**
     - **1-Hop 直接交互作用明細**（含機轉、臨床影響、處置建議與證據等級）
     - **2-Hop 代謝酵素 / 轉運蛋白衝突路徑**
     - **同類重複用藥警示 & 共病不良反應風險疊加**
     - **3-Hop 圖譜驗證安全替代藥物建議**（點擊替代藥旁的「一鍵替換」即可直接置換處方並重新驗證！）
  5. 點擊右上角 **「📋 複製處方報告」**，即可將結構化臨床評估報告複製到剪貼簿，方便貼入病歷交班或衛教單。

---

### 4.3 📖 分頁三：台灣健保藥典瀏覽 (NHI Drug Catalog)
- **功能說明**：瀏覽與檢索系統內建的全部 **130 種台灣健保常用藥品**。
- **操作步驟**：
  1. 可透過上方關鍵字搜尋框（支援商品名、學名、ATC 碼、健保碼）或 **臨床科別分類標籤**（心血管、內分泌糖尿病、腸胃、感染、神經精神、泌尿痛風過敏等）快速篩選。
  2. 每張藥品卡片皆顯示：中英文學名、台灣常見商品名、健保代碼、ATC 分類、核准適應症、代謝酵素角色 (`Substrate` / `Inhibitor` / `Inducer`) 以及健保臨床注意事項。
  3. 點擊卡片上的：
     - **「🕸️ 探索圖譜」**：右側畫布立即展開該藥物的 1-Hop / 2-Hop 交互作用與酵素網路子圖。
     - **「➕ 加入處方檢查」**：將該藥品加入處方清單，並同步成為 AI 對話的背景用藥。

---

### 4.4 ⚙️ 分頁四：資料匯入與管理後台 (ETL & Neo4j / Ollama Admin)
- **功能說明**：管理外部健保 CSV 匯入、Neo4j 資料庫連線同步與本地 Ollama 模型設定。
- **三大管理模組**：
  1. **健保開放資料 CSV 批次匯入 (ETL)**：
     - 可直接上傳符合格式的 `.csv` 檔案，或點擊 **「載入內建健保 CSV 範例 (`sample_nhi_open_data.csv`)」**，動態將新藥品與交互作用寫入知識圖譜。
  2. **Neo4j 圖譜資料庫連線與同步**：
     - 輸入 Neo4j Bolt URI、帳號密碼後點擊 **「連線並同步圖譜」**，系統會將記憶體中全部 130 種藥物、10 個酵素與 343 條交互作用完整寫入 Neo4j。
     - 點擊 **「重新載入本地 JSON 藥典」** 可隨時從 `data/tw_nhi_drugs_curated.json` 熱重載最新資料，無須重啟伺服器。
  3. **本地端 Ollama 模型設定**：
     - 可動態切換本機已安裝的不同 LLM（例如在快速回應的 `gemma4:e4b` 與深度推理的 `gemma4:26b` 間一鍵切換）。

---

## 5. 多人共用與跨網路部署教學 (LAN & Cloudflare Tunnel)

本系統支援兩種分享方式，讓其他電腦、手機或平板的使用者也能直接使用您的 WebUI 與本地模型：

### 5.1 方法 A：同區域網路分享 (同 Wi-Fi / 診所或實驗室內網)
1. 確保伺服器啟動時綁定 `0.0.0.0`：
   ```powershell
   python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
2. 點擊 WebUI 右上角的 **「🌐 分享給其他使用者」** 按鈕。
3. 彈出視窗會自動偵測並顯示您的區網網址（例如 `http://192.168.1.104:8000`）與 **手機掃描用 QR Code**。
4. 若其他設備無法連入，請在 Windows PowerShell（以系統管理員身分）執行視窗內提供的防火牆開通指令：
   ```powershell
   New-NetFirewallRule -DisplayName "Taiwan NHI GraphRAG WebUI (Port 8000)" -Direction Inbound -LocalPort 8000 -Protocol TCP -Action Allow
   ```

### 5.2 方法 B：非同區域網路 (跨網際網路) Cloudflare Quick Tunnel 免設定部署
若使用者位於不同網路（例如：手機使用 4G/5G 行動網路、跨院區或外部合作夥伴），無須申請固定 IP、無須設定路由器 Port Forwarding，也無須註冊帳號，即可透過 **Cloudflare Quick Tunnel** 產生免費 HTTPS 公網網址：

1. **安裝 `cloudflared`（若尚未安裝）**：
   ```powershell
   winget install --id Cloudflare.cloudflared --accept-package-agreements --accept-source-agreements
   ```
2. **確認本機 FastAPI 已在 Port `8000` 執行後，開啟新的終端機執行**：
   ```powershell
   & "C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://127.0.0.1:8000
   ```
3. **取得公網 HTTPS 網址**：
   終端機輸出中會出現如下方框：
   ```text
   +--------------------------------------------------------------------------------------------+
   |  Your quick Tunnel has been created! Visit it at (it may take some time to be reachable):  |
   |  https://xxxx-xxxx-xxxx-xxxx.trycloudflare.com                                             |
   +--------------------------------------------------------------------------------------------+
   ```
4. 將該 `https://*.trycloudflare.com` 網址傳送給任何外網使用者，對方即可直接透過瀏覽器使用完整的 WebUI 與您的本地端 Ollama 模型！
   > ⚠️ **注意**：保持該終端機視窗開啟即可維持外部連線；關閉視窗即立刻切斷外網存取，保障安全性。

---

## 6. 如何擴充更多台灣健保藥物

您可以透過以下兩種方式持續擴充知識庫：

### 6.1 方法一：直接編輯核心 JSON 知識庫 (`data/tw_nhi_drugs_curated.json`)
1. 打開 [data/tw_nhi_drugs_curated.json](../data/tw_nhi_drugs_curated.json)。
2. 在 `"drugs"` 陣列中新增藥品物件：
   ```json
   {
     "id": "pitavastatin",
     "name_zh": "匹伐他汀 (力清之)",
     "name_en": "Pitavastatin",
     "brand_names_tw": ["力清之膜衣錠", "Livalo", "Pitavastatin"],
     "nhi_codes": ["BC25388100", "AC59801100"],
     "atc_code": "C10AA08",
     "atc_class_zh": "HMG-CoA 還原酶抑制劑 (Statin)",
     "category_zh": "心血管/降血脂用藥",
     "indications_zh": ["原發性高膽固醇血症", "混合型高血脂"],
     "nhi_note": "幾乎不經 CYP3A4 代謝，主要經 UGT1A1 與 OATP1B1 排出。",
     "dosage_note_zh": "1–4 mg QD。",
     "metabolized_by": [
       {"enzyme": "UGT1A1", "role": "substrate"},
       {"enzyme": "OATP1B1", "role": "substrate"}
     ],
     "modulates": []
   }
   ```
3. 在 `"interactions"` 陣列中新增交互作用物件：
   ```json
   {
     "source": "pitavastatin",
     "target": "gemfibrozil",
     "severity": "MAJOR",
     "severity_zh": "嚴重交互作用",
     "mechanism_zh": "Gemfibrozil 抑制 OATP1B1 與 UGT 結合代謝，提高 Pitavastatin 暴露量。",
     "clinical_effect_zh": "肌酸激酶上升與橫紋肌溶解症風險增加。",
     "management_zh": "避免併用 Gemfibrozil 與 Statin。",
     "adverse_events": ["橫紋肌溶解風險", "肌痛"],
     "evidence_level": "High"
   }
   ```
4. （選用）在 [app/graphrag/entity_linker.py](../app/graphrag/entity_linker.py) 的 `COLLOQUIAL_SINGLE_DRUG_ALIASES` 加入台灣常用口語簡稱（如 `"力清之": "pitavastatin"`）。
5. 回到 WebUI「⚙️ 管理後台」點擊 **「重新載入本地 JSON 藥典」**（或呼叫 `POST /api/graph/reload`），即可立即生效！

### 6.2 方法二：透過 CSV 檔案於 WebUI 批次匯入
準備 UTF-8 編碼之 CSV 檔案（可參考 [data/sample_nhi_open_data.csv](../data/sample_nhi_open_data.csv)），包含欄位：
`drug_id,name_zh,name_en,brand_names_tw,nhi_codes,atc_code,atc_class_zh,category_zh,indications_zh,nhi_note,dosage_note_zh,metabolized_by,modulates,interactions_json`
於 WebUI「⚙️ 管理後台」上傳，系統便會自動解析並寫入圖譜。

---

## 7. REST API 開發者串接指南

本系統所有功能皆提供標準 JSON REST API，並內建 OpenAPI 文件（啟動伺服器後瀏覽 `http://127.0.0.1:8000/docs`）：

| HTTP 方法 | 端點路徑 | 功能說明 |
| :---: | :--- | :--- |
| `GET` | `/api/health` | 查詢系統健康狀態、知識圖譜節點/邊統計、Neo4j 與 Ollama 狀態 |
| `GET` | `/api/drugs` | 檢索藥典清單（支援 `?q=關鍵字&category=分類`） |
| `GET` | `/api/drugs/{drug_id}/subgraph` | 取得單一藥品的 1~2 Hop 鄰近知識圖譜子圖 (`?hops=1`) |
| `GET` | `/api/graph` | 取得完整或篩選後之知識圖譜視覺化節點與邊 |
| `POST` | `/api/ddi/check` | **多藥處方交互作用與 3-Hop 安全替代藥物檢查** |
| `POST` | `/api/chat` | **GraphRAG AI 藥師對話端點** |
| `POST` | `/api/graph/reload` | 熱重載 `data/tw_nhi_drugs_curated.json` 藥典資料 |
| `POST` | `/api/etl/import-csv` | 批次匯入健保藥品 CSV |

### API 呼叫範例 (PowerShell)

#### 1. 呼叫多藥處方檢查 (`/api/ddi/check`)
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/ddi/check" `
  -Method POST `
  -ContentType "application/json; charset=utf-8" `
  -Body '{"drugs": ["倍拉維", "康立來", "寬胸", "威而鋼"]}' | ConvertTo-Json -Depth 6
```

#### 2. 呼叫 GraphRAG AI 藥師對話 (`/api/chat`)
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/chat" `
  -Method POST `
  -ContentType "application/json; charset=utf-8" `
  -Body '{"message": "我有吃百憂解跟耐比洛，這兩顆藥有交互作用嗎？", "history": [], "active_drugs": []}' | ConvertTo-Json -Depth 6
```

---

## 8. 自動化測試與常見問題排除

### 8.1 執行完整 Pytest 測試套件
```powershell
cd d:\AI_drug_knowledge_graph
python -m pytest -v
```
測試項目涵蓋：
1. `test_knowledge_graph_initialization`：驗證 130+ 種藥物、10 個酵素（含 `UGT1A1`, `OCT2`）與 270+ 條交互作用完整性。
2. `test_v3_taiwan_nhi_brands_pathways_and_alternatives`：驗證台灣健保商品名解析、`CYP3A4`/`CYP2D6` 代謝路徑與 `Molnupiravir`/`Mosapride` 3-Hop 安全替代藥推論。
3. `test_entity_linker_taiwan_brands_and_nhi_codes`：驗證中英文學名、台灣商品名與 10 碼健保代碼精準連結。
4. `test_graphrag_retriever_multihop_pathways_and_alternatives`：驗證多跳檢索器與 Cypher 查詢生成。
5. `test_fastapi_endpoints`：驗證所有 REST API、CSV ETL 匯入、圖譜熱重載與 Ollama `/api/chat` 端到端整合。

### 8.2 常見問題 (FAQ)

- **Q1：啟動時出現 `Neo4j not reachable at bolt://localhost:7687` 警告怎麼辦？**
  - **A**：這是正常提示！代表您尚未啟動外部 Neo4j 服務，系統已自動切換為 **內建同步記憶體知識圖譜模式 (In-Memory Graph Mirror)**，所有多跳檢索、D3 圖譜視覺化與 AI 對話皆可 100% 正常運作。
- **Q2：AI 對話回應速度較慢或想換更快的模型？**
  - **A**：模型推理速度取決於本機 GPU/CPU 與所選模型大小。建議日常即時問答選擇 `gemma4:e4b`（約 3～8 秒），需要深度長文分析時再於 WebUI 切換為 `gemma4:26b`。
- **Q3：醫療免責聲明**
  - **A**：本系統提供之知識圖譜檢索與 AI 藥師回覆僅供臨床醫事人員教學研究與用藥安全參考，實際處方調整請務必由主治醫師與臨床藥師依據病患個別肝腎功能（如 eGFR、Child-Pugh）與臨床指引裁量。
