# 台灣健保常見藥物交互作用知識圖譜與 GraphRAG 臨床 AI 藥師系統

一套結合 **Neo4j 圖譜資料庫（含雙引擎同步記憶體圖譜）**、**多跳知識圖譜檢索增強生成 (Multi-Hop GraphRAG)** 與 **本地端大語言模型 (Ollama)** 的台灣健保用藥安全與藥物交互作用 (DDI) 臨床輔助系統。

> 📘 **完整手把手教學手冊**：請參閱 [docs/TUTORIAL.md](docs/TUTORIAL.md)

---

## 1. 專案核心特色

1. **台灣健保本土化知識圖譜 (`130` 種藥品 / `343` 條臨床交互作用)**
   - 收錄台灣門診與慢性病最常見之 **130 種健保處方藥**、**265 組唯一健保代碼 (NHI Codes)**、台灣常用中英文商品名（如：保栓通、立普妥、脈優、倍拉維、健安心、百憂解、可邁丁、氧化鎂等）、WHO ATC 藥理分類與健保給付注意事項。
   - 內建 **10 個關鍵代謝酵素與轉運蛋白節點**：`CYP3A4`、`CYP2C9`、`CYP2C19`、`CYP2D6`、`CYP1A2`、`CYP2C8`、`UGT1A1`、`P-gp`、`OATP1B1`、`OCT2`。
2. **四階段多跳 GraphRAG 推論引擎 (4-Stage Multi-Hop GraphRAG)**
   - **1-Hop 直接交互作用 (`:INTERACTS_WITH`)**：即時比對處方內所有藥物配對之嚴重度（`CONTRAINDICATED` 禁忌併用、`MAJOR` 嚴重、`MODERATE` 中度、`MINOR` 輕度）、機轉與臨床處置建議。
   - **2-Hop 代謝酵素與轉運蛋白路徑 (`:MODULATES -> :Enzyme <- :METABOLIZED_BY`)**：自動追蹤抑制劑 (Inhibitor) 或誘導劑 (Inducer) 如何影響受質藥物 (Substrate) 代謝（例如：Omeprazole 抑制 `CYP2C19` 阻斷 Clopidogrel 活化）。
   - **2-Hop 同類重複用藥 (`:BELONGS_TO_CLASS`) 與共病不良反應疊加 (`:CAUSES_RISK`)**：偵測同 ATC 分類重複開方（如同時開立兩種 NSAIDs 或兩種 Alpha-1 阻斷劑）及多重出血/QT 延長/呼吸抑制風險。
   - **3-Hop 圖譜驗證安全替代用藥推論 (`:TREATS` / 治療等效群組)**：當處方出現禁忌或嚴重交互作用時，自動於圖譜中搜尋同適應症、且與患者現有其他用藥無高風險衝突之安全替代藥（例如：`Paxlovid + Ivabradine` 自動推薦改用不經 CYP 代謝之 `Molnupiravir`；`Simvastatin + Clarithromycin` 自動推薦 `Rosuvastatin` 或 `Pitavastatin`）。
3. **雙引擎高可用圖譜架構 (Neo4j + In-Memory Synchronized Graph Mirror)**
   - 支援完整 **Neo4j 5** (`bolt://localhost:7687`) 圖譜讀寫與 Cypher 查詢；若環境未啟動 Docker / Neo4j，系統會無縫切換至內建同步記憶體圖譜引擎，確保 100% 離線與零依賴啟動。
4. **地端私密 AI 藥師對話 (Local Ollama LLM + 確定性規則雙模備援)**
   - 預設串接本地端 **Ollama**（如 `gemma4:e4b`、`gemma4:26b` 等），患者處方資料完全保留於本機端；若未安裝 Ollama，亦內建結構化臨床藥師回覆產生器。
5. **互動式全功能 WebUI**
   - 提供 **AI 藥師對話 (Chat)**、**多藥處方交互作用檢查器 (Prescription Checker)**、**台灣健保藥典瀏覽 (NHI Drug Catalog)**、**CSV 批次匯入與 Neo4j 管理後台 (ETL & Admin)**，以及 **D3.js 互動式知識圖譜視覺化**。

---

## 2. 系統架構圖

```mermaid
flowchart TB
    subgraph Client["前端互動介面 (WebUI / API Clients)"]
        UI_Chat["💬 AI 藥師對話\n(含目前處方記憶列)"]
        UI_Check["📋 多藥處方檢查器\n(一鍵複製臨床報告)"]
        UI_Catalog["📖 台灣健保藥典瀏覽\n(130 藥品 / 265 健保碼)"]
        UI_D3["🕸️ D3.js 互動知識圖譜\n(節點探索與多跳子圖)"]
    end

    subgraph FastAPI["FastAPI 核心服務層 (app/main.py)"]
        Linker["台灣健保實體連結器\nTaiwanNHIEntityLinker\n(商品名/學名/健保碼/症狀意圖)"]
        Retriever["四階段多跳檢索器\nGraphRAGRetriever\n(1-Hop DDI / 2-Hop CYP / 3-Hop 替代藥)"]
        Agent["GraphRAG 臨床藥師代理\nGraphRAGPharmacistAgent"]
        ETL["CSV / JSON 批次匯入器\nNHIOpenDataETLImporter"]
    end

    subgraph Storage["雙引擎知識圖譜層 & 本地模型"]
        Store["KnowledgeGraphStore\n(記憶體同步圖譜 + Cypher 產生器)"]
        Neo4j[("Neo4j 5 圖譜資料庫\nbolt://localhost:7687")]
        Ollama[["本地端 Ollama LLM\nhttp://localhost:11434"]]
    end

    Client --> FastAPI
    Linker --> Retriever
    Retriever --> Store
    Store <-->|雙向同步 / 自動備援| Neo4j
    Retriever --> Agent
    Agent --> Ollama
    ETL --> Store
```

---

## 3. 專案目錄結構

```text
d:\AI_drug_knowledge_graph\
├── app/
│   ├── main.py                  # FastAPI 應用程式入口與 REST API 路由
│   ├── config.py                # 環境變數設定 (.env 載入)
│   ├── models.py                # Pydantic 請求/回應資料模型
│   ├── database/
│   │   ├── neo4j_store.py       # Neo4j 5 + 記憶體雙引擎圖譜核心與 1~3 Hop 查詢
│   │   └── etl_importer.py      # 健保開放資料 CSV 匯入與圖譜擴充模組
│   ├── graphrag/
│   │   ├── entity_linker.py     # 台灣商品名、健保碼、口語別名與症狀意圖實體連結器
│   │   ├── retriever.py         # 4-Stage Multi-Hop GraphRAG 檢索器
│   │   ├── ollama_client.py     # 本地 Ollama 非同步客戶端
│   │   └── agent.py             # GraphRAG 臨床藥師系統提示詞與雙模回答生成
│   └── static/
│       ├── index.html           # 單頁式互動 WebUI 主畫面
│       ├── styles.css           # 醫療級深色主題與響應式樣式
│       └── app.js               # 前端狀態管理、API 串接與 D3.js 力導向圖譜渲染
├── cypher/
│   ├── schema.cypher            # Neo4j 唯一性約束與索引定義
│   └── sample_queries.cypher    # 常用臨床多跳 Cypher 查詢範例集
├── data/
│   ├── tw_nhi_drugs_curated.json # 130 種台灣健保常用藥、10 酵素、343 條 DDI 核心知識庫
│   └── sample_nhi_open_data.csv  # 健保藥品 CSV 匯入範例檔
├── docs/
│   └── TUTORIAL.md              # 完整手把手教學文件（安裝、操作、外網部署、擴充）
├── tests/
│   └── test_graphrag_api.py     # Pytest 自動化整合測試套件
├── docker-compose.yml           # Neo4j 5 Community 容器編排檔 (含 APOC)
├── requirements.txt             # Python 套件相依清單
├── .env.example                 # 環境變數範本
└── README.md                    # 專案總覽說明
```

---

## 4. 三分鐘快速啟動

### 步驟 1：安裝 Python 相依套件
```powershell
cd d:\AI_drug_knowledge_graph
pip install -r requirements.txt
```

### 步驟 2：確認本地 Ollama 模型（選用，推薦開啟）
```powershell
ollama list
# 若尚無模型可下載輕量模型：
ollama pull gemma4:e4b
```

### 步驟 3：啟動 FastAPI WebUI 伺服器
```powershell
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```
啟動後開啟瀏覽器前往：
- **本機網址**：`http://127.0.0.1:8000`
- **API 互動文件 (Swagger UI)**：`http://127.0.0.1:8000/docs`

### 步驟 4：執行自動化測試驗證
```powershell
python -m pytest -v
```

---

## 5. 進階教學與部署指南

詳細之 **WebUI 四大功能分頁操作**、**Neo4j 圖譜同步**、**同區域網路 (LAN) 分享**、**跨網路 Cloudflare Tunnel 免設定部署**，以及 **如何新增自訂台灣健保藥物**，請閱讀：
👉 **[完整教學手冊 (docs/TUTORIAL.md)](docs/TUTORIAL.md)**
