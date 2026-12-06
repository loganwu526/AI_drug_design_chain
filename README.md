# AI Drug Design Chain (`Gene-to-Lead-to-Clinic`)

整合 **AlphaGenome2 + CellGemma**（基因體調控與單細胞逆轉）、**AI Docking Studio + Uni-Dock + Boltz-2**（結構模擬與共折疊重評分）、**ADMET-AI 2.0 + TxGemma + AiZynthFinder**（毒理紅線與逆合成）以及 **台灣健保 DDI GraphRAG**（無狀態雙向 2-Hop 臨床併用藥交互作用篩檢）之端到端藥物設計管線 Monorepo。

## 目錄結構

- `services/ag2-client/`：雙網卡 DMZ 對外代理（`:8090`），嚴格阻斷任何 `smiles` / `pdb_content` / `sdf` / `mol_block` 外傳（HTTP 403）。
- `services/alphagenome2-api/`：基因體調控與靶點評估服務（`:8000`，純內網）。
- `services/docking-studio/`：結構分子對接與 8 大計算模組（`:8088`，純內網）。
- `services/ddi-graphrag/`：台灣健保知識圖譜與無狀態 `POST /api/ddi/virtual-screen` 端點（`:8000`，純內網）。
- `workers/`：5 個獨立隔離模型推論微服務（`cellgemma-vllm`, `boltz2-worker`, `unidock-worker`, `admet-txgemma-worker`, `aizynth-worker`）。
- `libs/schemas/` & `libs/adapters/`：共用 Pydantic v2 契約與 5 條跨模態資料轉換器。
- `orchestrator/`：8 階段 Gene-to-Lead-to-Clinic DAG 狀態機（HITL 閘門）、DuckDB + Parquet 分析湖與 FastAPI `:8010`。
- `gateway/` & `frontend/` & `mcp/`：Traefik v3 SSO Gateway、React 設計鏈總控台與 Tri-MCP 2.0 工具層。
- `deploy/`：零信任雙網路（`external_net` / `internal_net`）Docker Compose 與 `phase1-mock` / `spark` / `rtx16g` 硬體設定檔。

## 快速啟動與測試

### 本機單機測試（Phase 1 In-Process）

```bash
python -m pytest -v
```

### 啟動 Orchestrator API（`:8010`）

```bash
uvicorn orchestrator.api.main:app --host 127.0.0.1 --port 8010
```

### Docker Compose（Phase 1 Zero-GPU Mock）

```bash
docker compose -f deploy/docker-compose.yml -f deploy/compose.phase1-mock.yml up --build
```

## License & Commercial Partnership

This project is **not open-source**. Copyright (c) 2026 Shang-Yu Wu. All Rights Reserved.

* **Evaluation Use:** You are welcome to inspect and run this code internally for non-commercial testing and technical evaluation (see the `LICENSE` file for full terms).
* **Commercial Use:** Any production deployment, commercial integration, or redistribution requires a prior written commercial license. If you are interested in commercial licensing, custom integration, or technical partnership, please reach out via GitHub Issues or the contact information on my GitHub profile.
* **Contributions:** To keep intellectual property ownership clean during the early commercial partnership stage, this repository currently welcomes bug reports and suggestions via Issues, while external Pull Requests are closed.
