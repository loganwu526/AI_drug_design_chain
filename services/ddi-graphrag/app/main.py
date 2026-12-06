from __future__ import annotations

import logging
import socket
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import CYPHER_DIR, settings
from app.database.etl_importer import import_nhi_csv_bytes
from app.database.neo4j_store import SEVERITY_RANK, SEVERITY_ZH_MAP, kg_store
from app.graphrag.agent import DrugGraphRAGAgent
from app.graphrag.entity_linker import LinkedEntities
from app.routers.virtual_ddi import router as virtual_ddi_router
from app.models import (
    ChatRequest,
    ChatResponse,
    DDICheckRequest,
    DDICheckResult,
    DrugSummary,
    ETLImportSummary,
    HealthResponse,
    Neo4jConnectRequest,
    Neo4jStatus,
    OllamaConfigRequest,
    OllamaStatus,
    SubgraphResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
agent = DrugGraphRAGAgent(kg_store)


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("Initializing Taiwan NHI DDI Knowledge Graph & GraphRAG Agent...")
    status = kg_store.connect_neo4j(auto_sync=True)
    if status.connected:
        logger.info("Connected and synced to Neo4j at %s", status.uri)
    else:
        logger.info(
            "Neo4j not reachable at %s (%s). Running seamlessly with synchronized local graph mirror.",
            status.uri,
            status.error,
        )
    yield


app = FastAPI(
    title="台灣健保常見藥物交互作用知識圖譜與 GraphRAG AI 藥師系統",
    description="Taiwan NHI Common Drugs Knowledge Graph (Neo4j + GraphRAG + Local Ollama) & Clinical Pharmacist Chatbot",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.include_router(virtual_ddi_router)


@app.get("/", include_in_schema=False)
async def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/network-info")
async def get_network_info():
    lan_ip = "127.0.0.1"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            lan_ip = s.getsockname()[0]
    except Exception:
        pass
    port = settings.app_port
    return {
        "lan_ip": lan_ip,
        "port": port,
        "local_url": f"http://127.0.0.1:{port}",
        "share_url": f"http://{lan_ip}:{port}",
    }


@app.get("/api/health", response_model=HealthResponse)
async def get_health():
    neo4j_status = kg_store.get_neo4j_status()
    ollama_status = await agent.ollama.get_status()
    return HealthResponse(
        status="ok",
        graph_stats=kg_store.get_stats(),
        neo4j=neo4j_status,
        ollama=ollama_status,
    )


@app.get("/api/drugs", response_model=list[DrugSummary])
async def list_drugs(
    q: str | None = Query(default=None, description="Search by 中文名, 英文名, 台灣商品名, 健保代碼, ATC"),
    category: str | None = Query(default=None, description="Filter by category"),
):
    return kg_store.list_drugs(query=q, category=category)


@app.get("/api/graph", response_model=SubgraphResponse)
async def get_graph(
    include_types: str | None = Query(
        default="Drug,Enzyme,AdverseEvent",
        description="Comma-separated node types: Drug,Enzyme,AdverseEvent,Condition,ATCClass",
    ),
    severity: str | None = Query(default=None, description="CONTRAINDICATED, MAJOR, MODERATE, MINOR, or ALL"),
    search: str | None = Query(default=None, description="Keyword to focus drug subgraph"),
):
    types_list = [t.strip() for t in include_types.split(",") if t.strip()] if include_types else None
    return kg_store.get_full_graph(
        include_types=types_list,
        severity_filter=severity,
        search=search,
    )


@app.get("/api/drugs/{drug_id}/subgraph", response_model=SubgraphResponse)
async def get_drug_subgraph(
    drug_id: str,
    hops: int = Query(default=1, ge=1, le=2),
):
    if drug_id.lower() not in kg_store.drugs:
        raise HTTPException(status_code=404, detail=f"找不到藥品 ID: {drug_id}")
    return kg_store.get_drug_neighborhood(drug_id, hops=hops)


@app.post("/api/ddi/check", response_model=DDICheckResult)
async def check_ddi(req: DDICheckRequest):
    resolved_ids, unresolved = agent.entity_linker.resolve_drug_list(req.drugs)
    resolved_drugs = [
        summary
        for did in resolved_ids
        if (summary := kg_store.get_drug(did)) is not None
    ]

    linked = LinkedEntities(drug_ids=resolved_ids)
    retrieval = agent.retriever.retrieve(
        linked,
        single_drug_expand=(len(resolved_ids) == 1),
    )

    highest_sev = "NONE"
    if retrieval.direct_interactions:
        best = min(
            retrieval.direct_interactions,
            key=lambda x: SEVERITY_RANK.get(x.severity, 99),
        )
        highest_sev = best.severity

    return DDICheckResult(
        resolved_drugs=resolved_drugs,
        unresolved_inputs=unresolved,
        highest_severity=highest_sev,
        highest_severity_zh=SEVERITY_ZH_MAP.get(highest_sev, "無明顯交互作用"),
        retrieval=retrieval,
    )


@app.post("/api/chat", response_model=ChatResponse)
async def chat_with_graphrag_agent(req: ChatRequest):
    return await agent.answer(req)


@app.post("/api/neo4j/connect", response_model=Neo4jStatus)
async def connect_neo4j(req: Neo4jConnectRequest):
    return kg_store.connect_neo4j(
        uri=req.uri,
        user=req.user,
        password=req.password,
        database=req.database,
        auto_sync=req.auto_sync,
    )


@app.post("/api/neo4j/sync")
async def sync_neo4j():
    if not kg_store.neo4j_connected:
        status = kg_store.connect_neo4j(auto_sync=True)
        if not status.connected:
            raise HTTPException(
                status_code=503,
                detail=f"無法連線至 Neo4j ({status.uri}): {status.error}",
            )
        return {"synced": True, "neo4j": status}
    result = kg_store.sync_to_neo4j()
    return {**result, "neo4j": kg_store.get_neo4j_status()}


@app.get("/api/neo4j/schema")
async def get_neo4j_schema():
    schema_path = CYPHER_DIR / "schema.cypher"
    queries_path = CYPHER_DIR / "sample_queries.cypher"
    return {
        "schema_cypher": schema_path.read_text(encoding="utf-8") if schema_path.exists() else "",
        "sample_queries_cypher": queries_path.read_text(encoding="utf-8") if queries_path.exists() else "",
        "docker_command": "docker compose up -d",
    }


@app.post("/api/ollama/config", response_model=OllamaStatus)
async def configure_ollama(req: OllamaConfigRequest):
    agent.ollama.configure(base_url=req.base_url, model=req.model)
    return await agent.ollama.get_status()


@app.post("/api/graph/reload")
async def reload_curated_graph():
    kg_store.load_curated_dataset(settings.curated_dataset_path)
    synced = False
    if kg_store.neo4j_connected:
        kg_store.sync_to_neo4j()
        synced = True
    return {"reloaded": True, "synced_to_neo4j": synced, "graph_stats": kg_store.get_stats()}


@app.post("/api/etl/import-csv", response_model=ETLImportSummary)
async def import_csv_data(
    file: UploadFile | None = File(default=None),
    use_sample: bool = Query(default=False),
):
    if file is not None:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="上傳的 CSV 檔案為空。")
        return import_nhi_csv_bytes(raw_bytes, kg_store)

    if use_sample:
        sample_path = settings.sample_csv_path
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail="找不到範例健保 CSV 檔案。")
        return import_nhi_csv_bytes(sample_path.read_bytes(), kg_store)

    raise HTTPException(status_code=400, detail="請上傳 CSV 檔案或指定 use_sample=true。")
