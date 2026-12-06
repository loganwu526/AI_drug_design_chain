from typing import Any, Literal
from pydantic import BaseModel, Field


SeverityLevel = Literal["CONTRAINDICATED", "MAJOR", "MODERATE", "MINOR"]


class GraphNode(BaseModel):
    id: str
    label: str
    node_type: Literal["Drug", "Enzyme", "Condition", "AdverseEvent", "ATCClass"]
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    id: str
    source: str
    target: str
    rel_type: str
    label: str
    severity: str | None = None
    properties: dict[str, Any] = Field(default_factory=dict)


class SubgraphResponse(BaseModel):
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)


class DrugSummary(BaseModel):
    id: str
    name_zh: str
    name_en: str
    brand_names_tw: list[str] = Field(default_factory=list)
    nhi_codes: list[str] = Field(default_factory=list)
    atc_code: str = ""
    atc_class_zh: str = ""
    category_zh: str = ""
    indications_zh: list[str] = Field(default_factory=list)
    nhi_note: str = ""
    dosage_note_zh: str = ""


class CypherQueryRecord(BaseModel):
    title: str
    cypher: str
    params: dict[str, Any] = Field(default_factory=dict)
    executed_on_neo4j: bool = False


class InteractionDetail(BaseModel):
    source_id: str
    source_name_zh: str
    source_name_en: str
    source_brands: list[str] = Field(default_factory=list)
    target_id: str
    target_name_zh: str
    target_name_en: str
    target_brands: list[str] = Field(default_factory=list)
    severity: str
    severity_zh: str
    mechanism_zh: str
    clinical_effect_zh: str
    management_zh: str
    adverse_events: list[str] = Field(default_factory=list)
    evidence_level: str = "Established"


class MechanisticPathway(BaseModel):
    modulator_id: str
    modulator_name_zh: str
    effect: str
    strength: str
    enzyme_id: str
    enzyme_name: str
    substrate_id: str
    substrate_name_zh: str
    substrate_role: str
    explanation_zh: str


class TherapeuticDuplication(BaseModel):
    atc_prefix: str
    atc_class_zh: str
    drug_ids: list[str]
    drug_names_zh: list[str]
    warning_zh: str


class SharedAdverseEventRisk(BaseModel):
    adverse_event: str
    drug_ids: list[str]
    drug_names_zh: list[str]
    warning_zh: str


class SafeAlternative(BaseModel):
    for_drug_id: str
    for_drug_name_zh: str
    alternative_id: str
    alternative_name_zh: str
    alternative_name_en: str
    brand_names_tw: list[str] = Field(default_factory=list)
    nhi_codes: list[str] = Field(default_factory=list)
    shared_indications: list[str] = Field(default_factory=list)
    reason_zh: str


class GraphRAGRetrievalResult(BaseModel):
    matched_drugs: list[DrugSummary] = Field(default_factory=list)
    matched_conditions: list[str] = Field(default_factory=list)
    matched_enzymes: list[str] = Field(default_factory=list)
    direct_interactions: list[InteractionDetail] = Field(default_factory=list)
    mechanistic_pathways: list[MechanisticPathway] = Field(default_factory=list)
    therapeutic_duplications: list[TherapeuticDuplication] = Field(default_factory=list)
    shared_adverse_events: list[SharedAdverseEventRisk] = Field(default_factory=list)
    safe_alternatives: list[SafeAlternative] = Field(default_factory=list)
    subgraph: SubgraphResponse = Field(default_factory=SubgraphResponse)
    cypher_queries: list[CypherQueryRecord] = Field(default_factory=list)
    serialized_context: str = ""


class DDICheckRequest(BaseModel):
    drugs: list[str] = Field(..., min_length=1, description="List of drug IDs, Chinese/English names, Taiwan brand names, or NHI codes")


class DDICheckResult(BaseModel):
    resolved_drugs: list[DrugSummary] = Field(default_factory=list)
    unresolved_inputs: list[str] = Field(default_factory=list)
    highest_severity: str = "NONE"
    highest_severity_zh: str = "無明顯交互作用"
    retrieval: GraphRAGRetrievalResult


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)
    active_drugs: list[str] = Field(default_factory=list, description="Optional active prescription drug IDs to include in context")
    ollama_model: str | None = None


class ChatResponse(BaseModel):
    reply: str
    generator: str
    model_used: str | None = None
    retrieval: GraphRAGRetrievalResult


class Neo4jStatus(BaseModel):
    connected: bool
    uri: str
    database: str
    driver_installed: bool
    node_count_neo4j: int | None = None
    rel_count_neo4j: int | None = None
    error: str | None = None


class Neo4jConnectRequest(BaseModel):
    uri: str
    user: str
    password: str
    database: str = "neo4j"
    auto_sync: bool = True


class OllamaStatus(BaseModel):
    connected: bool
    base_url: str
    active_model: str
    available_models: list[str] = Field(default_factory=list)
    error: str | None = None


class OllamaConfigRequest(BaseModel):
    base_url: str | None = None
    model: str | None = None


class ETLImportSummary(BaseModel):
    drugs_added: int = 0
    drugs_updated: int = 0
    interactions_added: int = 0
    conditions_added: int = 0
    synced_to_neo4j: bool = False
    warnings: list[str] = Field(default_factory=list)
    imported_drug_ids: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    graph_stats: dict[str, Any]
    neo4j: Neo4jStatus
    ollama: OllamaStatus
