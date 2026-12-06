// ============================================================================
// Taiwan NHI Drug-Drug Interaction (DDI) Knowledge Graph Schema (Neo4j 5.x)
// ============================================================================

// Uniqueness Constraints
CREATE CONSTRAINT drug_id_unique IF NOT EXISTS
FOR (d:Drug) REQUIRE d.id IS UNIQUE;

CREATE CONSTRAINT enzyme_id_unique IF NOT EXISTS
FOR (e:Enzyme) REQUIRE e.id IS UNIQUE;

CREATE CONSTRAINT condition_id_unique IF NOT EXISTS
FOR (c:Condition) REQUIRE c.id IS UNIQUE;

CREATE CONSTRAINT adverse_event_id_unique IF NOT EXISTS
FOR (a:AdverseEvent) REQUIRE a.id IS UNIQUE;

CREATE CONSTRAINT atc_class_code_unique IF NOT EXISTS
FOR (atc:ATCClass) REQUIRE atc.code IS UNIQUE;

// Lookup Indexes
CREATE INDEX drug_atc_idx IF NOT EXISTS
FOR (d:Drug) ON (d.atc_code);

CREATE INDEX drug_category_idx IF NOT EXISTS
FOR (d:Drug) ON (d.category_zh);

// Full-Text Search Index for Entity Linking (Chinese, English, Taiwan Brands, NHI Codes)
CREATE FULLTEXT INDEX drug_search_ft IF NOT EXISTS
FOR (d:Drug) ON EACH [d.name_zh, d.name_en, d.brand_names_text, d.nhi_codes_text];
