// ============================================================================
// Sample GraphRAG Cypher Queries for Taiwan NHI Drug-Drug Interaction KG
// ============================================================================

// 1. Direct Drug-Drug Interactions (1-Hop) for a patient's active regimen
MATCH (d1:Drug)-[r:INTERACTS_WITH]-(d2:Drug)
WHERE d1.id IN ['warfarin', 'aspirin', 'clopidogrel', 'omeprazole']
  AND d2.id IN ['warfarin', 'aspirin', 'clopidogrel', 'omeprazole']
  AND d1.id < d2.id
RETURN d1.name_zh AS drug_a, d2.name_zh AS drug_b,
       r.severity AS severity, r.severity_zh AS severity_zh,
       r.mechanism_zh AS mechanism, r.clinical_effect_zh AS clinical_effect,
       r.management_zh AS management
ORDER BY CASE r.severity
  WHEN 'CONTRAINDICATED' THEN 1
  WHEN 'MAJOR' THEN 2
  WHEN 'MODERATE' THEN 3
  ELSE 4
END;

// 2. Mechanistic 2-Hop CYP450 / Transporter Metabolic Pathway Discovery
MATCH (inhibitor:Drug)-[m:MODULATES]->(e:Enzyme)<-[s:METABOLIZED_BY]-(substrate:Drug)
WHERE inhibitor.id IN ['clarithromycin', 'simvastatin']
  AND substrate.id IN ['clarithromycin', 'simvastatin']
  AND inhibitor.id <> substrate.id
RETURN inhibitor.name_zh AS modulator_drug,
       m.effect AS modulation_effect,
       m.strength AS strength,
       e.name AS enzyme,
       substrate.name_zh AS affected_substrate,
       s.role AS substrate_role;

// 3. Shared Adverse Event Risk Aggregation (e.g., GI Bleeding or Hyperkalemia)
MATCH (d:Drug)-[:CAUSES_RISK]->(ae:AdverseEvent)
WHERE d.id IN ['warfarin', 'aspirin', 'diclofenac', 'valsartan', 'spironolactone']
WITH ae, collect(DISTINCT d.name_zh) AS drugs
WHERE size(drugs) >= 2
RETURN ae.name_zh AS shared_adverse_event, drugs AS contributing_drugs;

// 4. Graph-Verified Safe Alternative Search (e.g., Gastric protection for Clopidogrel)
MATCH (target:Drug {id: 'omeprazole'})-[:TREATS]->(cond:Condition)<-[:TREATS]-(alt:Drug)
WHERE alt.id <> target.id
  AND NOT EXISTS {
    MATCH (alt)-[r:INTERACTS_WITH]-(regimen:Drug)
    WHERE regimen.id = 'clopidogrel'
      AND r.severity IN ['CONTRAINDICATED', 'MAJOR']
  }
RETURN alt.id AS alternative_id, alt.name_zh AS alternative_zh,
       alt.brand_names_tw AS taiwan_brands, alt.nhi_codes AS nhi_codes,
       collect(DISTINCT cond.name_zh) AS shared_indications;

// 5. Full-Text Search by Taiwan Brand Name or NHI Code (健保代碼)
CALL db.index.fulltext.queryNodes('drug_search_ft', '保栓通 OR AC22931100')
YIELD node, score
RETURN node.id, node.name_zh, node.name_en, node.brand_names_tw, node.nhi_codes, score
LIMIT 10;
