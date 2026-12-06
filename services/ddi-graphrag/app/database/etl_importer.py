from __future__ import annotations

import io
import re
from typing import Any

import pandas as pd

from app.database.neo4j_store import KnowledgeGraphStore
from app.models import ETLImportSummary


def _split_multi_value(val: Any) -> list[str]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    text = str(val).strip()
    if not text:
        return []
    parts = re.split(r"[;；、,|/]+", text)
    return [p.strip() for p in parts if p.strip()]


def _normalize_drug_id(name_en: str, nhi_code: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", (name_en or "").lower()).strip("_")
    if base:
        return base
    return re.sub(r"[^a-z0-9]+", "_", (nhi_code or "drug").lower()).strip("_")


def import_nhi_csv_bytes(
    csv_bytes: bytes,
    store: KnowledgeGraphStore,
) -> ETLImportSummary:
    """
    Parse a Taiwan NHI / TFDA Open Data CSV file and merge drugs, indications,
    and inferred interaction links into the live Knowledge Graph Store (and Neo4j if connected).
    """
    summary = ETLImportSummary()
    try:
        text = csv_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = csv_bytes.decode("cp950", errors="replace")

    df = pd.read_csv(io.StringIO(text), dtype=str).fillna("")
    if df.empty:
        summary.warnings.append("匯入的 CSV 檔案沒有資料列。")
        return summary

    # Build normalized column lookup
    col_map: dict[str, str] = {}
    for col in df.columns:
        c = col.strip()
        col_map[c.lower()] = col

    def get_col(row: pd.Series, *candidates: str) -> str:
        for cand in candidates:
            if cand.lower() in col_map:
                return str(row[col_map[cand.lower()]]).strip()
        return ""

    # Pre-index existing drug names for parsing interaction text hints
    existing_lookup: dict[str, str] = {}
    for did, d in store.drugs.items():
        existing_lookup[did.lower()] = did
        existing_lookup[d["name_en"].lower()] = did
        existing_lookup[d["name_zh"].lower()] = did
        for b in d.get("brand_names_tw", []):
            existing_lookup[b.lower()] = did

    parsed_rows: list[tuple[str, str]] = []
    for idx, row in df.iterrows():
        nhi_code = get_col(row, "健保代碼", "nhi_code", "藥品代碼")
        zh_raw = get_col(row, "中文品名", "name_zh", "中文藥名")
        en_brand = get_col(row, "英文品名", "brand_en")
        ingredient = get_col(row, "主成分", "ingredient", "name_en", "英文成分名")
        atc_code = get_col(row, "ATC_CODE", "atc_code", "atc")
        category = get_col(row, "藥理分類", "category_zh", "atc_class_zh")
        indications_raw = get_col(row, "適應症", "indications", "indications_zh")
        warning_text = get_col(row, "交互作用警語", "interactions", "warning")

        if not (ingredient or zh_raw or nhi_code):
            summary.warnings.append(f"第 {idx + 2} 列缺少藥品名稱與代碼，已略過。")
            continue

        zh_parts = _split_multi_value(zh_raw)
        name_zh = zh_parts[0] if zh_parts else (ingredient or nhi_code)
        brands = zh_parts[1:] + ([en_brand] if en_brand else [])
        name_en = ingredient or en_brand or name_zh
        did = _normalize_drug_id(name_en, nhi_code)

        # Merge with existing drug if ID already exists
        if did in store.drugs:
            existing = dict(store.drugs[did])
            if nhi_code and nhi_code not in existing["nhi_codes"]:
                existing["nhi_codes"] = existing["nhi_codes"] + [nhi_code]
            for b in brands:
                if b and b not in existing["brand_names_tw"]:
                    existing["brand_names_tw"] = existing["brand_names_tw"] + [b]
            for ind in _split_multi_value(indications_raw):
                if ind not in existing["indications_zh"]:
                    existing["indications_zh"] = existing["indications_zh"] + [ind]
            store.upsert_drug_record(existing)
            summary.drugs_updated += 1
        else:
            indications = _split_multi_value(indications_raw)
            summary.conditions_added += len(indications)
            drug_record = {
                "id": did,
                "name_zh": name_zh,
                "name_en": name_en,
                "brand_names_tw": brands,
                "nhi_codes": [nhi_code] if nhi_code else [],
                "atc_code": atc_code,
                "atc_class_zh": category,
                "category_zh": category or "健保匯入用藥",
                "indications_zh": indications,
                "nhi_note": f"由健保開放資料 CSV 匯入 (健保代碼: {nhi_code or 'N/A'})。{warning_text}".strip(),
                "dosage_note_zh": "請依台灣健保給付規範與藥品仿單處方劑量使用。",
                "metabolized_by": [],
                "modulates": [],
            }
            store.upsert_drug_record(drug_record)
            summary.drugs_added += 1

        summary.imported_drug_ids.append(did)
        existing_lookup[did] = did
        existing_lookup[name_en.lower()] = did
        existing_lookup[name_zh.lower()] = did
        parsed_rows.append((did, warning_text))

    # Parse interaction hints in warning_text against known drugs
    for did, warning_text in parsed_rows:
        if not warning_text:
            continue
        w_lower = warning_text.lower()
        sev = "MODERATE"
        if any(k in warning_text for k in ["禁忌", "禁止", "不可併用"]):
            sev = "CONTRAINDICATED"
        elif any(k in warning_text for k in ["嚴重", "顯著增加", "大幅增加", "避免併用"]):
            sev = "MAJOR"

        matched_targets: set[str] = set()
        for token, target_id in existing_lookup.items():
            if target_id == did or len(token) < 3:
                continue
            if token in w_lower:
                matched_targets.add(target_id)

        for target_id in matched_targets:
            added = store.upsert_interaction_record(
                {
                    "source": did,
                    "target": target_id,
                    "severity": sev,
                    "mechanism_zh": "依健保/TFDA 匯入資料交互作用警語建立關聯。",
                    "clinical_effect_zh": warning_text,
                    "management_zh": "請參閱匯入藥品仿單與交互作用警語並評估替代用藥或加強監測。",
                    "adverse_events": ["出血風險"] if "出血" in warning_text else (["急性腎損傷"] if "腎" in warning_text else []),
                    "evidence_level": "Imported-NHI",
                }
            )
            if added:
                summary.interactions_added += 1

    if store.neo4j_connected:
        try:
            store.sync_to_neo4j()
            summary.synced_to_neo4j = True
        except Exception as exc:
            summary.warnings.append(f"Neo4j 同步失敗：{exc}")

    return summary
