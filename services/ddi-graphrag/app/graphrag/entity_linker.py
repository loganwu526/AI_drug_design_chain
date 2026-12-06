from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.database.neo4j_store import KnowledgeGraphStore

# Unambiguous colloquial Taiwan terms that map cleanly to a single drug
COLLOQUIAL_SINGLE_DRUG_ALIASES: dict[str, str] = {
    "新冠口服藥": "paxlovid",
    "covid口服藥": "paxlovid",
    "paxlovid": "paxlovid",
    "毛地黃": "digoxin",
    "保栓通": "clopidogrel",
    "百抑潰": "omeprazole",
    "耐適恩": "esomeprazole",
    "胃莫潰": "famotidine",
    "可邁丁": "warfarin",
    "立普妥": "atorvastatin",
    "冠脂妥": "rosuvastatin",
    "脈優": "amlodipine",
    "得安穩": "valsartan",
    "庫魯化": "metformin",
    "普拿疼": "acetaminophen",
    "克他服寧": "diclofenac",
    "希樂葆": "celecoxib",
    "使蒂諾斯": "zolpidem",
    "臟得樂": "amiodarone",
    "隆我心": "digoxin",
    "開羅理黴素": "clarithromycin",
    "及通安": "tramadol",
    "樂復得": "sertraline",
    "倍凝妥": "apixaban",
    "倍拉維": "paxlovid",
    "伯基": "aspirin",
    "素果": "simvastatin",
    "合必爽": "diltiazem",
    "安達通": "spironolactone",
    "捷賜瑞": "lisinopril",
    "瑪爾胰": "glimepiride",
    "普除痛": "ibuprofen",
    "速博新": "ciprofloxacin",
    "泰復肯": "fluconazole",
    "可爾奇辛": "colchicine",
    "安樂普利諾": "allopurinol",
    "拜瑞妥": "rivaroxaban",
    "普栓達": "dabigatran",
    "里先安": "edoxaban",
    "百無凝": "ticagrelor",
    "康肯": "bisoprolol",
    "達利全": "carvedilol",
    "恩特來": "propranolol",
    "心舒平": "verapamil",
    "冠達悅": "nifedipine",
    "可悅您": "losartan",
    "來適泄": "furosemide",
    "雙氫克尿噻": "hydrochlorothiazide",
    "脂必妥": "fenofibrate",
    "潔脂": "gemfibrozil",
    "佳糖維": "sitagliptin",
    "糖漸平": "linagliptin",
    "恩排糖": "empagliflozin",
    "福適佳": "dapagliflozin",
    "諾和隆": "repaglinide",
    "愛妥糖": "pioglitazone",
    "昂特欣": "levothyroxine",
    "康速龍": "prednisolone",
    "保衛康": "pantoprazole",
    "泰克胃通": "lansoprazole",
    "摩暢": "mosapride",
    "普林佩蘭": "metoclopramide",
    "秘瀉樂": "sennosides",
    "安滅菌": "amoxicillin_clavulanate",
    "日舒": "azithromycin",
    "可樂必妥": "levofloxacin",
    "撲菌特": "baktar",
    "撲菌特錠": "baktar",
    "立普能": "escitalopram",
    "千憂解": "duloxetine",
    "贊安諾": "alprazolam",
    "景安寧": "alprazolam",
    "利福全": "clonazepam",
    "思樂康": "quetiapine",
    "利瑞卡": "pregabalin",
    "萬克適": "etoricoxib",
    "活路利淨": "tamsulosin",
    "福避痛": "febuxostat",
    "善寧": "theophylline",
    "欣流": "montelukast",
    # --- v3 Taiwan NHI Brand & Colloquial Aliases (+56 drugs) ---
    "必康平": "telmisartan",
    "安博維": "irbesartan",
    "雅脈": "olmesartan",
    "悅您定": "enalapril",
    "心達舒": "ramipril",
    "雅施達": "perindopril",
    "健安心": "sacubitril_valsartan",
    "諾欣妥": "sacubitril_valsartan",
    "天諾敏": "atenolol",
    "耐比洛": "nebivolol",
    "壓平樂": "hydralazine",
    "怡妥錠": "ezetimibe",
    "力清之": "pitavastatin",
    "寬胸": "isosorbide_mononitrate",
    "普達錠": "cilostazol",
    "律博克": "propafenone",
    "康立來": "ivabradine",
    "岱蜜克龍": "gliclazide",
    "泌得贊": "glipizide",
    "高糖優適": "vildagliptin",
    "糖漸平": "linagliptin",
    "醣祿": "acarbose",
    "胰妥善": "liraglutide",
    "善纖達": "liraglutide",
    "瑞倍適": "semaglutide",
    "胰妥讚": "semaglutide",
    "福善美": "alendronate",
    "波利特": "rabeprazole",
    "pariet": "rabeprazole",
    "得喜胃通": "dexlansoprazole",
    "摩吐琳": "domperidone",
    "胃利空": "domperidone",
    "摩舒胃清": "mosapride",
    "摩暢": "mosapride",
    "保胃": "sucralfate",
    "舒克胃": "sucralfate",
    "氧化鎂": "magnesium_oxide",
    "軟便氧化鎂": "magnesium_oxide",
    "信保欣": "cephalexin",
    "喜華": "cefuroxime",
    "獨克士黴素": "doxycycline",
    "多喜黴素": "doxycycline",
    "服立治兒": "metronidazole",
    "適撲諾": "itraconazole",
    "莫納皮拉韋": "molnupiravir",
    "百憂解": "fluoxetine",
    "克憂果": "paroxetine",
    "速悅": "venlafaxine",
    "樂活憂": "mirtazapine",
    "美舒鬱": "trazodone",
    "威克倦": "bupropion",
    "安定文": "lorazepam",
    "煩寧": "diazepam",
    "宜眠安": "zopiclone",
    "理思必妥": "risperidone",
    "金普薩": "olanzapine",
    "鎮頑癲": "gabapentin",
    "能百鎮": "naproxen",
    "克多炎": "ketorolac",
    "可迅": "doxazosin",
    "波斯卡": "finasteride",
    "威而鋼": "sildenafil",
    "瑞肺得": "sildenafil",
    "犀利士": "tadalafil",
    "痛風利仙": "benzbromarone",
    "優力康": "benzbromarone",
    "驅異樂": "levocetirizine",
    "艾來": "fexofenadine",
    "滅殺除癌": "methotrexate",
    "mtx": "methotrexate",
    # --- v4 aliases ---
    "美多寧": "metoprolol",
    "博脈舒": "candesartan",
    "自保肯": "indapamide",
    "易順脈": "isosorbide_dinitrate",
    "心康": "trimetazidine",
    "喜格邁": "nicorandil",
    "肯寧": "clonidine",
    "撲甲": "methimazole",
    "止瀉寧": "loperamide",
    "解痙錠": "hyoscine_butylbromide",
    "熱復淨": "acyclovir",
    "克流感": "oseltamivir",
    "瑞發新": "rifampin",
    "療黴舒": "terbinafine",
    "癲通": "carbamazepine",
    "癲能停": "phenytoin",
    "帝拔癲": "valproic_acid",
    "理胃": "lithium",
    "柔速瑞": "amitriptyline",
    "好度": "haloperidol",
    "安立復": "aripiprazole",
    "優閒": "levetiracetam",
    "妙納": "eperisone",
    "驅特異": "cetirizine",
    "開瑞坦": "loratadine",
    "沐舒痰": "ambroxol",
    "衛喜康": "solifenacin",
    "貝泌樂": "mirabegron",
}

# Category / clinical intent terms mapped to condition keywords for safe alternative search
CONDITION_AND_INTENT_KEYWORDS: dict[str, str] = {
    "頭痛": "頭痛",
    "偏頭痛": "頭痛",
    "止痛": "止痛",
    "止痛藥": "止痛",
    "消炎止痛": "止痛",
    "消炎藥": "止痛",
    "關節痛": "關節炎",
    "關節炎": "關節炎",
    "類風濕性關節炎": "類風濕性關節炎",
    "肌肉痠痛": "肌肉痠痛",
    "腰痛": "疼痛",
    "牙痛": "疼痛",
    "發燒": "發燒",
    "退燒": "發燒",
    "胃痛": "胃潰瘍",
    "胃酸": "胃食道逆流",
    "胃食道逆流": "胃食道逆流",
    "火燒心": "胃食道逆流",
    "胃潰瘍": "胃潰瘍",
    "胃藥": "胃潰瘍",
    "制酸劑": "胃潰瘍",
    "護胃": "胃潰瘍",
    "嘔吐": "噁心嘔吐",
    "噁心": "噁心嘔吐",
    "脹氣": "消化不良",
    "消化不良": "消化不良",
    "止吐": "噁心嘔吐",
    "失眠": "失眠",
    "睡不著": "失眠",
    "痛風": "痛風",
    "高尿酸": "高尿酸血症",
    "高血壓": "高血壓",
    "血壓": "高血壓",
    "心衰竭": "心臟衰竭",
    "心臟衰竭": "心臟衰竭",
    "狹心症": "狹心症",
    "心絞痛": "狹心症",
    "降血脂": "高膽固醇",
    "膽固醇": "高膽固醇",
    "高血脂": "高膽固醇",
    "血糖": "糖尿病",
    "糖尿病": "糖尿病",
    "骨質疏鬆": "骨質疏鬆症",
    "細菌感染": "感染",
    "肺炎": "呼吸道感染",
    "泌尿道感染": "泌尿道感染",
    "新冠": "COVID-19",
    "covid": "COVID-19",
    "確診": "COVID-19",
    "憂鬱": "憂鬱症",
    "氣喘": "氣喘",
    "支氣管炎": "支氣管炎",
    "過敏": "過敏性鼻炎",
    "鼻炎": "過敏性鼻炎",
    "蕁麻疹": "慢性蕁麻疹",
    "攝護腺肥大": "良性攝護腺肥大",
    "排尿困難": "良性攝護腺肥大",
    "勃起功能障礙": "勃起功能障礙",
    "肺動脈高壓": "肺動脈高壓",
    "甲狀腺": "甲狀腺功能低下症",
    "水腫": "水腫",
    "焦慮": "焦慮症",
    "神經痛": "神經痛",
    "灰指甲": "灰指甲",
}

# Fallback group expansions ONLY when user asks purely by drug class without specific drug names
CLASS_FALLBACK_EXPANSIONS: dict[str, list[str]] = {
    "抗血小板": ["clopidogrel", "aspirin", "ticagrelor", "cilostazol"],
    "抗凝血": ["warfarin", "apixaban", "rivaroxaban", "dabigatran", "edoxaban"],
    "通血路": ["warfarin", "aspirin", "clopidogrel", "rivaroxaban", "cilostazol"],
    "降血脂藥": ["atorvastatin", "simvastatin", "rosuvastatin", "pitavastatin", "ezetimibe"],
    "statin": ["atorvastatin", "simvastatin", "rosuvastatin", "pitavastatin"],
    "nsaid": ["ibuprofen", "diclofenac", "celecoxib", "etoricoxib", "naproxen", "ketorolac"],
    "ppi": ["omeprazole", "esomeprazole", "pantoprazole", "lansoprazole", "rabeprazole", "dexlansoprazole"],
    "安眠藥": ["zolpidem", "alprazolam", "clonazepam", "lorazepam", "diazepam", "zopiclone", "trazodone"],
    "痛風藥": ["colchicine", "allopurinol", "febuxostat", "benzbromarone"],
    "抗病毒藥": ["paxlovid", "molnupiravir"],
    "促蠕動胃藥": ["domperidone", "metoclopramide", "mosapride"],
    "止吐藥": ["domperidone", "metoclopramide", "mosapride"],
    "攝護腺": ["tamsulosin", "doxazosin", "finasteride"],
    "抗黴菌": ["itraconazole", "fluconazole"],
}


@dataclass
class LinkedEntities:
    drug_ids: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    enzymes: list[str] = field(default_factory=list)


def _strip_parens(text: str) -> str:
    return re.sub(r"\s*[\(（][^\)）]*[\)）]", "", text).strip()


class TaiwanNHIEntityLinker:
    """
    Entity linker for Taiwan NHI medications across:
    - Drug IDs, Traditional Chinese generic names, English generic names
    - Taiwan brand names (商品名, e.g., 保栓通, 伯基, 立普妥, 克他服寧)
    - 10-character Taiwan NHI codes (健保代碼, e.g., AC22931100)
    - ATC codes (e.g., B01AC04)
    - Clinical symptoms/conditions & CYP450 enzymes
    """

    def __init__(self, store: KnowledgeGraphStore) -> None:
        self.store = store

    def _build_drug_alias_map(self) -> list[tuple[str, str]]:
        alias_to_id: dict[str, str] = {}

        for alias, did in COLLOQUIAL_SINGLE_DRUG_ALIASES.items():
            if did in self.store.drugs:
                alias_to_id[alias.lower()] = did

        for did, d in self.store.drugs.items():
            candidates = [
                did,
                d["name_zh"],
                _strip_parens(d["name_zh"]),
                d["name_en"],
                _strip_parens(d["name_en"]),
                d.get("atc_code", ""),
            ]
            for b in d.get("brand_names_tw", []):
                candidates.append(b)
                candidates.append(_strip_parens(b))
            for code in d.get("nhi_codes", []):
                candidates.append(code)

            for cand in candidates:
                c = cand.strip().lower()
                if len(c) >= 2:
                    alias_to_id[c] = did

        # Sort longest first so multi-word or longer Chinese names match cleanly
        return sorted(alias_to_id.items(), key=lambda x: len(x[0]), reverse=True)

    def link_query(self, text: str, extra_drug_inputs: list[str] | None = None) -> LinkedEntities:
        result = LinkedEntities()
        seen_drugs: set[str] = set()

        def add_drug(did: str) -> None:
            if did not in seen_drugs and did in self.store.drugs:
                seen_drugs.add(did)
                result.drug_ids.append(did)

        if extra_drug_inputs:
            resolved, _ = self.resolve_drug_list(extra_drug_inputs)
            for did in resolved:
                add_drug(did)

        q_lower = (text or "").lower()
        alias_pairs = self._build_drug_alias_map()

        for alias, did in alias_pairs:
            if alias.isascii() and len(alias) <= 5:
                # Word-boundary match for short ASCII tokens / ATC codes
                if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", q_lower):
                    add_drug(did)
            else:
                if alias in q_lower:
                    add_drug(did)

        # Match enzymes explicitly mentioned (e.g., CYP3A4, CYP2C19, P-gp)
        for enz_id in self.store.enzymes:
            if enz_id.lower() in q_lower:
                result.enzymes.append(enz_id)

        # Match clinical conditions / intents
        seen_conds: set[str] = set()
        for kw, canonical in CONDITION_AND_INTENT_KEYWORDS.items():
            if kw.lower() in q_lower and canonical not in seen_conds:
                seen_conds.add(canonical)
                result.conditions.append(canonical)

        # If fewer than 2 drugs matched directly, check class-level terms (e.g., "降血脂藥", "NSAID")
        for cls_kw, drug_list in CLASS_FALLBACK_EXPANSIONS.items():
            if cls_kw.lower() in q_lower:
                # Avoid flooding when user already gave specific drugs + asks "哪種胃藥安全"
                if cls_kw in {"ppi", "nsaid", "降血脂藥", "statin"} and len(result.drug_ids) >= 1 and result.conditions:
                    continue
                for did in drug_list:
                    add_drug(did)

        return result

    def resolve_drug_list(self, inputs: list[str]) -> tuple[list[str], list[str]]:
        """Resolve a list of user-supplied drug strings/IDs/NHI codes into canonical drug IDs."""
        alias_pairs = self._build_drug_alias_map()
        alias_dict = dict(alias_pairs)

        resolved: list[str] = []
        unresolved: list[str] = []
        seen: set[str] = set()

        for raw in inputs:
            item = (raw or "").strip()
            if not item:
                continue
            item_lower = item.lower()
            matched_id = alias_dict.get(item_lower)

            if not matched_id:
                for alias, did in alias_pairs:
                    if alias in item_lower or item_lower in alias:
                        matched_id = did
                        break

            if matched_id and matched_id in self.store.drugs:
                if matched_id not in seen:
                    seen.add(matched_id)
                    resolved.append(matched_id)
            else:
                unresolved.append(item)

        return resolved, unresolved
