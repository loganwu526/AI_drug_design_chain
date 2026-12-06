# `/data/refdata` 離線參考資料庫同步工具 (`refdata-sync`)

本目錄負責初始化與校驗 AI Drug Design Chain 所需的完全離線參考庫 `/data/refdata`。只有本容器（僅手動啟動 `--profile refdata`）與 DMZ `ag2-client` 可掛載 `external_net`，其餘內網 AI Worker 一律以唯讀 (`:ro`) 方式掛載 `/data/refdata` 並處於完全斷網 `internal_net`。

## 1. 目錄結構

```text
/data/refdata/
├── gencode/hgnc_ensembl_20k.parquet           # 20,000 基因 HGNC/Ensembl 對照表 (Adapter 1)
├── uniprot/
│   ├── uniprot_sprot_human.sqlite             # 人類蛋白質序列與 domain_ranges_json (Adapter 2)
│   └── human_proteome.fasta                   # UniProt FASTA 種子序列 (P01116, P23458, P00533...)
├── chembl/chembl_34_smiles.sqlite             # ChEMBL-34 種子 SMILES/InChIKey (Sotorasib 等)
├── models/cellgemma-decoders/
│   ├── tahoe/weights.json                     # CellGemma ExpressionDecoder 權重與衰減係數
│   ├── l1000/weights.json
│   ├── k562/weights.json
│   └── norman/weights.json
├── aizynth/config.yml                         # 離線 ZINC stock / USPTO policy 設定
├── ddi_kb/sources.json                        # DDI 知識庫離線來源校驗中繼資料
└── manifest.json                              # 全部檔案之 SHA-256 校驗清單
```

## 2. 使用方式

### 零外網快速種子初始化（開發 / CI / Phase 2 離線測試）

```bash
python sync.py --mode seed-minimal --target /data/refdata
```

### 校驗 `manifest.json` SHA-256 完整性

```bash
python sync.py --mode verify --target /data/refdata
```

### 完整外網同步骨架（僅於連網整備機或 Docker `refdata` profile 執行）

```bash
python sync.py --mode full-sync --target /data/refdata
# 或透過 Compose：
docker compose --profile refdata run --rm refdata-sync
```
