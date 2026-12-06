# CellGemma (`google/cellgemma-e4b`) 獨立 GPU 推論 Worker

由於 `google/cellgemma-e4b`（基於 Gemma 4 E4B，8B 總參數 / 4.5B 活躍參數）進行 `bfloat16` 推論約需 **18 GB VRAM**，無法直接執行於無 GPU 的 Render Free 方案。本目錄提供獨立的 FastAPI GPU Worker，可部署至任何單張 GPU 環境並與主站對接。

## 1. 本地 GPU 工作站（RTX 4090 / L4 / A10G / A100）啟動

```bash
cd deploy/cellgemma_worker
pip install -r requirements-gpu.txt

# 選填：設定連線驗證 Token
export CELLGEMMA_API_TOKEN="your-secret-token"
export CELLGEMMA_EAGER_LOAD=1

uvicorn server:app --host 0.0.0.0 --port 8080
```

或使用 Docker（需安裝 NVIDIA Container Toolkit）：

```bash
docker build -f Dockerfile.gpu -t cellgemma-worker .
docker run --gpus all -p 8080:8080 -e CELLGEMMA_API_TOKEN="your-secret-token" cellgemma-worker
```

## 2. 與 AlphaGenome 2 Studio 連線

- **雲端託管版（Render / Railway）**：將 GPU Worker 透過 HTTPS 反向代理（如 Cloudflare Tunnel、Modal、RunPod、HF Endpoint）公開，並在 Render 環境變數設定 `CELLGEMMA_ENDPOINT_URL` 與 `CELLGEMMA_ENDPOINT_TOKEN`，或直接由研究員在前端右上角 **「設定 → Session BYOK → CellGemma Endpoint URL」** 填入該 HTTPS 網址。
- **本機開發模式**：可直接填入 `http://127.0.0.1:8080`（生產環境基於 SSRF 防護僅允許公網 HTTPS）。
