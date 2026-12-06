/* ============================================================================
 * Taiwan NHI Drug-Drug Interaction KG & GraphRAG Chatbot Frontend
 * Includes vis-network integration + built-in offline interactive Canvas engine
 * ============================================================================ */

const state = {
  allDrugs: [],
  selectedCheckerDrugs: [],
  chatHistory: [],
  viewMode: "full", // "full" | "subgraph"
  lastSubgraph: null,
  severityFilter: "ALL",
  graphSearch: "",
  includeTypes: ["Drug", "Enzyme", "AdverseEvent"],
  currentGraphData: { nodes: [], edges: [] },
  renderer: null,
  lastCheckerReportText: "",
  catalogSearch: "",
  catalogCategory: "",
};

const NODE_COLORS = {
  Drug: { bg: "#2563eb", border: "#1e40af", font: "#ffffff" },
  Enzyme: { bg: "#7c3aed", border: "#5b21b6", font: "#ffffff" },
  AdverseEvent: { bg: "#e11d48", border: "#9f1239", font: "#ffffff" },
  Condition: { bg: "#059669", border: "#065f46", font: "#ffffff" },
  ATCClass: { bg: "#d97706", border: "#92400e", font: "#ffffff" },
};

const EDGE_COLORS = {
  CONTRAINDICATED: "#dc2626",
  MAJOR: "#ea580c",
  MODERATE: "#d97706",
  MINOR: "#64748b",
  MODULATES: "#7c3aed",
  METABOLIZED_BY: "#4f46e5",
  CAUSES_RISK: "#f43f5e",
  TREATS: "#10b981",
  BELONGS_TO_CLASS: "#f59e0b",
};

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderSimpleMarkdown(mdText) {
  const escaped = escapeHtml(mdText || "");
  const lines = escaped.split(/\r?\n/);
  const html = [];
  let inList = false;

  const formatInline = (s) =>
    s
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      if (inList) {
        html.push("</ul>");
        inList = false;
      }
      continue;
    }
    if (line.startsWith("### ")) {
      if (inList) { html.push("</ul>"); inList = false; }
      html.push(`<h3>${formatInline(line.slice(4))}</h3>`);
    } else if (line.startsWith("## ")) {
      if (inList) { html.push("</ul>"); inList = false; }
      html.push(`<h3>${formatInline(line.slice(3))}</h3>`);
    } else if (line.startsWith("&gt; ")) {
      if (inList) { html.push("</ul>"); inList = false; }
      html.push(`<blockquote>${formatInline(line.slice(5))}</blockquote>`);
    } else if (line === "---") {
      if (inList) { html.push("</ul>"); inList = false; }
      html.push("<hr />");
    } else if (/^[-*]\s+/.test(line) || /^\d+\.\s+/.test(line)) {
      if (!inList) {
        html.push("<ul>");
        inList = true;
      }
      const itemText = line.replace(/^[-*]\s+/, "").replace(/^\d+\.\s+/, "");
      html.push(`<li>${formatInline(itemText)}</li>`);
    } else {
      if (inList) { html.push("</ul>"); inList = false; }
      html.push(`<p>${formatInline(line)}</p>`);
    }
  }
  if (inList) html.push("</ul>");
  return html.join("\n");
}

/* ============================================================================
 * Built-in Interactive HTML5 Canvas Force-Directed Fallback Renderer
 * Runs seamlessly even when CDN scripts cannot load (offline/air-gapped mode).
 * ============================================================================ */
class LocalForceGraphCanvas {
  constructor(container, onSelect) {
    this.container = container;
    this.onSelect = onSelect;
    this.canvas = document.createElement("canvas");
    this.ctx = this.canvas.getContext("2d");
    this.container.innerHTML = "";
    this.container.appendChild(this.canvas);

    this.nodes = [];
    this.edges = [];
    this.nodeMap = new Map();
    this.scale = 1;
    this.offsetX = 0;
    this.offsetY = 0;
    this.draggingNode = null;
    this.panning = false;
    this.lastPointer = { x: 0, y: 0 };
    this.hoveredNode = null;

    this._bindEvents();
    this.resize();
    window.addEventListener("resize", () => this.resize());
  }

  resize() {
    const rect = this.container.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.width = Math.max(rect.width, 300);
    this.height = Math.max(rect.height, 240);
    this.canvas.width = this.width * dpr;
    this.canvas.height = this.height * dpr;
    this.canvas.style.width = `${this.width}px`;
    this.canvas.style.height = `${this.height}px`;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.draw();
  }

  setData(graphData) {
    const nCount = graphData.nodes.length || 1;
    const radius = Math.min(this.width, this.height) * 0.36;
    this.nodes = graphData.nodes.map((n, idx) => {
      const angle = (2 * Math.PI * idx) / nCount;
      const jitter = n.node_type === "Drug" ? 0.78 : 1.05;
      return {
        ...n,
        x: this.width / 2 + Math.cos(angle) * radius * jitter,
        y: this.height / 2 + Math.sin(angle) * radius * jitter,
        vx: 0,
        vy: 0,
        r: n.node_type === "Drug" ? 18 : 13,
      };
    });
    this.nodeMap = new Map(this.nodes.map((n) => [n.id, n]));
    this.edges = graphData.edges
      .filter((e) => this.nodeMap.has(e.source) && this.nodeMap.has(e.target))
      .map((e) => ({ ...e }));

    this._runLayout(95);
    this.fit();
  }

  _runLayout(iterations) {
    const kRepel = 2800;
    const kSpring = 0.045;
    const restLen = 110;
    const cx = this.width / 2;
    const cy = this.height / 2;

    for (let it = 0; it < iterations; it++) {
      for (let i = 0; i < this.nodes.length; i++) {
        const a = this.nodes[i];
        a.vx *= 0.65;
        a.vy *= 0.65;
        // Center gravity
        a.vx += (cx - a.x) * 0.012;
        a.vy += (cy - a.y) * 0.012;

        for (let j = i + 1; j < this.nodes.length; j++) {
          const b = this.nodes[j];
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const distSq = Math.max(dx * dx + dy * dy, 64);
          const force = kRepel / distSq;
          const dist = Math.sqrt(distSq);
          const fx = (dx / dist) * force;
          const fy = (dy / dist) * force;
          a.vx += fx;
          a.vy += fy;
          b.vx -= fx;
          b.vy -= fy;
        }
      }

      for (const e of this.edges) {
        const s = this.nodeMap.get(e.source);
        const t = this.nodeMap.get(e.target);
        if (!s || !t) continue;
        const dx = t.x - s.x;
        const dy = t.y - s.y;
        const dist = Math.max(Math.sqrt(dx * dx + dy * dy), 1);
        const f = (dist - restLen) * kSpring;
        const fx = (dx / dist) * f;
        const fy = (dy / dist) * f;
        s.vx += fx;
        s.vy += fy;
        t.vx -= fx;
        t.vy -= fy;
      }

      for (const n of this.nodes) {
        n.x += Math.max(-18, Math.min(18, n.vx));
        n.y += Math.max(-18, Math.min(18, n.vy));
      }
    }
  }

  fit() {
    if (!this.nodes.length) {
      this.scale = 1;
      this.offsetX = 0;
      this.offsetY = 0;
      this.draw();
      return;
    }
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const n of this.nodes) {
      minX = Math.min(minX, n.x - 40);
      maxX = Math.max(maxX, n.x + 40);
      minY = Math.min(minY, n.y - 40);
      maxY = Math.max(maxY, n.y + 40);
    }
    const gw = Math.max(maxX - minX, 120);
    const gh = Math.max(maxY - minY, 120);
    this.scale = Math.min(1.4, Math.min((this.width - 40) / gw, (this.height - 40) / gh));
    const gcx = (minX + maxX) / 2;
    const gcy = (minY + maxY) / 2;
    this.offsetX = this.width / 2 - gcx * this.scale;
    this.offsetY = this.height / 2 - gcy * this.scale;
    this.draw();
  }

  _toWorld(px, py) {
    return {
      x: (px - this.offsetX) / this.scale,
      y: (py - this.offsetY) / this.scale,
    };
  }

  _findNodeAt(wx, wy) {
    for (let i = this.nodes.length - 1; i >= 0; i--) {
      const n = this.nodes[i];
      const dx = wx - n.x;
      const dy = wy - n.y;
      if (dx * dx + dy * dy <= (n.r + 4) * (n.r + 4)) return n;
    }
    return null;
  }

  _findEdgeAt(wx, wy) {
    for (const e of this.edges) {
      const s = this.nodeMap.get(e.source);
      const t = this.nodeMap.get(e.target);
      if (!s || !t) continue;
      const lenSq = (t.x - s.x) ** 2 + (t.y - s.y) ** 2;
      if (lenSq === 0) continue;
      let proj = ((wx - s.x) * (t.x - s.x) + (wy - s.y) * (t.y - s.y)) / lenSq;
      proj = Math.max(0, Math.min(1, proj));
      const px = s.x + proj * (t.x - s.x);
      const py = s.y + proj * (t.y - s.y);
      const dist = Math.hypot(wx - px, wy - py);
      if (dist <= 7 / this.scale) return e;
    }
    return null;
  }

  _bindEvents() {
    this.canvas.addEventListener("mousedown", (ev) => {
      const rect = this.canvas.getBoundingClientRect();
      const px = ev.clientX - rect.left;
      const py = ev.clientY - rect.top;
      this.lastPointer = { x: px, y: py };
      const world = this._toWorld(px, py);
      const node = this._findNodeAt(world.x, world.y);
      if (node) {
        this.draggingNode = node;
        this.onSelect({ type: "node", item: node });
      } else {
        const edge = this._findEdgeAt(world.x, world.y);
        if (edge) {
          this.onSelect({ type: "edge", item: edge });
        } else {
          this.panning = true;
        }
      }
    });

    window.addEventListener("mousemove", (ev) => {
      if (!this.draggingNode && !this.panning) return;
      const rect = this.canvas.getBoundingClientRect();
      const px = ev.clientX - rect.left;
      const py = ev.clientY - rect.top;
      if (this.draggingNode) {
        const w = this._toWorld(px, py);
        this.draggingNode.x = w.x;
        this.draggingNode.y = w.y;
        this.draw();
      } else if (this.panning) {
        this.offsetX += px - this.lastPointer.x;
        this.offsetY += py - this.lastPointer.y;
        this.lastPointer = { x: px, y: py };
        this.draw();
      }
    });

    window.addEventListener("mouseup", () => {
      this.draggingNode = null;
      this.panning = false;
    });

    this.canvas.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      const rect = this.canvas.getBoundingClientRect();
      const px = ev.clientX - rect.left;
      const py = ev.clientY - rect.top;
      const factor = ev.deltaY < 0 ? 1.12 : 0.89;
      const nextScale = Math.max(0.25, Math.min(3.0, this.scale * factor));
      this.offsetX = px - ((px - this.offsetX) / this.scale) * nextScale;
      this.offsetY = py - ((py - this.offsetY) / this.scale) * nextScale;
      this.scale = nextScale;
      this.draw();
    }, { passive: false });
  }

  draw() {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.width, this.height);
    ctx.save();
    ctx.translate(this.offsetX, this.offsetY);
    ctx.scale(this.scale, this.scale);

    // Edges
    for (const e of this.edges) {
      const s = this.nodeMap.get(e.source);
      const t = this.nodeMap.get(e.target);
      if (!s || !t) continue;

      const color = e.severity
        ? EDGE_COLORS[e.severity] || "#64748b"
        : EDGE_COLORS[e.rel_type] || "#94a3b8";

      ctx.beginPath();
      ctx.strokeStyle = color;
      ctx.lineWidth = e.severity === "CONTRAINDICATED" ? 3 : e.severity === "MAJOR" ? 2.2 : 1.4;
      if (e.severity === "CONTRAINDICATED" || e.rel_type === "METABOLIZED_BY") {
        ctx.setLineDash([5, 4]);
      } else {
        ctx.setLineDash([]);
      }
      ctx.moveTo(s.x, s.y);
      ctx.lineTo(t.x, t.y);
      ctx.stroke();

      // Label on high-severity edges or small graphs
      if (this.edges.length <= 28 || e.severity === "CONTRAINDICATED") {
        ctx.setLineDash([]);
        ctx.fillStyle = color;
        ctx.font = "600 9.5px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(e.label, (s.x + t.x) / 2, (s.y + t.y) / 2 - 4);
      }
    }

    ctx.setLineDash([]);

    // Nodes
    for (const n of this.nodes) {
      const palette = NODE_COLORS[n.node_type] || NODE_COLORS.Drug;
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
      ctx.fillStyle = palette.bg;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = palette.border;
      ctx.stroke();

      const shortTitle = (n.label || n.id).split("\n")[0];
      ctx.fillStyle = "#0f172a";
      ctx.font = "600 11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(shortTitle, n.x, n.y + n.r + 13);
    }

    ctx.restore();
  }
}

/* ============================================================================
 * Graph Visualization Controller (vis-network primary, Canvas fallback)
 * ============================================================================ */
function initGraphRenderer() {
  const container = document.getElementById("graphCanvas");
  const badge = document.getElementById("rendererBadge");

  if (typeof window.vis !== "undefined" && window.vis.Network) {
    badge.textContent = "圖譜渲染器: vis-network (即時物理力導向圖譜)";
    const nodesDS = new window.vis.DataSet([]);
    const edgesDS = new window.vis.DataSet([]);
    const network = new window.vis.Network(
      container,
      { nodes: nodesDS, edges: edgesDS },
      {
        physics: {
          stabilization: { iterations: 120 },
          barnesHut: { gravitationalConstant: -3600, springLength: 145, damping: 0.2 },
        },
        interaction: { hover: true, tooltipDelay: 120, navigationButtons: false },
        nodes: {
          shape: "dot",
          borderWidth: 2,
          font: { size: 12, color: "#0f172a", face: "Noto Sans TC, Microsoft JhengHei, sans-serif" },
        },
        edges: {
          smooth: { type: "dynamic" },
          font: { size: 10, align: "middle", background: "rgba(255,255,255,0.85)" },
        },
      }
    );

    network.on("click", (params) => {
      if (params.nodes.length > 0) {
        const node = state.currentGraphData.nodes.find((n) => n.id === params.nodes[0]);
        if (node) inspectSelection({ type: "node", item: node });
      } else if (params.edges.length > 0) {
        const edge = state.currentGraphData.edges.find((e) => e.id === params.edges[0]);
        if (edge) inspectSelection({ type: "edge", item: edge });
      }
    });

    state.renderer = {
      setData(graphData) {
        state.currentGraphData = graphData;
        nodesDS.clear();
        edgesDS.clear();
        nodesDS.add(
          graphData.nodes.map((n) => {
            const p = NODE_COLORS[n.node_type] || NODE_COLORS.Drug;
            const shortLabel = (n.label || n.id).split("\n")[0];
            return {
              id: n.id,
              label: shortLabel,
              size: n.node_type === "Drug" ? 18 : n.node_type === "Enzyme" ? 15 : 12,
              color: { background: p.bg, border: p.border, highlight: { background: "#0ea5e9", border: "#0369a1" } },
              shape: n.node_type === "Enzyme" ? "diamond" : n.node_type === "AdverseEvent" ? "triangle" : "dot",
            };
          })
        );
        edgesDS.add(
          graphData.edges.map((e) => {
            const color = e.severity
              ? EDGE_COLORS[e.severity] || "#64748b"
              : EDGE_COLORS[e.rel_type] || "#94a3b8";
            return {
              id: e.id,
              from: e.source,
              to: e.target,
              label: graphData.edges.length <= 35 || e.severity === "CONTRAINDICATED" ? e.label : "",
              color: { color, highlight: "#1d4ed8" },
              width: e.severity === "CONTRAINDICATED" ? 3.2 : e.severity === "MAJOR" ? 2.2 : 1.3,
              dashes: e.severity === "CONTRAINDICATED" || e.rel_type === "METABOLIZED_BY",
              arrows: e.rel_type === "INTERACTS_WITH" ? "" : "to",
            };
          })
        );
        setTimeout(() => network.fit({ animation: true }), 250);
      },
      fit() {
        network.fit({ animation: true });
      },
    };
  } else {
    badge.textContent = "圖譜渲染器: Built-in Interactive Canvas (離線力導向引擎)";
    const localCanvas = new LocalForceGraphCanvas(container, inspectSelection);
    state.renderer = {
      setData(graphData) {
        state.currentGraphData = graphData;
        localCanvas.setData(graphData);
      },
      fit() {
        localCanvas.fit();
      },
    };
  }
}

function inspectSelection({ type, item }) {
  const titleEl = document.getElementById("inspectorTitle");
  const bodyEl = document.getElementById("inspectorBody");

  if (type === "node") {
    const p = item.properties || {};
    if (item.node_type === "Drug") {
      titleEl.textContent = `💊 藥品詳情：${p.name_zh || item.id} (${p.name_en || ""})`;
      const brands = (p.brand_names_tw || []).join("、") || "無";
      const codes = (p.nhi_codes || []).join(", ") || "無";
      const inds = (p.indications_zh || []).join("、") || "無";
      bodyEl.innerHTML = `
        <div><strong>台灣常見商品名：</strong>${escapeHtml(brands)} ｜ <strong>健保代碼：</strong><code>${escapeHtml(codes)}</code> ｜ <strong>ATC：</strong><code>${escapeHtml(p.atc_code || "-")}</code></div>
        <div><strong>藥理分類：</strong>${escapeHtml(p.atc_class_zh || p.category_zh || "-")} ｜ <strong>適應症：</strong>${escapeHtml(inds)}</div>
        <div><strong>健保與臨床備註：</strong>${escapeHtml(p.nhi_note || "-")}</div>
        <div style="margin-top:6px;display:flex;gap:8px;flex-wrap:wrap;">
          <button type="button" class="btn-secondary btn-xs" onclick="focusDrugSubgraph('${escapeHtml(item.id)}')">🔎 檢視此藥 1-Hop 交互作用子圖</button>
          <button type="button" class="btn-primary btn-xs" onclick="addDrugToChecker('${escapeHtml(item.id)}')">➕ 加入處方箋檢測</button>
        </div>
      `;
    } else if (item.node_type === "Enzyme") {
      titleEl.textContent = `🧬 代謝酵素 / 轉運體：${p.name || item.id}`;
      bodyEl.innerHTML = `
        <div><strong>名稱：</strong>${escapeHtml(p.name_zh || p.name || item.id)} (${escapeHtml(p.type || "")})</div>
        <div><strong>藥動學角色說明：</strong>${escapeHtml(p.description_zh || "-")}</div>
      `;
    } else {
      titleEl.textContent = `📌 節點 (${item.node_type})：${p.name_zh || item.label}`;
      bodyEl.innerHTML = `<div><strong>識別名稱：</strong>${escapeHtml(p.name_zh || item.label)}</div>`;
    }
  } else if (type === "edge") {
    const p = item.properties || {};
    if (item.rel_type === "INTERACTS_WITH") {
      titleEl.textContent = `⚠️ 藥物交互作用連線：${p.severity_zh || item.label} (${p.severity || ""})`;
      bodyEl.innerHTML = `
        <div><strong>藥對：</strong><code>${escapeHtml(item.source)}</code> × <code>${escapeHtml(item.target)}</code></div>
        <div><strong>藥理機轉：</strong>${escapeHtml(p.mechanism_zh || "-")}</div>
        <div><strong>臨床風險：</strong>${escapeHtml(p.clinical_effect_zh || "-")}</div>
        <div><strong>處置建議：</strong>${escapeHtml(p.management_zh || "-")}</div>
      `;
    } else {
      titleEl.textContent = `🔗 關聯邊 (${item.rel_type})：${item.label}`;
      bodyEl.innerHTML = `<div><code>${escapeHtml(item.source)}</code> —[<strong>${escapeHtml(item.rel_type)}</strong>]→ <code>${escapeHtml(item.target)}</code></div>`;
    }
  }
}

window.focusDrugSubgraph = async function (drugId) {
  const res = await fetch(`/api/drugs/${encodeURIComponent(drugId)}/subgraph?hops=1`);
  if (!res.ok) return;
  const subgraph = await res.json();
  state.lastSubgraph = subgraph;
  setViewMode("subgraph");
};

window.addDrugToChecker = function (drugId) {
  const drug = state.allDrugs.find((d) => d.id === drugId);
  if (!drug) return;
  if (!state.selectedCheckerDrugs.some((d) => d.id === drug.id)) {
    state.selectedCheckerDrugs.push(drug);
    renderSelectedCheckerPills();
  }
  switchTab("checker");
};

/* ============================================================================
 * API Calls & State Synchronization
 * ============================================================================ */
async function refreshHealthAndCatalog() {
  try {
    const [healthRes, drugsRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/drugs"),
    ]);
    const health = await healthRes.json();
    state.allDrugs = await drugsRes.json();

    const stats = health.graph_stats || {};
    document.getElementById("statDrugs").textContent = stats.node_counts?.Drug ?? state.allDrugs.length;
    document.getElementById("statDDI").textContent = stats.rel_counts?.INTERACTS_WITH ?? "--";
    document.getElementById("statEnzymes").textContent = stats.node_counts?.Enzyme ?? "--";

    updateNeo4jPill(health.neo4j);
    updateOllamaUI(health.ollama);
    renderCatalog();
  } catch (err) {
    console.error("Failed to fetch health:", err);
  }
}

function updateNeo4jPill(neo4j) {
  const pill = document.getElementById("neo4jStatusPill");
  const txt = document.getElementById("neo4jStatusText");
  if (neo4j?.connected) {
    pill.className = "status-pill connected";
    txt.textContent = `Neo4j: 已連線 (${neo4j.node_count_neo4j ?? "?"} nodes)`;
  } else {
    pill.className = "status-pill disconnected";
    txt.textContent = "Neo4j: 本機圖譜鏡像模式";
  }
}

function updateOllamaUI(ollama) {
  const pill = document.getElementById("ollamaStatusPill");
  const txt = document.getElementById("ollamaStatusText");
  const select = document.getElementById("ollamaModelSelect");
  const models = ollama?.available_models || [];

  select.innerHTML = "";
  const active = ollama?.active_model || "qwen2.5:7b";
  const allOptions = models.length ? Array.from(new Set([active, ...models])) : [active, "llama3.1:8b", "breeze-7b"];
  for (const m of allOptions) {
    const opt = document.createElement("option");
    opt.value = m;
    opt.textContent = models.includes(m) ? `${m} (本機就緒)` : m;
    if (m === active) opt.selected = true;
    select.appendChild(opt);
  }

  if (ollama?.connected && models.length > 0) {
    pill.className = "status-pill connected";
    txt.textContent = `Ollama: 已連線 (${models.length} 模型)`;
  } else if (ollama?.connected) {
    pill.className = "status-pill disconnected";
    txt.textContent = "Ollama: 已連線但無模型";
  } else {
    pill.className = "status-pill disconnected";
    txt.textContent = "Ollama: 離線 (圖譜合成模式)";
  }
}

async function loadGraphCanvas() {
  if (state.viewMode === "subgraph" && state.lastSubgraph) {
    state.renderer?.setData(state.lastSubgraph);
    return;
  }

  const params = new URLSearchParams();
  if (state.includeTypes.length) {
    params.set("include_types", state.includeTypes.join(","));
  }
  if (state.severityFilter && state.severityFilter !== "ALL") {
    params.set("severity", state.severityFilter);
  }
  if (state.graphSearch.trim()) {
    params.set("search", state.graphSearch.trim());
  }

  const res = await fetch(`/api/graph?${params.toString()}`);
  const data = await res.json();
  state.renderer?.setData(data);
}

function setViewMode(mode) {
  state.viewMode = mode;
  document.getElementById("viewModeFullBtn").classList.toggle("active", mode === "full");
  document.getElementById("viewModeSubgraphBtn").classList.toggle("active", mode === "subgraph");
  loadGraphCanvas();
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-pane").forEach((pane) => {
    pane.classList.toggle("active", pane.id === `tab-${tabName}`);
  });
}

/* ============================================================================
 * Tab 1: GraphRAG AI Chatbot
 * ============================================================================ */
async function handleChatSubmit(messageText) {
  const text = messageText.trim();
  if (!text) return;

  const chatBox = document.getElementById("chatMessages");
  const sendBtn = document.getElementById("chatSendBtn");

  const userDiv = document.createElement("div");
  userDiv.className = "msg user";
  userDiv.textContent = text;
  chatBox.appendChild(userDiv);

  const loadingDiv = document.createElement("div");
  loadingDiv.className = "msg assistant";
  loadingDiv.innerHTML = `<div class="msg-body">🔍 正在執行 Multi-Hop GraphRAG 知識圖譜檢索與臨床藥事推論...</div>`;
  chatBox.appendChild(loadingDiv);
  chatBox.scrollTop = chatBox.scrollHeight;

  sendBtn.disabled = true;
  try {
    const selectedModel = document.getElementById("ollamaModelSelect").value;
    const activeDrugIds = state.selectedCheckerDrugs.map((d) => d.id);

    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: text,
        history: state.chatHistory,
        active_drugs: activeDrugIds,
        ollama_model: selectedModel,
      }),
    });
    const data = await res.json();
    loadingDiv.remove();

    state.chatHistory.push({ role: "user", content: text });
    state.chatHistory.push({ role: "assistant", content: data.reply });

    renderAssistantMessage(data);

    if (data.retrieval?.subgraph?.nodes?.length) {
      state.lastSubgraph = data.retrieval.subgraph;
      setViewMode("subgraph");
    }
  } catch (err) {
    loadingDiv.innerHTML = `<div class="msg-body" style="color:#dc2626">請求失敗：${escapeHtml(err.message)}</div>`;
  } finally {
    sendBtn.disabled = false;
    chatBox.scrollTop = chatBox.scrollHeight;
  }
}

function renderAssistantMessage(data) {
  const chatBox = document.getElementById("chatMessages");
  const retrieval = data.retrieval || {};
  const ddis = retrieval.direct_interactions || [];

  let sevBadge = `<span class="badge badge-safe">未檢出直接交互作用</span>`;
  if (ddis.some((x) => x.severity === "CONTRAINDICATED")) {
    sevBadge = `<span class="badge badge-contra">🔴 禁忌併用警示</span>`;
  } else if (ddis.some((x) => x.severity === "MAJOR")) {
    sevBadge = `<span class="badge badge-major">🟠 嚴重交互作用警示</span>`;
  } else if (ddis.some((x) => x.severity === "MODERATE")) {
    sevBadge = `<span class="badge badge-moderate">🟡 中度交互作用</span>`;
  }

  const genLabel =
    data.generator === "ollama"
      ? `Local Ollama (${data.model_used})`
      : "GraphRAG 知識圖譜臨床推論引擎";

  const cypherBlocks = (retrieval.cypher_queries || [])
    .map(
      (q) =>
        `<div><strong>${escapeHtml(q.title)}</strong> ${q.executed_on_neo4j ? '<span class="badge badge-safe">Live Neo4j</span>' : '<span class="badge badge-info">Graph Mirror</span>'}</div>` +
        `<div class="cypher-snippet">${escapeHtml(q.cypher)}\n// Params: ${escapeHtml(JSON.stringify(q.params))}</div>`
    )
    .join("");

  const drugTags = (retrieval.matched_drugs || [])
    .map((d) => `${d.name_zh} (${(d.brand_names_tw || [])[0] || d.name_en} / ${(d.nhi_codes || [])[0] || "-"})`)
    .join("、");

  const msgDiv = document.createElement("div");
  msgDiv.className = "msg assistant";
  msgDiv.innerHTML = `
    <div class="msg-meta">
      <span class="badge badge-info">${escapeHtml(genLabel)}</span>
      ${sevBadge}
    </div>
    <div class="msg-body">${renderSimpleMarkdown(data.reply)}</div>
    <div class="msg-actions">
      <button type="button" class="btn-secondary btn-xs highlight-subgraph-btn">🗺️ 在右側圖譜高亮此檢索子圖 (${retrieval.subgraph?.nodes?.length || 0} 節點)</button>
    </div>
    <details class="evidence-details">
      <summary>🔎 查看 GraphRAG 檢索證據與 Cypher 查詢 (${(retrieval.cypher_queries || []).length} 筆查詢)</summary>
      <div style="margin-top:6px;">
        <div><strong>識別藥品：</strong>${escapeHtml(drugTags || "無特定藥品")}</div>
        <div><strong>直接交互作用：</strong>${ddis.length} 筆 ｜ <strong>2-Hop 代謝路徑：</strong>${(retrieval.mechanistic_pathways || []).length} 條 ｜ <strong>安全替代建議：</strong>${(retrieval.safe_alternatives || []).length} 項</div>
        ${cypherBlocks}
      </div>
    </details>
  `;

  msgDiv.querySelector(".highlight-subgraph-btn").addEventListener("click", () => {
    if (retrieval.subgraph?.nodes?.length) {
      state.lastSubgraph = retrieval.subgraph;
      setViewMode("subgraph");
    }
  });

  chatBox.appendChild(msgDiv);
}

function updateChatActiveRegimenBar() {
  const bar = document.getElementById("chatActiveRegimenBar");
  const txt = document.getElementById("chatActiveRegimenText");
  if (!bar || !txt) return;
  if (!state.selectedCheckerDrugs.length) {
    bar.classList.add("hidden");
    return;
  }
  bar.classList.remove("hidden");
  txt.textContent = state.selectedCheckerDrugs
    .map((d) => `${d.name_zh}(${(d.brand_names_tw || [])[0] || d.name_en})`)
    .join("、");
}

function resetChatSession() {
  state.chatHistory = [];
  const chatBox = document.getElementById("chatMessages");
  chatBox.innerHTML = `
    <div class="msg assistant">
      <div class="msg-meta">
        <span class="badge badge-info">GraphRAG 臨床藥師 AI</span>
        <span class="meta-note">已開啟新對話</span>
      </div>
      <div class="msg-body">
        <p>已重設對話！請輸入您想查詢的台灣健保藥品、商品名或交互作用問題，或點選上方常見臨床情境。</p>
      </div>
    </div>
  `;
}

function renderCatalog() {
  const listEl = document.getElementById("catalogList");
  if (!listEl) return;

  const q = (state.catalogSearch || "").trim().toLowerCase();
  const cat = (state.catalogCategory || "").trim().toLowerCase();

  const filtered = state.allDrugs.filter((d) => {
    if (cat && !(d.category_zh || "").toLowerCase().includes(cat)) return false;
    if (!q) return true;
    const hay = [
      d.id,
      d.name_zh,
      d.name_en,
      d.category_zh,
      d.atc_code,
      ...(d.brand_names_tw || []),
      ...(d.nhi_codes || []),
      ...(d.indications_zh || []),
    ]
      .join(" ")
      .toLowerCase();
    return hay.includes(q);
  });

  if (!filtered.length) {
    listEl.innerHTML = `<div class="empty-state">查無符合條件的健保藥品。</div>`;
    return;
  }

  listEl.innerHTML = "";
  for (const d of filtered) {
    const card = document.createElement("div");
    card.className = "drug-catalog-card";
    const brands = (d.brand_names_tw || []).join("、") || "-";
    const codes = (d.nhi_codes || []).join(", ") || "-";
    const inds = (d.indications_zh || []).join("、") || "-";
    card.innerHTML = `
      <div class="drug-catalog-head">
        <div><strong>${escapeHtml(d.name_zh)}</strong> (${escapeHtml(d.name_en)})</div>
        <span class="badge badge-info">${escapeHtml(d.category_zh || "健保用藥")}</span>
      </div>
      <div><strong>台灣商品名：</strong>${escapeHtml(brands)}</div>
      <div><strong>健保代碼：</strong><code>${escapeHtml(codes)}</code> ｜ <strong>ATC：</strong><code>${escapeHtml(d.atc_code || "-")}</code></div>
      <div><strong>適應症：</strong>${escapeHtml(inds)}</div>
      <div style="color:#475569;margin-top:2px;">${escapeHtml(d.nhi_note || "")}</div>
      <div class="drug-catalog-actions">
        <button type="button" class="btn-secondary btn-xs cat-graph-btn">🗺️ 查看圖譜</button>
        <button type="button" class="btn-primary btn-xs cat-check-btn">➕ 加入處方檢測</button>
        <button type="button" class="btn-ghost btn-xs cat-ask-btn">💬 問 AI 藥師</button>
      </div>
    `;
    card.querySelector(".cat-graph-btn").addEventListener("click", () => window.focusDrugSubgraph(d.id));
    card.querySelector(".cat-check-btn").addEventListener("click", () => window.addDrugToChecker(d.id));
    card.querySelector(".cat-ask-btn").addEventListener("click", () => {
      switchTab("chat");
      const prompt = `請問健保藥品「${d.name_zh} (${(d.brand_names_tw || [])[0] || d.name_en})」有哪些重要的藥物交互作用或用藥注意事項？`;
      handleChatSubmit(prompt);
    });
    listEl.appendChild(card);
  }
}

/* ============================================================================
 * Tab 2: Multi-Drug Prescription Checker
 * ============================================================================ */
function renderSelectedCheckerPills() {
  const container = document.getElementById("selectedDrugPills");
  const countEl = document.getElementById("selectedDrugCount");
  countEl.textContent = String(state.selectedCheckerDrugs.length);
  updateChatActiveRegimenBar();

  if (!state.selectedCheckerDrugs.length) {
    container.innerHTML = `<span class="placeholder-hint">請從上方搜尋或選擇處方範例加入 2 種以上藥物</span>`;
    return;
  }

  container.innerHTML = "";
  for (const d of state.selectedCheckerDrugs) {
    const pill = document.createElement("span");
    pill.className = "drug-pill";
    const brand = (d.brand_names_tw || [])[0] || d.name_en;
    pill.innerHTML = `${escapeHtml(d.name_zh)} (${escapeHtml(brand)}) <button type="button" title="移除">×</button>`;
    pill.querySelector("button").addEventListener("click", () => {
      state.selectedCheckerDrugs = state.selectedCheckerDrugs.filter((x) => x.id !== d.id);
      renderSelectedCheckerPills();
    });
    container.appendChild(pill);
  }
}

async function runPrescriptionCheck() {
  const resultsEl = document.getElementById("checkerResults");
  if (!state.selectedCheckerDrugs.length) {
    resultsEl.innerHTML = `<div class="empty-state">請先選擇至少 1 種（建議 2 種以上）健保藥物。</div>`;
    return;
  }

  resultsEl.innerHTML = `<div class="empty-state">⏳ 正在執行 Neo4j 多跳知識圖譜比對...</div>`;
  const res = await fetch("/api/ddi/check", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ drugs: state.selectedCheckerDrugs.map((d) => d.id) }),
  });
  const data = await res.json();
  const ret = data.retrieval || {};

  if (ret.subgraph?.nodes?.length) {
    state.lastSubgraph = ret.subgraph;
    setViewMode("subgraph");
  }

  const cards = [];
  const sevClass =
    data.highest_severity === "CONTRAINDICATED"
      ? "badge-contra"
      : data.highest_severity === "MAJOR"
      ? "badge-major"
      : data.highest_severity === "MODERATE"
      ? "badge-moderate"
      : "badge-safe";

  cards.push(`
    <div style="display:flex;justify-content:space-between;align-items:center;padding:8px 12px;border-radius:10px;background:#f8fafc;border:1px solid #e2e8f0;">
      <div><strong>總體最高風險等級：</strong><span class="badge ${sevClass}">${escapeHtml(data.highest_severity_zh)} (${escapeHtml(data.highest_severity)})</span></div>
      <div style="font-size:12px;color:#475569;">檢出 ${ret.direct_interactions.length} 項交互作用 / ${ret.mechanistic_pathways.length} 條酵素路徑</div>
    </div>
  `);

  for (const ddi of ret.direct_interactions || []) {
    cards.push(`
      <div class="ddi-card ${escapeHtml(ddi.severity)}">
        <div class="ddi-card-title">
          <span>${escapeHtml(ddi.source_name_zh)} (${escapeHtml(ddi.source_brands[0] || ddi.source_name_en)}) × ${escapeHtml(ddi.target_name_zh)} (${escapeHtml(ddi.target_brands[0] || ddi.target_name_en)})</span>
          <span class="badge ${ddi.severity === "CONTRAINDICATED" ? "badge-contra" : ddi.severity === "MAJOR" ? "badge-major" : "badge-moderate"}">${escapeHtml(ddi.severity_zh)}</span>
        </div>
        <p><strong>機轉：</strong>${escapeHtml(ddi.mechanism_zh)}</p>
        <p><strong>臨床風險：</strong>${escapeHtml(ddi.clinical_effect_zh)}</p>
        <p><strong>建議處置：</strong>${escapeHtml(ddi.management_zh)}</p>
      </div>
    `);
  }

  for (const pw of ret.mechanistic_pathways || []) {
    cards.push(`
      <div class="ddi-card ENZYME">
        <div class="ddi-card-title">
          <span>🧬 2-Hop 代謝通路：${escapeHtml(pw.modulator_name_zh)} → ${escapeHtml(pw.enzyme_name)} → ${escapeHtml(pw.substrate_name_zh)}</span>
          <span class="badge badge-info">${escapeHtml(pw.strength)} ${escapeHtml(pw.effect)}</span>
        </div>
        <p>${escapeHtml(pw.explanation_zh)}</p>
      </div>
    `);
  }

  for (const dup of ret.therapeutic_duplications || []) {
    cards.push(`<div class="ddi-card MAJOR"><div class="ddi-card-title"><span>📋 重複用藥警示</span></div><p>${escapeHtml(dup.warning_zh)}</p></div>`);
  }

  for (const ae of ret.shared_adverse_events || []) {
    cards.push(`<div class="ddi-card MODERATE"><div class="ddi-card-title"><span>⚠️ 共同不良反應疊加：${escapeHtml(ae.adverse_event)}</span></div><p>${escapeHtml(ae.warning_zh)}</p></div>`);
  }

  for (const alt of ret.safe_alternatives || []) {
    cards.push(`
      <div class="ddi-card SAFE">
        <div class="ddi-card-title">
          <span>🛡️ 圖譜推薦安全替代：${escapeHtml(alt.alternative_name_zh)} (${escapeHtml(alt.alternative_name_en)})</span>
          <span class="badge badge-safe">${escapeHtml((alt.brand_names_tw || [])[0] || "健保替代")}</span>
        </div>
        <p>${escapeHtml(alt.reason_zh)}</p>
        <p style="color:#475569;">健保代碼：<code>${escapeHtml((alt.nhi_codes || []).join(", ") || "-")}</code></p>
      </div>
    `);
  }

  if (!ret.direct_interactions.length && !ret.mechanistic_pathways.length) {
    cards.push(`<div class="ddi-card SAFE"><div class="ddi-card-title"><span>✅ 未檢出重大衝突</span></div><p>在目前知識圖譜中，所選處方藥品間未檢出直接交互作用或 CYP450/P-gp 衝突。</p></div>`);
  }

  const reportLines = [
    "【台灣健保處方多藥交互作用檢測報告】",
    `檢測藥品：${data.resolved_drugs.map((d) => `${d.name_zh}(${(d.brand_names_tw || [])[0] || d.name_en})`).join("、")}`,
    `最高風險等級：${data.highest_severity_zh} (${data.highest_severity})`,
    "",
  ];
  for (const ddi of ret.direct_interactions || []) {
    reportLines.push(`- [${ddi.severity_zh}] ${ddi.source_name_zh} × ${ddi.target_name_zh}`);
    reportLines.push(`  機轉：${ddi.mechanism_zh}`);
    reportLines.push(`  處置：${ddi.management_zh}`);
  }
  for (const alt of ret.safe_alternatives || []) {
    reportLines.push(`- [建議安全替代] ${alt.alternative_name_zh} (${(alt.brand_names_tw || [])[0] || alt.alternative_name_en})：${alt.reason_zh}`);
  }
  state.lastCheckerReportText = reportLines.join("\n");

  resultsEl.innerHTML = cards.join("\n");
}

/* ============================================================================
 * Tab 3: ETL & Neo4j Admin
 * ============================================================================ */
async function loadNeo4jSchema() {
  try {
    const res = await fetch("/api/neo4j/schema");
    const data = await res.json();
    document.getElementById("schemaCypherBox").textContent = data.schema_cypher || "";
  } catch (err) {
    console.error(err);
  }
}

/* ============================================================================
 * Event Listeners Initialization
 * ============================================================================ */
window.addEventListener("DOMContentLoaded", async () => {
  initGraphRenderer();
  await refreshHealthAndCatalog();
  await loadGraphCanvas();
  loadNeo4jSchema();

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.getElementById("neo4jStatusPill").addEventListener("click", () => switchTab("admin"));

  // Share modal for LAN / multi-user access
  const shareModal = document.getElementById("shareModal");
  document.getElementById("shareUrlBtn").addEventListener("click", async () => {
    shareModal.classList.remove("hidden");
    try {
      const res = await fetch("/api/network-info");
      const info = await res.json();
      document.getElementById("shareUrlInput").value = info.share_url;
      document.getElementById("localUrlText").textContent = info.local_url;
    } catch {
      document.getElementById("shareUrlInput").value = window.location.origin;
    }
  });
  document.getElementById("closeShareModalBtn").addEventListener("click", () => shareModal.classList.add("hidden"));
  shareModal.addEventListener("click", (ev) => {
    if (ev.target === shareModal) shareModal.classList.add("hidden");
  });
  document.getElementById("copyShareUrlBtn").addEventListener("click", () => {
    const inp = document.getElementById("shareUrlInput");
    navigator.clipboard?.writeText(inp.value);
    const btn = document.getElementById("copyShareUrlBtn");
    btn.textContent = "已複製 ✓";
    setTimeout(() => { btn.textContent = "複製網址"; }, 1800);
  });

  // Reset chat & copy checker report
  document.getElementById("resetChatBtn").addEventListener("click", resetChatSession);
  document.getElementById("clearChatBtn").addEventListener("click", resetChatSession);
  document.getElementById("copyReportBtn").addEventListener("click", () => {
    if (!state.lastCheckerReportText) {
      alert("請先執行處方交互作用檢測後再複製報告。");
      return;
    }
    navigator.clipboard?.writeText(state.lastCheckerReportText);
    const btn = document.getElementById("copyReportBtn");
    btn.textContent = "已複製 ✓";
    setTimeout(() => { btn.textContent = "📋 複製報告"; }, 1800);
  });

  // Catalog search & category filters
  document.getElementById("catalogSearchInput").addEventListener("input", (ev) => {
    state.catalogSearch = ev.target.value;
    renderCatalog();
  });
  document.querySelectorAll("#catalogCategoryChips .chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#catalogCategoryChips .chip-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.catalogCategory = btn.dataset.cat;
      renderCatalog();
    });
  });

  // Ollama model switch
  document.getElementById("ollamaModelSelect").addEventListener("change", async (ev) => {
    const res = await fetch("/api/ollama/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: ev.target.value }),
    });
    const status = await res.json();
    updateOllamaUI(status);
  });

  // Chat quick prompts
  document.querySelectorAll(".quick-chips .chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("chatInput").value = btn.dataset.prompt;
      handleChatSubmit(btn.dataset.prompt);
      document.getElementById("chatInput").value = "";
    });
  });

  document.getElementById("chatForm").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const input = document.getElementById("chatInput");
    const val = input.value;
    input.value = "";
    handleChatSubmit(val);
  });

  document.getElementById("chatInput").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      document.getElementById("chatForm").requestSubmit();
    }
  });

  // Checker search dropdown
  const searchInput = document.getElementById("checkerDrugSearch");
  const dropdown = document.getElementById("checkerSearchDropdown");

  const updateSearchDropdown = () => {
    const q = searchInput.value.trim().toLowerCase();
    const matches = state.allDrugs
      .filter((d) => {
        if (!q) return true;
        const hay = [d.id, d.name_zh, d.name_en, ...(d.brand_names_tw || []), ...(d.nhi_codes || []), d.atc_code]
          .join(" ")
          .toLowerCase();
        return hay.includes(q);
      })
      .slice(0, 12);

    if (!matches.length) {
      dropdown.classList.add("hidden");
      return;
    }

    dropdown.innerHTML = "";
    for (const d of matches) {
      const item = document.createElement("div");
      item.className = "dropdown-item";
      item.innerHTML = `
        <div><strong>${escapeHtml(d.name_zh)}</strong> (${escapeHtml(d.name_en)}) <span style="color:#64748b">${escapeHtml((d.brand_names_tw || []).slice(0, 2).join("、"))}</span></div>
        <code>${escapeHtml((d.nhi_codes || [])[0] || d.atc_code)}</code>
      `;
      item.addEventListener("click", () => {
        if (!state.selectedCheckerDrugs.some((x) => x.id === d.id)) {
          state.selectedCheckerDrugs.push(d);
          renderSelectedCheckerPills();
        }
        searchInput.value = "";
        dropdown.classList.add("hidden");
      });
      dropdown.appendChild(item);
    }
    dropdown.classList.remove("hidden");
  };

  searchInput.addEventListener("input", updateSearchDropdown);
  searchInput.addEventListener("focus", updateSearchDropdown);
  document.addEventListener("click", (ev) => {
    if (!ev.target.closest(".drug-search-box")) dropdown.classList.add("hidden");
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const ids = btn.dataset.drugs.split(",");
      state.selectedCheckerDrugs = ids
        .map((id) => state.allDrugs.find((d) => d.id === id))
        .filter(Boolean);
      renderSelectedCheckerPills();
      runPrescriptionCheck();
    });
  });

  document.getElementById("clearCheckerBtn").addEventListener("click", () => {
    state.selectedCheckerDrugs = [];
    renderSelectedCheckerPills();
    document.getElementById("checkerResults").innerHTML = `<div class="empty-state">已清空處方清單。</div>`;
  });

  document.getElementById("runCheckerBtn").addEventListener("click", runPrescriptionCheck);

  // Graph toolbar controls
  document.getElementById("viewModeFullBtn").addEventListener("click", () => setViewMode("full"));
  document.getElementById("viewModeSubgraphBtn").addEventListener("click", () => setViewMode("subgraph"));
  document.getElementById("fitGraphBtn").addEventListener("click", () => state.renderer?.fit());

  let searchTimer = null;
  document.getElementById("graphSearchInput").addEventListener("input", (ev) => {
    state.graphSearch = ev.target.value;
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      state.viewMode = "full";
      document.getElementById("viewModeFullBtn").classList.add("active");
      document.getElementById("viewModeSubgraphBtn").classList.remove("active");
      loadGraphCanvas();
    }, 220);
  });

  document.querySelectorAll("#severityFilterBtns .sev-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#severityFilterBtns .sev-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.severityFilter = btn.dataset.sev;
      setViewMode("full");
    });
  });

  document.querySelectorAll("#nodeTypeToggles input[type='checkbox']").forEach((chk) => {
    chk.addEventListener("change", () => {
      state.includeTypes = Array.from(
        document.querySelectorAll("#nodeTypeToggles input[type='checkbox']:checked")
      ).map((el) => el.value);
      loadGraphCanvas();
    });
  });

  // ETL sample CSV import
  document.getElementById("importSampleCsvBtn").addEventListener("click", async () => {
    const box = document.getElementById("etlResultBox");
    box.className = "result-banner";
    box.textContent = "⏳ 正在匯入範例健保開放資料 CSV...";
    const res = await fetch("/api/etl/import-csv?use_sample=true", { method: "POST" });
    const data = await res.json();
    box.innerHTML = `✅ 匯入完成！新增藥品：<strong>${data.drugs_added}</strong>、更新藥品：<strong>${data.drugs_updated}</strong>、新增交互作用：<strong>${data.interactions_added}</strong>、同步至 Neo4j：${data.synced_to_neo4j ? "是" : "否（已寫入本機鏡像）"}`;
    await refreshHealthAndCatalog();
    await loadGraphCanvas();
  });

  document.getElementById("csvUploadForm").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const fileInput = document.getElementById("csvFileInput");
    const box = document.getElementById("etlResultBox");
    if (!fileInput.files.length) {
      box.className = "result-banner error";
      box.textContent = "請先選擇一個 CSV 檔案。";
      return;
    }
    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    const res = await fetch("/api/etl/import-csv", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      box.className = "result-banner error";
      box.textContent = `匯入失敗：${data.detail || res.statusText}`;
      return;
    }
    box.className = "result-banner";
    box.innerHTML = `✅ 匯入完成！新增藥品：<strong>${data.drugs_added}</strong>、更新藥品：<strong>${data.drugs_updated}</strong>、新增交互作用：<strong>${data.interactions_added}</strong>`;
    await refreshHealthAndCatalog();
    await loadGraphCanvas();
  });

  // Neo4j connect & sync
  document.getElementById("neo4jConnectForm").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const box = document.getElementById("neo4jResultBox");
    box.className = "result-banner";
    box.textContent = "⏳ 正在連線並同步知識圖譜至 Neo4j...";
    const res = await fetch("/api/neo4j/connect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        uri: document.getElementById("neo4jUri").value,
        database: document.getElementById("neo4jDb").value,
        user: document.getElementById("neo4jUser").value,
        password: document.getElementById("neo4jPass").value,
        auto_sync: true,
      }),
    });
    const status = await res.json();
    updateNeo4jPill(status);
    if (status.connected) {
      box.className = "result-banner";
      box.textContent = `✅ Neo4j 連線並同步成功！目前 Neo4j 共有 ${status.node_count_neo4j} 個節點、${status.rel_count_neo4j} 條關聯邊。`;
    } else {
      box.className = "result-banner error";
      box.textContent = `⚠️ 無法連線至 Neo4j (${status.uri})：${status.error}。請確認是否已執行 docker compose up -d，系統將持續使用本機圖譜鏡像運行。`;
    }
  });

  document.getElementById("syncNeo4jOnlyBtn").addEventListener("click", async () => {
    const box = document.getElementById("neo4jResultBox");
    const res = await fetch("/api/neo4j/sync", { method: "POST" });
    const data = await res.json();
    if (!res.ok) {
      box.className = "result-banner error";
      box.textContent = data.detail || "同步失敗";
      return;
    }
    updateNeo4jPill(data.neo4j);
    box.className = "result-banner";
    box.textContent = `✅ 已同步完整知識圖譜至 Neo4j (${data.neo4j?.node_count_neo4j} nodes, ${data.neo4j?.rel_count_neo4j} rels)。`;
  });

  // Copy buttons
  document.querySelectorAll(".copy-btn[data-copy]").forEach((btn) => {
    btn.addEventListener("click", () => navigator.clipboard?.writeText(btn.dataset.copy));
  });
  document.getElementById("copySchemaBtn").addEventListener("click", () => {
    const txt = document.getElementById("schemaCypherBox").textContent;
    navigator.clipboard?.writeText(txt);
  });
});
