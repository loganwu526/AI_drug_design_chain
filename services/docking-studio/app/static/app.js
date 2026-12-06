/* Interactive Frontend for Anthropic Claude x BioNeMo Drug Discovery Platform */

const PRESETS = {
  "KRAS-G12C": {
    pdb: "6OIM",
    res: "CYS12",
    smiles: "C=CC(=O)N1CCN(c2nc(=O)n3cc(C)c(c4c(O)cccc4)cc3n2)CC1",
  },
  "EGFR-T790M": {
    pdb: "4I24",
    res: "CYS797",
    smiles: "C=CC(=O)Nc1cc(Nc2nccc(-c3cn(C)c4ccccc34)n2)c(OC)cc1N(C)CCN(C)C",
  },
  "SARS-COV-2-MPRO": {
    pdb: "6LU7",
    res: "CYS145",
    smiles: "N#CC(=Cc1ccc(O)cc1)C(=O)N1CCN(c2ncc3ncccn23)CC1",
  },
  "BCR-ABL": {
    pdb: "2HYY",
    res: "",
    smiles: "Cc1nc(Nc2ccc(N3CCN(C)CC3)cc2)cc2nc(-c3cccnc3)[nH]c12",
  },
};

// Standard CPK element palette adapted for high-contrast dark viewport
const CPK_COLORS = {
  C: { fill: "#94a3b8", stroke: "#cbd5e1", recFill: "#475569", recStroke: "#64748b", r: 4.3 },
  N: { fill: "#3b82f6", stroke: "#93c5fd", recFill: "#2563eb", recStroke: "#60a5fa", r: 4.6 },
  O: { fill: "#ef4444", stroke: "#fca5a5", recFill: "#dc2626", recStroke: "#f87171", r: 4.6 },
  S: { fill: "#eab308", stroke: "#fef08a", recFill: "#ca8a04", recStroke: "#fde047", r: 5.3 },
  F: { fill: "#4ade80", stroke: "#bbf7d0", recFill: "#22c55e", recStroke: "#86efac", r: 4.1 },
  CL: { fill: "#10b981", stroke: "#6ee7b7", recFill: "#059669", recStroke: "#34d399", r: 5.1 },
  BR: { fill: "#c2410c", stroke: "#fdba74", recFill: "#9a3412", recStroke: "#fb923c", r: 5.5 },
  I: { fill: "#9333ea", stroke: "#d8b4fe", recFill: "#7e22ce", recStroke: "#c084fc", r: 5.7 },
  P: { fill: "#f97316", stroke: "#fed7aa", recFill: "#ea580c", recStroke: "#fdba74", r: 5.1 },
  B: { fill: "#f472b6", stroke: "#fbcfe8", recFill: "#db2777", recStroke: "#f9a8d4", r: 4.6 },
  H: { fill: "#f8fafc", stroke: "#cbd5e1", recFill: "#cbd5e1", recStroke: "#e2e8f0", r: 2.7 },
};

const MAX_CHAT_HISTORY_MESSAGES = 10;

let latestReport = null;
let authRequiredState = false;
let viewerAtoms = [];
let viewerBonds = [];
let lastProjectedAtoms = [];
let currentPoseMeta = null;
let rotX = 0.35;
let rotY = 0.55;
let panX = 0;
let panY = 0;
let zoomScale = 14.0;
let dragMode = null; // "rotate" | "pan" | null
let lastPointer = { x: 0, y: 0 };
let activePointerId = null;
let render3DRafPending = false;
let chatHistory = [];

// Discovery Studio Visualizer state
let viewer3Dmol = null;
let use3Dmol = false;
let current3DStyle = { cartoon: true, surface: true, sticks: true, labels: true, pockets: true };
let appliedCustomPocket = null;
let lastInteraction2D = null;
let lastBiologicsReport = null;
let lastVirtualScreenPoses = [];
let lastVirtualScreenResult = null;
let lastVirtualScreenTargetPdbId = "";
let currentPosePdbId = "";
let lastDetectedPockets = [];
let lastDetectedPocketsPdbId = "";
let render3DmolGen = 0;
const fullReceptorPdbCache = new Map();
let lastUploadedCustomPdb = { pdbId: "", content: "" };
let lastUploadedPdbFilenameStem = "";

// Async pipeline job polling state
let activePipelineJobId = null;
let pipelinePollTimer = null;
let pipelinePollErrorCount = 0;
let pipelineHideTimer = null;

// Wave 2 state: SVG cache, multi-pose overlay, redocking, MD trajectory, async VS, enrichment
const molSvgCache = new Map();
const molSvgPending = new Map();
const MAX_SVG_CACHE_SIZE = 320;

const POSE_OVERLAY_COLORS = [
  { scheme: "greenCarbon", dot: "#22c55e", label: "綠" },
  { scheme: "cyanCarbon", dot: "#06b6d4", label: "青" },
  { scheme: "magentaCarbon", dot: "#e879f9", label: "紫紅" },
  { scheme: "yellowCarbon", dot: "#eab308", label: "黃" },
  { scheme: "orangeCarbon", dot: "#f97316", label: "橘" },
  { scheme: "purpleCarbon", dot: "#a855f7", label: "紫" },
];
let selectedOverlayPoseIndices = new Set();
let lastRedockResult = null;
let redockOverlayActive = false;

let mdTrajViewer3Dmol = null;
let mdTrajectoryFrames = [];
let mdTrajectoryTimer = null;
let mdTrajectoryCurrentFrame = 0;

let activeVsJobId = null;
let vsPollTimer = null;
let vsPollErrorCount = 0;
let vsHideTimer = null;
let lastEnrichmentResult = null;
let lastPrepReceptorData = null;

const INTERACTION_2D_STYLES = {
  covalent: { label: "共價鍵", color: "#e879f9", dash: "", width: 2.8, badgeBg: "rgba(232, 121, 249, 0.18)" },
  hbond: { label: "氫鍵", color: "#22c55e", dash: "6,4", width: 2.2, badgeBg: "rgba(34, 197, 94, 0.16)" },
  salt_bridge: { label: "鹽橋", color: "#f97316", dash: "7,3", width: 2.4, badgeBg: "rgba(249, 115, 22, 0.16)" },
  pi_stacking: { label: "π-π 堆積", color: "#06b6d4", dash: "4,4", width: 2.2, badgeBg: "rgba(6, 182, 212, 0.16)" },
  halogen: { label: "鹵鍵", color: "#818cf8", dash: "3,3", width: 2.0, badgeBg: "rgba(129, 140, 248, 0.16)" },
  hydrophobic: { label: "疏水接觸", color: "#94a3b8", dash: "3,4", width: 1.5, badgeBg: "rgba(148, 163, 184, 0.14)" },
};

const SAMPLE_VS_LIBRARY_CSV = [
  "mol_id,smiles",
  "VS-001,C=CC(=O)N1CCN(c2nc(=O)n3cc(C)c(c4c(O)cccc4)cc3n2)CC1",
  "VS-002,C=CC(=O)N1CCN(c2nc(=O)n3cc(F)c(c4c(O)cccc4)cc3n2)CC1",
  "VS-003,C=CC(=O)Nc1cc(Nc2nccc(-c3cn(C)c4ccccc34)n2)c(OC)cc1N(C)C",
  "VS-004,N#CC(=Cc1ccc(O)cc1)C(=O)N1CCN(c2ncc3ncccn23)CC1",
  "VS-005,Cc1nc(Nc2ccc(N3CCN(C)CC3)cc2)cc2nc(-c3cccnc3)[nH]c12",
  "VS-006,COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
  "VS-007,CC(=O)N1CCN(c2ccc(OCc3ccccc3)cc2)CC1",
  "VS-008,O=C(Nc1ccc(F)cc1)c1ccnc(Nc2ccc(N3CCOCC3)cc2)c1",
].join("\n");

const SAMPLE_ANTIBODY_VH =
  "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS";

const SAMPLE_ANTIBODY_VL =
  "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK";

document.addEventListener("DOMContentLoaded", () => {
  initBannerControls();
  initTabs();
  initPresetSelector();
  initSidebarFetchAndPrep();
  initOverviewActions();
  init3DControls();
  init3DmolAndToolbar();
  initRedockControls();
  initMDTrajectoryControls();
  initPocketPharmaControls();
  initVirtualScreenControls();
  initBiologicsControls();
  initCanvasObservers();
  initAuthModal();
  initHistoryControls();
  initChatControls();
  document.getElementById("btn-run-pipeline").addEventListener("click", runFullPipeline);
  const cancelJobBtn = document.getElementById("btn-cancel-job");
  if (cancelJobBtn) {
    cancelJobBtn.addEventListener("click", cancelActivePipelineJob);
  }
  bootstrapApp();
});

async function bootstrapApp() {
  const authed = await loadHealth();
  if (authed) {
    await Promise.all([
      loadLlmModels(),
      loadRunsHistory({ autoLoadLatest: true }),
    ]);
  }
}

/* ==================== Status Banner & Safe DOM Helpers ==================== */

function initBannerControls() {
  const closeBtn = document.getElementById("status-banner-close");
  if (closeBtn) {
    closeBtn.addEventListener("click", hideStatusBanner);
  }
}

function showStatusBanner(message, level = "info") {
  const banner = document.getElementById("status-banner");
  const textEl = document.getElementById("status-banner-text");
  if (!banner || !textEl) return;
  banner.className = `status-banner ${level}`;
  textEl.textContent = message;
}

function hideStatusBanner() {
  const banner = document.getElementById("status-banner");
  if (banner) banner.className = "status-banner hidden";
}

function makeCell(text, options = {}) {
  const td = document.createElement("td");
  if (options.className) td.className = options.className;
  if (options.title) td.title = String(options.title);

  if (options.tagClass) {
    const span = document.createElement("span");
    span.className = `tag ${options.tagClass}`;
    span.textContent = String(text);
    td.appendChild(span);
  } else if (options.bold) {
    const strong = document.createElement("strong");
    strong.textContent = String(text);
    td.appendChild(strong);
  } else {
    td.textContent = String(text);
  }
  return td;
}

function setMetricsPills(container, items) {
  if (!container) return;
  container.replaceChildren();
  items.forEach(({ label, value }) => {
    const pill = document.createElement("span");
    pill.className = "metric-pill";
    pill.appendChild(document.createTextNode(`${label}: `));
    const strong = document.createElement("strong");
    strong.textContent = String(value);
    pill.appendChild(strong);
    container.appendChild(pill);
  });
}

function appendInlineMarkdown(parent, text) {
  // Safely tokenize **bold** and `code` without ever touching innerHTML
  const tokenRegex = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let lastIdx = 0;
  let match;
  while ((match = tokenRegex.exec(text)) !== null) {
    if (match.index > lastIdx) {
      parent.appendChild(document.createTextNode(text.slice(lastIdx, match.index)));
    }
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**")) {
      const strong = document.createElement("strong");
      strong.textContent = token.slice(2, -2);
      parent.appendChild(strong);
    } else if (token.startsWith("`") && token.endsWith("`")) {
      const code = document.createElement("code");
      code.textContent = token.slice(1, -1);
      parent.appendChild(code);
    }
    lastIdx = tokenRegex.lastIndex;
  }
  if (lastIdx < text.length) {
    parent.appendChild(document.createTextNode(text.slice(lastIdx)));
  }
}

function renderSafeMarkdown(container, markdownText) {
  if (!container) return;
  container.replaceChildren();
  const lines = String(markdownText || "").split(/\r?\n/);
  let currentList = null;

  const flushList = () => {
    if (currentList) {
      container.appendChild(currentList);
      currentList = null;
    }
  };

  lines.forEach((rawLine) => {
    const line = rawLine.trimEnd();
    const trimmed = line.trim();
    if (!trimmed) {
      flushList();
      return;
    }
    if (/^#{1,4}\s+/.test(trimmed)) {
      flushList();
      const h4 = document.createElement("h4");
      appendInlineMarkdown(h4, trimmed.replace(/^#{1,4}\s+/, ""));
      container.appendChild(h4);
      return;
    }
    if (/^[-*]\s+/.test(trimmed)) {
      if (!currentList) {
        currentList = document.createElement("ul");
      }
      const li = document.createElement("li");
      appendInlineMarkdown(li, trimmed.replace(/^[-*]\s+/, ""));
      currentList.appendChild(li);
      return;
    }
    flushList();
    const p = document.createElement("p");
    appendInlineMarkdown(p, trimmed);
    container.appendChild(p);
  });
  flushList();
}

function setupHiDPICanvas(canvas) {
  const attrW = parseInt(canvas.getAttribute("width"), 10) || 520;
  const attrH = parseInt(canvas.getAttribute("height"), 10) || 280;
  const rect = canvas.getBoundingClientRect();
  const w = rect.width > 24 ? Math.round(rect.width) : attrW;
  const h = rect.width > 24 ? Math.round(rect.width * (attrH / attrW)) : attrH;
  const dpr = Math.min(window.devicePixelRatio || 1, 3);
  const pixelW = Math.round(w * dpr);
  const pixelH = Math.round(h * dpr);
  if (canvas.width !== pixelW || canvas.height !== pixelH) {
    canvas.width = pixelW;
    canvas.height = pixelH;
  }
  canvas.style.height = `${h}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h, dpr };
}

function initCanvasObservers() {
  if (typeof ResizeObserver === "undefined") return;
  const workspace = document.querySelector(".workspace");
  if (!workspace) return;
  let timer = null;
  const observer = new ResizeObserver(() => {
    if (timer) clearTimeout(timer);
    timer = setTimeout(() => {
      if (isTabActive("tab-docking")) renderActive3DViewer();
      if (isTabActive("tab-gen-adme")) renderADMERadar();
      if (isTabActive("tab-md-fep")) {
        renderMDAndFEPCharts();
        if (mdTrajViewer3Dmol) {
          try {
            mdTrajViewer3Dmol.resize();
            mdTrajViewer3Dmol.render();
          } catch (_) {}
        }
      }
      if (isTabActive("tab-virtual-screen") && lastEnrichmentResult) renderEnrichmentROCChart(lastEnrichmentResult);
      if (isTabActive("tab-biologics") && lastBiologicsReport) renderBiologicsAggChart(lastBiologicsReport);
    }, 60);
  });
  observer.observe(workspace);
}

function isTabActive(tabId) {
  const el = document.getElementById(tabId);
  return Boolean(el && el.classList.contains("active"));
}

/* ==================== Navigation & Presets ==================== */

function initTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      switchTab(btn.dataset.tab);
    });
  });
}

function switchTab(tabId) {
  if (tabId !== "tab-md-fep") {
    stopMDTrajectoryPlayback();
  }
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabId);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === tabId);
  });
  if (tabId === "tab-docking") renderActive3DViewer();
  if (tabId === "tab-gen-adme") renderADMERadar();
  if (tabId === "tab-md-fep") renderMDAndFEPCharts();
  if (tabId === "tab-virtual-screen" && lastEnrichmentResult) renderEnrichmentROCChart(lastEnrichmentResult);
  if (tabId === "tab-biologics" && lastBiologicsReport) renderBiologicsAggChart(lastBiologicsReport);
}

function initPresetSelector() {
  const presetSel = document.getElementById("target-preset");
  const covResidueInput = document.getElementById("cov-residue");
  const covCheckbox = document.getElementById("chk-covdocker");

  const syncCovCheckbox = (resValue) => {
    if (!covCheckbox) return;
    covCheckbox.checked = Boolean((resValue || "").trim());
  };

  presetSel.addEventListener("change", (e) => {
    const p = PRESETS[e.target.value];
    if (!p) return;
    document.getElementById("pdb-id").value = p.pdb;
    covResidueInput.value = p.res;
    document.getElementById("seed-smiles").value = p.smiles;
    syncCovCheckbox(p.res);
  });

  covResidueInput.addEventListener("input", (e) => {
    syncCovCheckbox(e.target.value);
  });

  syncCovCheckbox(covResidueInput.value);
}

/* ==================== Safe 2D Molecule SVG Cache & Renderer ==================== */

function parseSafeSvgElement(svgText) {
  if (!svgText || typeof svgText !== "string") return null;
  try {
    const parser = new DOMParser();
    const doc = parser.parseFromString(svgText.trim(), "image/svg+xml");
    if (!doc || doc.querySelector("parsererror")) return null;
    const root = doc.documentElement;
    if (!root || root.tagName.toLowerCase() !== "svg") return null;
    const clean = document.importNode(root, true);
    clean.querySelectorAll("script, foreignObject").forEach((el) => el.remove());
    [clean, ...clean.querySelectorAll("*")].forEach((el) => {
      Array.from(el.attributes).forEach((attr) => {
        const attrName = attr.name.toLowerCase();
        if (
          attrName.startsWith("on") ||
          ((attrName === "href" || attrName === "xlink:href") && /^\s*javascript:/i.test(attr.value))
        ) {
          el.removeAttribute(attr.name);
        }
      });
    });
    return clean;
  } catch (_) {
    return null;
  }
}

async function fetchMolSvg(smiles, { width = 110, height = 68, darkMode = true } = {}) {
  const cleanSmiles = String(smiles || "").trim();
  if (!cleanSmiles) return null;
  const cacheKey = `${cleanSmiles}::${width}x${height}::${darkMode ? "dark" : "light"}`;

  if (molSvgCache.has(cacheKey)) {
    const hit = molSvgCache.get(cacheKey);
    molSvgCache.delete(cacheKey);
    molSvgCache.set(cacheKey, hit);
    return hit;
  }
  if (molSvgPending.has(cacheKey)) {
    return molSvgPending.get(cacheKey);
  }

  const reqPromise = (async () => {
    try {
      const res = await apiFetch("/api/utils/mol-svg", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          smiles: cleanSmiles,
          width,
          height,
          dark_mode: Boolean(darkMode),
        }),
      });
      const data = await res.json();
      const svg = typeof data?.svg === "string" ? data.svg : null;
      if (svg) {
        if (molSvgCache.size >= MAX_SVG_CACHE_SIZE) {
          const oldestKey = molSvgCache.keys().next().value;
          if (oldestKey !== undefined) molSvgCache.delete(oldestKey);
        }
        molSvgCache.set(cacheKey, svg);
      }
      return svg;
    } catch (_) {
      return null;
    } finally {
      molSvgPending.delete(cacheKey);
    }
  })();

  molSvgPending.set(cacheKey, reqPromise);
  return reqPromise;
}

function mountMolSvgThumb(container, smiles, opts = {}) {
  if (!container) return;
  container.replaceChildren();
  const clean = String(smiles || "").trim();
  if (!clean) {
    container.textContent = "-";
    return;
  }
  container.textContent = "載入中...";
  fetchMolSvg(clean, opts).then((svgText) => {
    if (!container.isConnected) return;
    const svgEl = parseSafeSvgElement(svgText);
    container.replaceChildren();
    if (svgEl) {
      container.appendChild(svgEl);
    } else {
      container.textContent = "N/A";
    }
  });
}

/* ==================== Sidebar: Online Target Fetch, PubChem, Ligand & Receptor Prep ==================== */

function initSidebarFetchAndPrep() {
  const fetchBtn = document.getElementById("btn-fetch-target");
  if (fetchBtn) {
    fetchBtn.addEventListener("click", fetchExternalTargetStructure);
  }

  const pubchemBtn = document.getElementById("btn-pubchem-lookup");
  const pubchemInput = document.getElementById("pubchem-query");
  if (pubchemBtn) {
    pubchemBtn.addEventListener("click", lookupPubChemSmiles);
  }
  if (pubchemInput) {
    pubchemInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        lookupPubChemSmiles();
      }
    });
  }

  const prepLigBtn = document.getElementById("btn-prep-ligand");
  if (prepLigBtn) {
    prepLigBtn.addEventListener("click", runLigandPrepAndPreview);
  }

  const previewSvgBtn = document.getElementById("btn-preview-seed-svg");
  if (previewSvgBtn) {
    previewSvgBtn.addEventListener("click", previewSeed2DStructure);
  }

  const prepRecBtn = document.getElementById("btn-prep-receptor");
  if (prepRecBtn) {
    prepRecBtn.addEventListener("click", () => runReceptorPrepPreview(false));
  }

  const prepRecApplyBtn = document.getElementById("btn-prep-receptor-apply");
  if (prepRecApplyBtn) {
    prepRecApplyBtn.addEventListener("click", () => runReceptorPrepPreview(true));
  }
}

async function fetchExternalTargetStructure() {
  const btn = document.getElementById("btn-fetch-target");
  const source = document.getElementById("fetch-target-source")?.value || "rcsb";
  const rawId = (document.getElementById("fetch-target-id")?.value || "").trim() ||
    (document.getElementById("pdb-id")?.value || "").trim();
  const statusEl = document.getElementById("fetch-target-status");

  if (!rawId) {
    showStatusBanner("請輸入 RCSB PDB ID（如 6OIM）或 AlphaFold UniProt ID（如 P01116）。", "error");
    return;
  }

  btn.disabled = true;
  btn.textContent = "抓取中...";
  if (statusEl) statusEl.textContent = "連線下載結構...";
  try {
    const res = await apiFetch("/api/targets/fetch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source, identifier: rawId, save: true }),
    });
    const data = await res.json();
    const resolvedId = String(data.pdb_id || rawId).trim().toUpperCase();

    const pdbInput = document.getElementById("pdb-id");
    if (pdbInput) pdbInput.value = resolvedId;
    const pocketPdbInput = document.getElementById("pocket-pdb-id");
    if (pocketPdbInput) pocketPdbInput.value = resolvedId;
    const redockPdbInput = document.getElementById("redock-pdb-id");
    if (redockPdbInput && source === "rcsb") redockPdbInput.value = resolvedId;

    if (typeof data.pdb_content === "string" && data.pdb_content.trim()) {
      fullReceptorPdbCache.set(resolvedId, data.pdb_content);
    }

    appliedCustomPocket = null;
    const badge = document.getElementById("applied-pocket-badge");
    if (badge) {
      badge.textContent = `已線上抓取 ${String(data.source || source).toUpperCase()} 結構 ${resolvedId}（${data.atom_count ?? 0} ATOM，已存至靶點庫）`;
      badge.classList.remove("hidden");
    }
    if (statusEl) {
      statusEl.textContent = `已載入 ${resolvedId} (${data.atom_count ?? 0} ATOM)`;
    }
    showStatusBanner(`成功從 ${String(data.source || source).toUpperCase()} 抓取結構 ${resolvedId}（${data.atom_count ?? 0} ATOM）。`, "success");
    if (isTabActive("tab-docking")) {
      currentPosePdbId = resolvedId;
      renderActive3DViewer();
    }
  } catch (err) {
    if (statusEl) statusEl.textContent = "抓取失敗";
    if (!err.message.includes("401")) {
      showStatusBanner(`線上抓取結構失敗：${err.message}`, "error");
    }
  } finally {
    btn.disabled = false;
    btn.textContent = "線上抓取結構";
  }
}

async function lookupPubChemSmiles() {
  const btn = document.getElementById("btn-pubchem-lookup");
  const query = (document.getElementById("pubchem-query")?.value || "").trim();
  const statusEl = document.getElementById("pubchem-status");

  if (!query) {
    showStatusBanner("請輸入欲查詢的藥物名稱（例如 Sotorasib 或 Osimertinib）。", "error");
    return;
  }

  btn.disabled = true;
  btn.textContent = "查詢中...";
  if (statusEl) statusEl.textContent = "查詢 PubChem...";
  try {
    const res = await apiFetch(`/api/utils/pubchem?query=${encodeURIComponent(query)}`);
    const data = await res.json();
    const smi = data.smiles || data.canonical_smiles || "";
    const seedEl = document.getElementById("seed-smiles");
    if (seedEl && smi) seedEl.value = smi;
    const pharmaRefEl = document.getElementById("pharma-ref-smiles");
    if (pharmaRefEl && smi) pharmaRefEl.value = smi;

    if (statusEl) {
      const mwTxt = data.mw != null ? ` · MW ${data.mw}` : "";
      statusEl.textContent = `CID ${data.cid ?? "-"} · ${data.formula || ""}${mwTxt}`;
    }
    showStatusBanner(`已從 PubChem 帶入「${data.name || query}」(CID ${data.cid ?? "-"}) 之 SMILES。`, "success");
    await previewSeed2DStructure();
  } catch (err) {
    if (statusEl) statusEl.textContent = "查無結果";
    if (!err.message.includes("401")) {
      showStatusBanner(`PubChem 查詢失敗：${err.message}`, "error");
    }
  } finally {
    btn.disabled = false;
    btn.textContent = "查 SMILES";
  }
}

async function previewSeed2DStructure() {
  const smiles = (document.getElementById("seed-smiles")?.value || "").trim();
  const previewWrap = document.getElementById("seed-prep-preview");
  const svgBox = document.getElementById("seed-svg-box");
  const infoBox = document.getElementById("seed-prep-info");
  if (!smiles) {
    showStatusBanner("請先輸入 Seed SMILES。", "error");
    return;
  }
  if (previewWrap) previewWrap.classList.remove("hidden");
  if (svgBox) {
    mountMolSvgThumb(svgBox, smiles, { width: 220, height: 130, darkMode: true });
  }
  if (infoBox && !infoBox.hasChildNodes()) {
    const row = document.createElement("div");
    row.className = "prep-row muted-label";
    row.textContent = "2D 結構預覽已更新（可點擊 Ligand Prep 執行 pH 7.4 標準化）。";
    infoBox.appendChild(row);
  }
}

async function runLigandPrepAndPreview() {
  const btn = document.getElementById("btn-prep-ligand");
  const smiles = (document.getElementById("seed-smiles")?.value || "").trim();
  const enumStereo = Boolean(document.getElementById("chk-prep-stereoisomers")?.checked);
  const previewWrap = document.getElementById("seed-prep-preview");
  const svgBox = document.getElementById("seed-svg-box");
  const infoBox = document.getElementById("seed-prep-info");

  if (!smiles) {
    showStatusBanner("請先輸入 Seed SMILES 再執行 Ligand Prep。", "error");
    return;
  }

  btn.disabled = true;
  btn.textContent = "前處理中...";
  try {
    const res = await apiFetch("/api/utils/prep-ligand", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        smiles,
        ph: 7.4,
        enumerate_stereoisomers: enumStereo,
        max_isomers: 8,
      }),
    });
    const data = await res.json();
    if (previewWrap) previewWrap.classList.remove("hidden");

    const displaySmiles = data.protonated_smiles || data.tautomer_smiles || data.standardized_smiles || smiles;
    if (svgBox) {
      mountMolSvgThumb(svgBox, displaySmiles, { width: 220, height: 130, darkMode: true });
    }

    if (infoBox) {
      infoBox.replaceChildren();
      const addLine = (label, codeVal) => {
        const div = document.createElement("div");
        div.className = "prep-row";
        div.appendChild(document.createTextNode(`${label}：`));
        const code = document.createElement("code");
        code.textContent = String(codeVal || "-");
        div.appendChild(code);
        infoBox.appendChild(div);
      };

      const charge = Number(data.formal_charge_ph74 ?? 0);
      const chargeLabel = `${charge > 0 ? "+" : ""}${charge}`;
      addLine("pH 7.4 形式電荷", chargeLabel);
      addLine("標準化 SMILES", data.standardized_smiles);
      addLine("質子化 SMILES", data.protonated_smiles);

      const changes = Array.isArray(data.changes) ? data.changes : [];
      const chgRow = document.createElement("div");
      chgRow.className = "prep-row muted-label";
      chgRow.textContent = changes.length > 0 ? `處理步驟：${changes.join("；")}` : "分子已處於標準中性/互變異構狀態。";
      infoBox.appendChild(chgRow);

      if (Array.isArray(data.stereoisomers) && data.stereoisomers.length > 0) {
        const isoRow = document.createElement("div");
        isoRow.className = "prep-row muted-label";
        isoRow.textContent = `列舉立體異構物：${data.stereoisomers.length} 個`;
        infoBox.appendChild(isoRow);
      }

      const actions = document.createElement("div");
      actions.className = "inline-actions";
      const applyProtBtn = document.createElement("button");
      applyProtBtn.type = "button";
      applyProtBtn.className = "btn-secondary btn-xs";
      applyProtBtn.textContent = "套用 pH 7.4 SMILES";
      applyProtBtn.addEventListener("click", () => {
        const seedEl = document.getElementById("seed-smiles");
        if (seedEl && data.protonated_smiles) seedEl.value = data.protonated_smiles;
        showStatusBanner("已將 pH 7.4 質子化 SMILES 套用至 Seed SMILES。", "info");
      });
      actions.appendChild(applyProtBtn);
      infoBox.appendChild(actions);
    }
    showStatusBanner("已完成 Ligand Prep (pH 7.4) 標準化與 2D 結構預覽。", "success");
  } catch (err) {
    if (!err.message.includes("401")) {
      showStatusBanner(`Ligand Prep 失敗：${err.message}`, "error");
    }
  } finally {
    btn.disabled = false;
    btn.textContent = "Ligand Prep (pH 7.4)";
  }
}

async function runReceptorPrepPreview(saveCleaned = false) {
  const panel = document.getElementById("receptor-prep-panel");
  const infoBox = document.getElementById("receptor-prep-info");
  const btnPreview = document.getElementById("btn-prep-receptor");
  const btnApply = document.getElementById("btn-prep-receptor-apply");
  const pdbId = (document.getElementById("pdb-id")?.value || "").trim() || "6OIM";

  if (panel) panel.classList.remove("hidden");

  const chainsRaw = (document.getElementById("prep-rec-chains")?.value || "").trim();
  const chains = chainsRaw
    ? chainsRaw.split(",").map((c) => c.trim()).filter(Boolean)
    : null;
  const keepMetals = Boolean(document.getElementById("prep-rec-keep-metals")?.checked ?? true);
  const removeLigands = Boolean(document.getElementById("prep-rec-remove-ligands")?.checked ?? true);
  const waterDistRaw = parseFloat(document.getElementById("prep-rec-water-dist")?.value || "0");
  const waterDist = Number.isFinite(waterDistRaw) && waterDistRaw >= 0 ? waterDistRaw : 0;

  if (btnPreview) btnPreview.disabled = true;
  if (btnApply) btnApply.disabled = true;

  try {
    const cachedContent = fullReceptorPdbCache.get(pdbId.toUpperCase()) || null;
    const res = await apiFetch("/api/utils/prep-receptor", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pdb_id: pdbId,
        pdb_content: cachedContent,
        chains,
        keep_metals: keepMetals,
        keep_waters_within_a: waterDist,
        remove_ligands: removeLigands,
      }),
    });
    const data = await res.json();
    lastPrepReceptorData = data;

    if (infoBox) {
      infoBox.replaceChildren();
      const lines = [
        `可用鏈：${(data.available_chains || []).join(", ") || "-"}（保留：${(data.kept_chains || []).join(", ") || "-"}）`,
        `偵測金屬：${(data.detected_metals || []).join(", ") || "無"}`,
        `偵測配體：${(data.detected_ligands || []).join(", ") || "無"}`,
        `水分子：${data.water_count_before ?? 0} → 保留 ${data.water_count_kept ?? 0}`,
        `清洗後總原子數：${data.atom_count ?? 0}`,
      ];
      lines.forEach((txt) => {
        const div = document.createElement("div");
        div.className = "prep-row";
        div.textContent = txt;
        infoBox.appendChild(div);
      });
    }

    if (saveCleaned && data.cleaned_pdb) {
      const baseId = sanitizeCustomPdbId(data.pdb_id || pdbId);
      const cleanTargetId = baseId.endsWith("_CLEAN") ? baseId : `${baseId.slice(0, 26)}_CLEAN`;
      const upRes = await apiFetch("/api/targets/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          pdb_id: cleanTargetId,
          pdb_content: data.cleaned_pdb,
        }),
      });
      const uploaded = await upRes.json();
      const savedId = String(uploaded.pdb_id || cleanTargetId).toUpperCase();
      const pdbEl = document.getElementById("pdb-id");
      if (pdbEl) pdbEl.value = savedId;
      const pocketPdbEl = document.getElementById("pocket-pdb-id");
      if (pocketPdbEl) pocketPdbEl.value = savedId;
      fullReceptorPdbCache.set(savedId, data.cleaned_pdb);

      const badge = document.getElementById("applied-pocket-badge");
      if (badge) {
        badge.textContent = `已儲存清洗後受體 ${savedId}（${uploaded.atom_count ?? data.atom_count} ATOM）`;
        badge.classList.remove("hidden");
      }
      showStatusBanner(`已清洗並儲存受體結構 ${savedId}（${uploaded.atom_count ?? data.atom_count} ATOM）。`, "success");
    } else {
      showStatusBanner(`已完成受體 ${data.pdb_id || pdbId} 清理預覽（共 ${data.atom_count ?? 0} ATOM）。`, "info");
    }
  } catch (err) {
    if (!err.message.includes("401")) {
      showStatusBanner(`Receptor Prep 失敗：${err.message}`, "error");
    }
  } finally {
    if (btnPreview) btnPreview.disabled = false;
    if (btnApply) btnApply.disabled = false;
  }
}

/* ==================== Auth & Secure Fetch ==================== */

function getStoredToken() {
  return localStorage.getItem("webui_access_token") || "";
}

function showAuthModal(errMsg = "") {
  const modal = document.getElementById("auth-modal");
  if (!modal) return;
  document.getElementById("auth-error").textContent = errMsg;
  modal.classList.remove("hidden");
}

function hideAuthModal() {
  const modal = document.getElementById("auth-modal");
  if (modal) modal.classList.add("hidden");
}

async function extractErrorDetail(res) {
  try {
    const clone = res.clone();
    const contentType = clone.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      const errData = await clone.json();
      if (typeof errData.detail === "string") {
        return errData.detail;
      }
      if (Array.isArray(errData.detail)) {
        return errData.detail
          .map((item) => {
            if (typeof item === "string") return item;
            const loc = Array.isArray(item.loc) ? item.loc.slice(-1)[0] : "";
            return loc ? `${loc}: ${item.msg}` : (item.msg || JSON.stringify(item));
          })
          .join("；");
      }
      if (errData.detail) {
        return JSON.stringify(errData.detail);
      }
      if (errData.message) {
        return errData.message;
      }
    }
    const text = (await res.clone().text()).trim();
    if (text) return text.slice(0, 300);
  } catch (_) {
    // ignore parse failures
  }
  return res.statusText || "Request failed";
}

async function apiFetch(url, options = {}) {
  const headers = { ...(options.headers || {}) };
  const token = getStoredToken();
  if (token) headers["Authorization"] = `Bearer ${token}`;

  const res = await fetch(url, { ...options, headers });
  if (res.status === 401) {
    showAuthModal("存取密碼無效或尚未驗證，請重新輸入。");
    const err = new Error("Unauthorized (401)");
    err.status = 401;
    throw err;
  }
  if (!res.ok) {
    const detail = await extractErrorDetail(res);
    let msg = `HTTP ${res.status}: ${detail}`;
    if (res.status === 422) {
      msg = `資料格式或參數驗證失敗 (422)：${detail}`;
    } else if (res.status === 503) {
      msg = `伺服器目前運算負載較高，請稍候重試 (503)：${detail}`;
    }
    const err = new Error(msg);
    err.status = res.status;
    err.detail = detail;
    throw err;
  }
  return res;
}

function initAuthModal() {
  const resetBtn = document.getElementById("btn-reset-token");
  if (resetBtn) {
    resetBtn.addEventListener("click", async () => {
      localStorage.removeItem("webui_access_token");
      hideStatusBanner();
      const authed = await loadHealth();
      if (!authed) {
        showAuthModal("已清除本機 Access Token，請重新驗證以繼續使用。");
      } else {
        showStatusBanner("已清除本機儲存的 Access Token。", "info");
      }
    });
  }

  const form = document.getElementById("auth-form");
  if (!form) return;
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const tokenInput = document.getElementById("auth-token-input");
    const candidate = tokenInput.value.trim();
    try {
      const res = await fetch("/api/auth/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token: candidate }),
      });
      if (!res.ok) {
        const detail = await extractErrorDetail(res);
        document.getElementById("auth-error").textContent = `驗證錯誤 (${res.status}): ${detail}`;
        return;
      }
      const data = await res.json();
      if (data.valid) {
        localStorage.setItem("webui_access_token", candidate);
        tokenInput.value = "";
        hideAuthModal();
        hideStatusBanner();
        const authed = await loadHealth();
        if (authed) {
          await Promise.all([
            loadLlmModels(),
            loadRunsHistory({ autoLoadLatest: !latestReport }),
          ]);
        }
      } else {
        document.getElementById("auth-error").textContent = "密碼錯誤，請再試一次。";
      }
    } catch (err) {
      document.getElementById("auth-error").textContent = "驗證失敗: " + err.message;
    }
  });
}

async function loadHealth() {
  const bBio = document.getElementById("badge-bionemo");
  const bCla = document.getElementById("badge-claude");
  const capDiv = document.getElementById("capability-list");
  try {
    const headers = {};
    const token = getStoredToken();
    if (token) headers["Authorization"] = `Bearer ${token}`;

    const res = await fetch("/api/health", { headers });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const data = await res.json();
    authRequiredState = Boolean(data.auth_required);

    const isAuthed = !authRequiredState || (data.authenticated !== undefined ? Boolean(data.authenticated) : Boolean(token));
    if (!isAuthed) {
      bBio.textContent = "BioNeMo: 待驗證";
      bBio.className = "badge fallback";
      bCla.textContent = "Claude: 待驗證";
      bCla.className = "badge fallback";
      capDiv.replaceChildren();
      const span = document.createElement("span");
      span.className = "cap-tag no";
      span.textContent = "請先通過遠端 Access Token 驗證";
      capDiv.appendChild(span);

      const errHint = token ? "本機儲存的 Access Token 無效或已變更，請重新輸入。" : "";
      showAuthModal(errHint);
      return false;
    }

    bBio.textContent = data.bionemo_nim_configured ? "BioNeMo NIM: Live" : "BioNeMo: Local Open-Source Mode";
    bBio.className = "badge " + (data.bionemo_nim_configured ? "online" : "fallback");
    bCla.textContent = data.anthropic_live_configured ? "Claude: Live API" : "Claude: Local Orchestrator";
    bCla.className = "badge " + (data.anthropic_live_configured ? "online" : "fallback");

    capDiv.replaceChildren();
    const pkgs = data.capabilities?.packages || {};
    const bins = data.capabilities?.binaries || {};
    const items = { ...pkgs, ...bins };
    Object.entries(items).forEach(([k, v]) => {
      const span = document.createElement("span");
      span.className = `cap-tag ${v ? "yes" : "no"}`;
      span.textContent = `${k}: ${v ? "Ready" : "Fallback/Docker"}`;
      capDiv.appendChild(span);
    });
    return true;
  } catch (err) {
    console.error("Health check failed:", err);
    showStatusBanner(`後端健康檢查連線失敗: ${err.message}`, "error");
    return false;
  }
}

/* ==================== History Runs Persistence ==================== */

function initHistoryControls() {
  const histSel = document.getElementById("run-history-select");
  const refreshBtn = document.getElementById("btn-refresh-runs");
  if (histSel) {
    histSel.addEventListener("change", async () => {
      const runId = histSel.value;
      if (!runId) return;
      await loadRunById(runId);
    });
  }
  if (refreshBtn) {
    refreshBtn.addEventListener("click", () => {
      loadRunsHistory({ autoLoadLatest: false, selectRunId: latestReport?.run_id || null });
    });
  }
}

function formatRunTimestamp(isoText) {
  if (!isoText) return "";
  try {
    const dt = new Date(isoText);
    if (Number.isNaN(dt.getTime())) return String(isoText).slice(0, 16);
    const pad = (n) => String(n).padStart(2, "0");
    return `${dt.getMonth() + 1}/${pad(dt.getDate())} ${pad(dt.getHours())}:${pad(dt.getMinutes())}`;
  } catch (_) {
    return String(isoText).slice(0, 16);
  }
}

function syncCompareSelectors(runs) {
  const selA = document.getElementById("compare-run-a");
  const selB = document.getElementById("compare-run-b");
  if (!selA || !selB) return;
  const prevA = selA.value;
  const prevB = selB.value;
  [selA, selB].forEach((sel, sIdx) => {
    sel.replaceChildren();
    if (!runs || runs.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "尚無紀錄";
      sel.appendChild(opt);
      return;
    }
    runs.forEach((run) => {
      const opt = document.createElement("option");
      opt.value = run.run_id;
      const tName = run.target_name || run.project_name || "Run";
      const pdb = run.pdb_id ? ` (${run.pdb_id})` : "";
      const sc = run.top_lead_score != null ? ` · ${run.top_lead_score}` : "";
      opt.textContent = `${tName}${pdb}${sc} [${run.run_id}]`;
      sel.appendChild(opt);
    });
    const wanted = sIdx === 0 ? prevA : prevB;
    if (wanted && runs.some((r) => r.run_id === wanted)) {
      sel.value = wanted;
    } else if (runs.length > sIdx) {
      sel.value = runs[sIdx].run_id;
    }
  });
}

async function loadRunsHistory({ autoLoadLatest = false, selectRunId = null } = {}) {
  const histSel = document.getElementById("run-history-select");
  if (!histSel) return;
  try {
    const res = await apiFetch("/api/runs");
    const data = await res.json();
    const runs = Array.isArray(data) ? data : (data.runs || []);

    histSel.replaceChildren();
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = runs.length > 0
      ? `-- 選擇歷史實驗 (${runs.length} 筆) --`
      : "尚無歷史實驗紀錄";
    histSel.appendChild(placeholder);

    runs.forEach((run) => {
      const opt = document.createElement("option");
      opt.value = run.run_id;
      const targetPart = run.target_name || run.project_name || "Run";
      const pdbPart = run.pdb_id ? ` (${run.pdb_id})` : "";
      const timePart = formatRunTimestamp(run.created_at);
      const scorePart = run.top_lead_score != null ? ` · Top ${run.top_lead_score}` : "";
      opt.textContent = `${targetPart}${pdbPart} · ${timePart}${scorePart} [${run.run_id}]`;
      histSel.appendChild(opt);
    });

    syncCompareSelectors(runs);

    const targetSelectId = selectRunId || (autoLoadLatest && runs.length > 0 ? runs[0].run_id : null);
    if (targetSelectId) {
      histSel.value = targetSelectId;
    }

    if (autoLoadLatest && runs.length > 0 && !latestReport) {
      await loadRunById(runs[0].run_id);
    } else if (runs.length === 0 && !latestReport) {
      renderEmptyGuide();
    }
  } catch (err) {
    if (err.message.includes("401")) return;
    console.warn("Load history runs failed:", err);
    histSel.replaceChildren();
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "歷史實驗載入失敗";
    histSel.appendChild(opt);
    syncCompareSelectors([]);
    if (!latestReport) {
      renderEmptyGuide();
    }
  }
}

async function loadRunById(runId) {
  if (!runId) return;
  try {
    const res = await apiFetch(`/api/runs/${encodeURIComponent(runId)}`);
    const report = await res.json();
    latestReport = report;
    renderReport(latestReport);
    hideStatusBanner();
  } catch (err) {
    if (!err.message.includes("401")) {
      showStatusBanner(`無法載入實驗紀錄 ${runId}: ${err.message}`, "error");
    }
  }
}

function renderEmptyGuide() {
  const sarBox = document.getElementById("claude-sar-box");
  if (sarBox) {
    renderSafeMarkdown(
      sarBox,
      "### 歡迎使用 Open-Source Drug Discovery Workbench\n" +
      "- 目前尚無已保存的歷史實驗報告，系統不會在啟動時自動消耗計算資源。\n" +
      "- 請在左側設定目標靶點（預設 `KRAS-G12C` 或切換 `BCR-ABL` 等）、起始骨架 SMILES 與參數。\n" +
      "- 點擊右上角 **執行完整 5 階段管線**，或在右側 **AI 科學助手** 直接下達自然語言實驗指令。"
    );
  }
}

/* ==================== Pipeline Execution (Async Job Queue + Live Progress) ==================== */

function formatJobStageLabel(stage, pct, status) {
  const s = String(stage || "").toLowerCase();
  if (status === "completed" || s === "completed" || pct >= 100) return "5 階段管線運算完成";
  if (status === "cancelled" || s === "cancelled") return "管線運算已取消";
  if (status === "failed" || s === "failed") return "管線運算失敗";
  if (s === "queued" || pct <= 0) return "排隊中 · 等待工作執行緒";
  if (s.includes("gen") || pct < 28) return "階段 1/5 · 骨架生成 (Skeleton Gen)";
  if (s.includes("adme") || s.includes("screen") || pct < 50) return "階段 2/5 · 溶解度與 ADME 篩選";
  if (s.includes("dock") || pct < 74) return "階段 3/5 · 分子對接 (CovDocker / Vina)";
  if (s.includes("md") || pct < 90) return "階段 4/5 · OpenMM 分子動力學模擬";
  return "階段 5/5 · 自由能計算與 AI SAR 判讀";
}

function updatePipelineProgressUI(job) {
  const panel = document.getElementById("pipeline-progress-panel");
  const stageEl = document.getElementById("job-stage-label");
  const msgEl = document.getElementById("job-message-text");
  const pctEl = document.getElementById("job-progress-pct");
  const fillEl = document.getElementById("job-progress-fill");
  const cancelBtn = document.getElementById("btn-cancel-job");
  const stepsWrap = document.getElementById("job-stage-steps");
  if (!panel) return;

  const pct = Math.max(0, Math.min(100, Math.round(Number(job?.progress_pct ?? 0))));
  const status = String(job?.status || "running").toLowerCase();

  panel.classList.remove("hidden");
  panel.classList.toggle("completed", status === "completed");

  if (stageEl) stageEl.textContent = formatJobStageLabel(job?.stage, pct, status);
  if (msgEl) {
    const idPrefix = job?.job_id ? `[${job.job_id}] ` : "";
    msgEl.textContent = `${idPrefix}${job?.message || ""}`;
  }
  if (pctEl) pctEl.textContent = `${pct}%`;
  if (fillEl) fillEl.style.width = `${pct}%`;

  if (cancelBtn) {
    if (status === "completed" || status === "failed" || status === "cancelled") {
      cancelBtn.classList.add("hidden");
    } else {
      cancelBtn.classList.remove("hidden");
    }
  }

  if (stepsWrap) {
    const thresholds = [
      { step: 1, start: 1, doneAt: 28 },
      { step: 2, start: 28, doneAt: 50 },
      { step: 3, start: 50, doneAt: 74 },
      { step: 4, start: 74, doneAt: 90 },
      { step: 5, start: 90, doneAt: 100 },
    ];
    stepsWrap.querySelectorAll(".stage-step").forEach((chip) => {
      const stepNum = parseInt(chip.dataset.step || "0", 10);
      const t = thresholds.find((item) => item.step === stepNum);
      if (!t) return;
      const isDone = status === "completed" || pct >= t.doneAt;
      const isActive = !isDone && pct >= t.start && pct < t.doneAt;
      chip.classList.toggle("done", isDone);
      chip.classList.toggle("active", isActive);
    });
  }
}

function resetPipelineRunControls({ hidePanel = false } = {}) {
  if (pipelinePollTimer) {
    clearTimeout(pipelinePollTimer);
    pipelinePollTimer = null;
  }
  activePipelineJobId = null;
  pipelinePollErrorCount = 0;

  const btn = document.getElementById("btn-run-pipeline");
  if (btn) {
    btn.disabled = false;
    btn.textContent = "執行完整 5 階段管線";
  }
  const cancelBtn = document.getElementById("btn-cancel-job");
  if (cancelBtn) {
    cancelBtn.disabled = false;
    cancelBtn.textContent = "取消運算";
  }
  if (hidePanel) {
    const panel = document.getElementById("pipeline-progress-panel");
    if (panel) {
      panel.classList.add("hidden");
      panel.classList.remove("completed");
    }
  }
}

async function pollPipelineJob(jobId) {
  if (!jobId || activePipelineJobId !== jobId) return;

  try {
    const res = await apiFetch(`/api/jobs/${encodeURIComponent(jobId)}`);
    const job = await res.json();
    if (activePipelineJobId !== jobId) return;

    pipelinePollErrorCount = 0;
    updatePipelineProgressUI(job);

    const status = String(job.status || "").toLowerCase();
    if (status === "completed") {
      resetPipelineRunControls({ hidePanel: false });
      if (job.result) {
        latestReport = job.result;
        renderReport(latestReport);
        showStatusBanner(
          `已完成 ${latestReport.project_name}（Run ID: ${latestReport.run_id}）5 階段管線計算。`,
          "success"
        );
        await loadRunsHistory({ autoLoadLatest: false, selectRunId: latestReport.run_id });
      } else {
        showStatusBanner(`背景任務 ${jobId} 已完成。`, "success");
      }
      if (pipelineHideTimer) clearTimeout(pipelineHideTimer);
      pipelineHideTimer = setTimeout(() => {
        if (!activePipelineJobId) {
          const panel = document.getElementById("pipeline-progress-panel");
          if (panel) {
            panel.classList.add("hidden");
            panel.classList.remove("completed");
          }
        }
      }, 4500);
      return;
    }

    if (status === "cancelled" || status === "canceled") {
      resetPipelineRunControls({ hidePanel: true });
      showStatusBanner(`已取消管線運算（Job ID: ${jobId}）。`, "info");
      return;
    }

    if (status === "failed" || status === "error") {
      resetPipelineRunControls({ hidePanel: true });
      showStatusBanner(`管線執行失敗：${job.error || job.message || "未知錯誤"}`, "error");
      return;
    }

    pipelinePollTimer = setTimeout(() => pollPipelineJob(jobId), 1500);
  } catch (err) {
    if (activePipelineJobId !== jobId) return;
    if (err.status === 401 || err.message.includes("401")) {
      resetPipelineRunControls({ hidePanel: true });
      return;
    }
    if (err.status === 404) {
      resetPipelineRunControls({ hidePanel: true });
      showStatusBanner(`無法查詢背景任務 ${jobId}（可能已過期或伺服器重啟）。`, "error");
      return;
    }
    pipelinePollErrorCount += 1;
    if (pipelinePollErrorCount <= 3) {
      pipelinePollTimer = setTimeout(() => pollPipelineJob(jobId), 2000);
    } else {
      resetPipelineRunControls({ hidePanel: true });
      showStatusBanner(`輪詢管線進度失敗：${err.message}`, "error");
    }
  }
}

async function cancelActivePipelineJob() {
  const jobId = activePipelineJobId;
  if (!jobId) return;
  const cancelBtn = document.getElementById("btn-cancel-job");
  if (cancelBtn) {
    cancelBtn.disabled = true;
    cancelBtn.textContent = "取消中...";
  }
  try {
    const res = await apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
    });
    const data = await res.json();
    updatePipelineProgressUI({
      ...data,
      job_id: jobId,
      message: data.message || "正在中止目前計算階段...",
    });
    const st = String(data.status || "").toLowerCase();
    if (st === "cancelled" || st === "canceled") {
      resetPipelineRunControls({ hidePanel: true });
      showStatusBanner(`已取消管線運算（Job ID: ${jobId}）。`, "info");
    }
  } catch (err) {
    if (!err.message.includes("401")) {
      showStatusBanner(`取消運算請求失敗：${err.message}`, "error");
    }
    if (cancelBtn) {
      cancelBtn.disabled = false;
      cancelBtn.textContent = "取消運算";
    }
  }
}

async function runFullPipeline() {
  if (activePipelineJobId) {
    showStatusBanner("目前已有管線任務執行中，請等待完成或先點擊「取消運算」。", "info");
    return;
  }

  const btn = document.getElementById("btn-run-pipeline");
  const cancelBtn = document.getElementById("btn-cancel-job");
  btn.disabled = true;
  btn.textContent = "管線運算中...";
  hideStatusBanner();
  if (pipelineHideTimer) {
    clearTimeout(pipelineHideTimer);
    pipelineHideTimer = null;
  }
  if (cancelBtn) {
    cancelBtn.disabled = false;
    cancelBtn.textContent = "取消運算";
    cancelBtn.classList.remove("hidden");
  }

  const engines = [];
  if (document.getElementById("chk-covdocker").checked) engines.push("CovDocker");
  if (document.getElementById("chk-autodock").checked) engines.push("AutoDock-Vina");
  if (document.getElementById("chk-diffdock").checked) engines.push("BioNeMo-DiffDock");
  if (engines.length === 0) {
    engines.push("AutoDock-Vina");
    document.getElementById("chk-autodock").checked = true;
  }

  const covRes = document.getElementById("cov-residue").value.trim() || null;
  const numCandidates = parseInt(document.getElementById("num-candidates").value, 10);
  const admeMin = parseFloat(document.getElementById("adme-min").value);
  const minEsol = parseFloat(document.getElementById("min-esol-logs").value);
  const mdDuration = parseFloat(document.getElementById("md-duration").value);
  const mdTopK = parseInt(document.getElementById("md-top-k").value, 10);

  const currentPdbId = document.getElementById("pdb-id").value.trim();
  const targetPayload = {
    target_name: document.getElementById("target-preset").value,
    pdb_id: currentPdbId,
    covalent_residue: covRes,
  };
  if (appliedCustomPocket && Array.isArray(appliedCustomPocket.center) && appliedCustomPocket.center.length === 3) {
    targetPayload.binding_site_center = appliedCustomPocket.center;
    if (Array.isArray(appliedCustomPocket.box_size) && appliedCustomPocket.box_size.length === 3) {
      targetPayload.box_size = appliedCustomPocket.box_size;
    }
  }

  const payload = {
    project_name: `${document.getElementById("target-preset").value}-Run`,
    seed_smiles: document.getElementById("seed-smiles").value.trim(),
    target: targetPayload,
    generation_mode: document.getElementById("gen-mode").value,
    num_candidates: Number.isFinite(numCandidates) ? numCandidates : 6,
    adme_min_score: Number.isFinite(admeMin) ? admeMin : 45,
    min_esol_logs: Number.isFinite(minEsol) ? minEsol : -6.5,
    docking_engines: engines,
    md_duration_ns: Number.isFinite(mdDuration) ? mdDuration : 50,
    md_top_k: Number.isFinite(mdTopK) ? mdTopK : 3,
    execution_mode: document.getElementById("execution-mode").value,
    use_bionemo_nim: document.getElementById("chk-bionemo-nim")?.checked ?? true,
    ask_claude_analysis: document.getElementById("chk-claude-analysis")?.checked ?? true,
    llm_provider: document.getElementById("llm-provider-select")?.value || "auto",
    local_model: document.getElementById("local-model-select")?.value || null,
  };

  updatePipelineProgressUI({
    status: "queued",
    stage: "queued",
    progress_pct: 0,
    message: "正在送出背景任務請求...",
  });

  try {
    const res = await apiFetch("/api/jobs/pipeline", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const job = await res.json();
    if (!job || !job.job_id) {
      throw new Error("後端未回傳有效的 job_id");
    }

    activePipelineJobId = job.job_id;
    pipelinePollErrorCount = 0;
    updatePipelineProgressUI(job);

    const initStatus = String(job.status || "").toLowerCase();
    if (initStatus === "completed" || initStatus === "failed" || initStatus === "cancelled") {
      await pollPipelineJob(job.job_id);
    } else {
      pipelinePollTimer = setTimeout(() => pollPipelineJob(job.job_id), 1500);
    }
  } catch (err) {
    resetPipelineRunControls({ hidePanel: true });
    if (!err.message.includes("401")) {
      showStatusBanner(`啟動管線背景任務失敗：${err.message}`, "error");
    }
  }
}

/* ==================== Overview: Export, Delete, MPO Sliders, SAR R-Group/MMP, Run Compare ==================== */

function initOverviewActions() {
  const exportHtmlBtn = document.getElementById("btn-export-html");
  const exportPymolBtn = document.getElementById("btn-export-pymol");
  const deleteRunBtn = document.getElementById("btn-delete-run");

  if (exportHtmlBtn) exportHtmlBtn.addEventListener("click", exportCurrentRunHtml);
  if (exportPymolBtn) exportPymolBtn.addEventListener("click", exportCurrentRunPymol);
  if (deleteRunBtn) deleteRunBtn.addEventListener("click", deleteCurrentRun);

  const sliderMap = [
    ["mpo-w-affinity", "mpo-val-affinity"],
    ["mpo-w-adme", "mpo-val-adme"],
    ["mpo-w-md", "mpo-val-md"],
    ["mpo-w-solubility", "mpo-val-solubility"],
    ["mpo-w-bbb", "mpo-val-bbb"],
    ["mpo-w-herg", "mpo-val-herg"],
  ];
  sliderMap.forEach(([sliderId, valId]) => {
    const slider = document.getElementById(sliderId);
    const valEl = document.getElementById(valId);
    if (slider && valEl) {
      slider.addEventListener("input", () => {
        valEl.textContent = slider.value;
      });
    }
  });

  const resetMpoBtn = document.getElementById("btn-mpo-reset");
  if (resetMpoBtn) {
    resetMpoBtn.addEventListener("click", () => {
      const defaults = {
        "mpo-w-affinity": 40,
        "mpo-w-adme": 25,
        "mpo-w-md": 20,
        "mpo-w-solubility": 5,
        "mpo-w-bbb": 5,
        "mpo-w-herg": 5,
      };
      sliderMap.forEach(([sliderId, valId]) => {
        const s = document.getElementById(sliderId);
        const v = document.getElementById(valId);
        if (s && defaults[sliderId] !== undefined) s.value = String(defaults[sliderId]);
        if (v && s) v.textContent = s.value;
      });
    });
  }

  const rerankBtn = document.getElementById("btn-mpo-rerank");
  if (rerankBtn) rerankBtn.addEventListener("click", runMpoRerank);

  const sarBtn = document.getElementById("btn-run-sar-mmp");
  if (sarBtn) sarBtn.addEventListener("click", runSarMmpAnalysis);

  const cmpBtn = document.getElementById("btn-compare-runs");
  if (cmpBtn) cmpBtn.addEventListener("click", runCompareRuns);
}

function updateOverviewRunButtons() {
  const hasRun = Boolean(latestReport && latestReport.run_id);
  const htmlBtn = document.getElementById("btn-export-html");
  const pmlBtn = document.getElementById("btn-export-pymol");
  const delBtn = document.getElementById("btn-delete-run");
  if (htmlBtn) htmlBtn.disabled = !hasRun;
  if (pmlBtn) pmlBtn.disabled = !hasRun;
  if (delBtn) delBtn.disabled = !hasRun;
}

async function exportCurrentRunHtml() {
  const runId = latestReport?.run_id;
  if (!runId) return;
  const btn = document.getElementById("btn-export-html");
  if (btn) btn.disabled = true;
  try {
    const res = await apiFetch(`/api/runs/${encodeURIComponent(runId)}/export/html`);
    const htmlContent = await res.text();
    downloadBlobFile(htmlContent, `${runId}_report.html`, "text/html;charset=utf-8;");
    showStatusBanner(`已匯出 HTML 完整科學報告 (${runId}_report.html)。`, "success");
  } catch (err) {
    if (!err.message.includes("401")) {
      showStatusBanner(`匯出 HTML 報告失敗：${err.message}`, "error");
    }
  } finally {
    updateOverviewRunButtons();
  }
}

async function exportCurrentRunPymol() {
  const runId = latestReport?.run_id;
  if (!runId) return;
  const btn = document.getElementById("btn-export-pymol");
  if (btn) btn.disabled = true;
  try {
    const poseParam = currentPoseMeta?.pose_id
      ? `?pose_id=${encodeURIComponent(currentPoseMeta.pose_id)}`
      : "";
    const res = await apiFetch(`/api/runs/${encodeURIComponent(runId)}/export/pymol${poseParam}`);
    const pmlText = await res.text();
    downloadBlobFile(pmlText, `${runId}.pml`, "text/plain;charset=utf-8;");
    showStatusBanner(`已匯出 PyMOL 視覺化腳本 (${runId}.pml)。`, "success");
  } catch (err) {
    if (!err.message.includes("401")) {
      showStatusBanner(`匯出 PyMOL 腳本失敗：${err.message}`, "error");
    }
  } finally {
    updateOverviewRunButtons();
  }
}

async function deleteCurrentRun() {
  const runId = latestReport?.run_id;
  if (!runId) return;
  if (!window.confirm(`確定要永久刪除實驗紀錄 ${runId} 嗎？此動作無法復原。`)) {
    return;
  }
  const btn = document.getElementById("btn-delete-run");
  if (btn) btn.disabled = true;
  try {
    await apiFetch(`/api/runs/${encodeURIComponent(runId)}`, { method: "DELETE" });
    latestReport = null;
    clearRenderedWorkspace();
    showStatusBanner(`已刪除實驗紀錄 ${runId}。`, "info");
    await loadRunsHistory({ autoLoadLatest: true });
  } catch (err) {
    if (!err.message.includes("401")) {
      showStatusBanner(`刪除實驗紀錄失敗：${err.message}`, "error");
    }
  } finally {
    updateOverviewRunButtons();
  }
}

function clearRenderedWorkspace() {
  ["kpi-generated", "kpi-adme", "kpi-docked", "kpi-md", "kpi-fep"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.textContent = "-";
  });
  const metaLabel = document.getElementById("run-meta-label");
  if (metaLabel) metaLabel.textContent = "";
  const leadBody = document.querySelector("#lead-table tbody");
  if (leadBody) leadBody.replaceChildren();
  const genBody = document.querySelector("#gen-table tbody");
  if (genBody) genBody.replaceChildren();
  const admeBody = document.querySelector("#adme-table tbody");
  if (admeBody) admeBody.replaceChildren();
  renderEmptyGuide();
  updateOverviewRunButtons();
}

async function runMpoRerank() {
  const leads = latestReport?.lead_ranking || [];
  if (leads.length === 0) {
    showStatusBanner("目前尚無先導化合物數據，請先執行管線或載入歷史實驗。", "info");
    return;
  }
  const btn = document.getElementById("btn-mpo-rerank");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "重排中...";
  }
  const weights = {
    affinity: parseFloat(document.getElementById("mpo-w-affinity")?.value || "40"),
    adme: parseFloat(document.getElementById("mpo-w-adme")?.value || "25"),
    md: parseFloat(document.getElementById("mpo-w-md")?.value || "20"),
    solubility: parseFloat(document.getElementById("mpo-w-solubility")?.value || "5"),
    bbb: parseFloat(document.getElementById("mpo-w-bbb")?.value || "5"),
    herg_safety: parseFloat(document.getElementById("mpo-w-herg")?.value || "5"),
  };
  try {
    const res = await apiFetch("/api/modules/mpo-rank", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        leads,
        adme_results: latestReport?.adme_results || null,
        weights,
      }),
    });
    const data = await res.json();
    if (Array.isArray(data.leads)) {
      latestReport.lead_ranking = data.leads;
      renderLeadTable(latestReport.lead_ranking);
      showStatusBanner(`已依自訂 MPO 權重重新排序 ${data.leads.length} 個先導化合物。`, "success");
    }
  } catch (err) {
    if (!err.message.includes("401")) {
      showStatusBanner(`MPO 重排失敗：${err.message}`, "error");
    }
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "依 MPO 權重重排";
    }
  }
}

function collectSarMmpMolecules() {
  const byId = new Map();
  const admeMap = new Map();
  (latestReport?.adme_results || []).forEach((a) => {
    if (a.mol_id) admeMap.set(a.mol_id, a);
  });

  (latestReport?.lead_ranking || []).forEach((lead) => {
    const adme = admeMap.get(lead.mol_id);
    byId.set(lead.mol_id, {
      mol_id: lead.mol_id,
      smiles: lead.smiles,
      dg_fep_kcal: lead.dg_fep_kcal,
      adme_score: lead.adme_score ?? adme?.adme_score,
      esol_logs: lead.esol_logs ?? adme?.esol_logs,
      docking_kcal: lead.covdocker_kcal ?? lead.autodock_kcal,
    });
  });

  (latestReport?.generated_molecules || []).forEach((m) => {
    if (!m.smiles) return;
    if (byId.has(m.mol_id)) return;
    const adme = admeMap.get(m.mol_id);
    byId.set(m.mol_id, {
      mol_id: m.mol_id,
      smiles: m.smiles,
      adme_score: adme?.adme_score,
      esol_logs: adme?.esol_logs,
    });
  });

  return Array.from(byId.values()).filter((item) => item.smiles);
}

async function runSarMmpAnalysis() {
  const molecules = collectSarMmpMolecules();
  if (molecules.length === 0) {
    showStatusBanner("目前報告無可分析的分子列表，請先執行 5 階段管線或載入歷史實驗。", "info");
    return;
  }
  const btn = document.getElementById("btn-run-sar-mmp");
  const coreSmiles = (document.getElementById("sar-core-smiles")?.value || "").trim() || null;
  if (btn) {
    btn.disabled = true;
    btn.textContent = "分析中...";
  }
  try {
    const res = await apiFetch("/api/modules/sar-mmp", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        molecules,
        core_smiles: coreSmiles,
        max_pairs: 30,
      }),
    });
    const data = await res.json();
    renderSarMmpResults(data);
    showStatusBanner(
      `已完成 R-Group 拆解與 MMP 分析（配對 ${(data.mmps || []).length} 組 Matched Molecular Pairs）。`,
      "success"
    );
  } catch (err) {
    if (!err.message.includes("401")) {
      showStatusBanner(`SAR R-Group / MMP 分析失敗：${err.message}`, "error");
    }
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "執行 R-Group & MMP 分析";
    }
  }
}

function renderSarMmpResults(data) {
  const wrap = document.getElementById("sar-mmp-results");
  const statusEl = document.getElementById("sar-mmp-status");
  const coreSvgBox = document.getElementById("sar-core-svg");
  const coreMeta = document.getElementById("sar-core-meta");
  const rgTable = document.getElementById("sar-rgroup-table");
  const mmpTbody = document.querySelector("#sar-mmp-table tbody");

  if (wrap) wrap.classList.remove("hidden");
  const rgroup = data?.rgroup || {};
  const mmps = data?.mmps || [];
  const rCols = rgroup.r_columns || [];
  const rows = rgroup.rows || [];

  if (statusEl) {
    statusEl.textContent = `已解析 ${rows.length} 個分子 · 偵測 ${(rCols || []).length} 個 R 取代基位置 · ${mmps.length} 組 MMP`;
  }

  if (coreSvgBox) {
    if (rgroup.core_smiles && !rgroup.core_smiles.includes("#")) {
      mountMolSvgThumb(coreSvgBox, rgroup.core_smiles, { width: 110, height: 68, darkMode: true });
    } else {
      coreSvgBox.replaceChildren();
      coreSvgBox.textContent = "Core";
    }
  }

  setMetricsPills(coreMeta, [
    { label: "共同核心 Core", value: rgroup.core_smiles || "(未推斷)" },
    { label: "取代位點", value: rCols.length > 0 ? rCols.join(", ") : "無" },
    { label: "未匹配數", value: rgroup.unmatched_count ?? 0 },
    { label: "MMP 配對數", value: mmps.length },
  ]);

  if (rgTable) {
    const theadRow = rgTable.querySelector("thead tr");
    const tbody = rgTable.querySelector("tbody");
    if (theadRow) {
      theadRow.replaceChildren();
      ["Mol ID", ...rCols, "ΔG FEP", "ADME"].forEach((colName) => {
        const th = document.createElement("th");
        th.textContent = colName;
        theadRow.appendChild(th);
      });
    }
    if (tbody) {
      tbody.replaceChildren();
      if (rows.length === 0) {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 3 + rCols.length;
        td.className = "muted-label";
        td.textContent = "無可顯示的 R-Group 資料。";
        tr.appendChild(td);
        tbody.appendChild(tr);
      } else {
        rows.forEach((row) => {
          const tr = document.createElement("tr");
          tr.appendChild(makeCell(row.mol_id, { bold: true }));
          rCols.forEach((col) => {
            const rgVal = row.matched ? (row.r_groups?.[col] || "[H]") : "未匹配";
            tr.appendChild(makeCell(rgVal, { className: "mono", title: rgVal }));
          });
          tr.appendChild(makeCell(row.dg_fep_kcal != null ? row.dg_fep_kcal : "-"));
          tr.appendChild(makeCell(row.adme_score != null ? row.adme_score : "-"));
          tbody.appendChild(tr);
        });
      }
    }
  }

  if (mmpTbody) {
    mmpTbody.replaceChildren();
    if (mmps.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 5;
      td.className = "muted-label";
      td.textContent = "此分子集合中未偵測到共享大核心的 1-2 cut Matched Molecular Pairs。";
      tr.appendChild(td);
      mmpTbody.appendChild(tr);
    } else {
      mmps.forEach((p) => {
        const tr = document.createElement("tr");
        tr.appendChild(makeCell(`${p.mol_id_a} → ${p.mol_id_b}`, { bold: true }));
        tr.appendChild(makeCell(p.transformation, { className: "mono", title: p.transformation }));
        const ddg = p.delta_dg_fep;
        tr.appendChild(
          ddg != null
            ? makeCell(`${ddg > 0 ? "+" : ""}${ddg.toFixed(2)}`, { tagClass: ddg < 0 ? "pass" : "warn" })
            : makeCell("-")
        );
        const dlogs = p.delta_esol_logs;
        tr.appendChild(
          dlogs != null
            ? makeCell(`${dlogs > 0 ? "+" : ""}${dlogs.toFixed(2)}`, { tagClass: dlogs > 0 ? "pass" : "warn" })
            : makeCell("-")
        );
        const dadme = p.delta_adme_score;
        tr.appendChild(
          dadme != null
            ? makeCell(`${dadme > 0 ? "+" : ""}${dadme.toFixed(1)}`, { tagClass: dadme > 0 ? "pass" : "warn" })
            : makeCell("-")
        );
        mmpTbody.appendChild(tr);
      });
    }
  }
}

async function runCompareRuns() {
  const runA = document.getElementById("compare-run-a")?.value || "";
  const runB = document.getElementById("compare-run-b")?.value || "";
  const box = document.getElementById("run-compare-result");
  if (!runA || !runB) {
    showStatusBanner("請先選擇 Run A 與 Run B 再執行跨次實驗比較。", "info");
    return;
  }
  if (runA === runB) {
    showStatusBanner("請選擇兩個不同的實驗 Run 進行比較。", "info");
    return;
  }
  const btn = document.getElementById("btn-compare-runs");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "比對中...";
  }
  try {
    const res = await apiFetch(
      `/api/runs/compare?run_a=${encodeURIComponent(runA)}&run_b=${encodeURIComponent(runB)}`
    );
    const data = await res.json();
    renderRunComparison(data);
  } catch (err) {
    if (box) box.textContent = `實驗比對失敗：${err.message}`;
    if (!err.message.includes("401")) {
      showStatusBanner(`跨次實驗比較失敗：${err.message}`, "error");
    }
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "比較兩次實驗";
    }
  }
}

function renderRunComparison(data) {
  const box = document.getElementById("run-compare-result");
  if (!box) return;
  box.replaceChildren();
  box.className = "";

  const pills = document.createElement("div");
  pills.className = "metrics-strip";
  pills.style.marginTop = "0";
  const fmtDelta = (v, unit = "") => (v == null ? "-" : `${v > 0 ? "+" : ""}${v}${unit}`);
  setMetricsPills(pills, [
    { label: "Top Score 差異 (B - A)", value: fmtDelta(data.delta_score) },
    { label: "ΔG FEP 差異", value: fmtDelta(data.delta_dg_fep, " kcal/mol") },
    { label: "ADME Score 差異", value: fmtDelta(data.delta_adme) },
    { label: "分子集合 Jaccard 相似度", value: `${((data.jaccard_similarity || 0) * 100).toFixed(1)}%` },
    { label: "共同分子數", value: (data.common_smiles || []).length },
  ]);
  box.appendChild(pills);

  const grid = document.createElement("div");
  grid.className = "compare-grid";

  const makeRunCard = (label, runInfo, topLead, cls) => {
    const card = document.createElement("div");
    card.className = `compare-card ${cls}`;
    const h4 = document.createElement("h4");
    h4.textContent = `${label}: ${runInfo?.run_id || "-"} (${runInfo?.target_name || "-"} · ${runInfo?.pdb_id || "-"})`;
    card.appendChild(h4);
    const lines = topLead
      ? [
          `Top-1 Lead: ${topLead.mol_id} (${topLead.warhead_type || "Non-covalent"})`,
          `Overall Score: ${topLead.overall_lead_score} · ADME: ${topLead.adme_score}`,
          `ΔG FEP: ${topLead.dg_fep_kcal} kcal/mol · Kd: ${topLead.predicted_kd_nm} nM`,
        ]
      : ["無 Top-1 Lead 資料"];
    lines.forEach((ln) => {
      const div = document.createElement("div");
      div.textContent = ln;
      card.appendChild(div);
    });
    return card;
  };

  grid.appendChild(makeRunCard("Run A", data.run_a, data.top_lead_a, "wt"));
  grid.appendChild(makeRunCard("Run B", data.run_b, data.top_lead_b, "mutant"));
  box.appendChild(grid);

  const funnelDiff = data.funnel_diff || {};
  const keys = Object.keys(funnelDiff);
  if (keys.length > 0) {
    const tableWrap = document.createElement("div");
    tableWrap.className = "table-wrap";
    tableWrap.style.marginTop = "8px";
    const tbl = document.createElement("table");
    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    ["漏斗階段", "Run A", "Run B", "差異 (B - A)"].forEach((h) => {
      const th = document.createElement("th");
      th.textContent = h;
      hr.appendChild(th);
    });
    thead.appendChild(hr);
    tbl.appendChild(thead);
    const tbody = document.createElement("tbody");
    keys.forEach((k) => {
      const entry = funnelDiff[k];
      const tr = document.createElement("tr");
      tr.appendChild(makeCell(k, { bold: true }));
      tr.appendChild(makeCell(entry.run_a));
      tr.appendChild(makeCell(entry.run_b));
      const d = entry.delta;
      tr.appendChild(makeCell(`${d > 0 ? "+" : ""}${d}`, { tagClass: d > 0 ? "pass" : (d < 0 ? "warn" : "info") }));
      tbody.appendChild(tr);
    });
    tbl.appendChild(tbody);
    tableWrap.appendChild(tbl);
    box.appendChild(tableWrap);
  }
}

/* ==================== Report Rendering (XSS-Safe DOM) ==================== */

function renderLeadTable(leads) {
  const leadBody = document.querySelector("#lead-table tbody");
  if (!leadBody) return;
  leadBody.replaceChildren();
  (leads || []).forEach((lead) => {
    const tr = document.createElement("tr");
    tr.title = `點擊檢視 ${lead.mol_id} 的對接構型與模擬圖表`;
    tr.appendChild(makeCell(`#${lead.rank}`, { bold: true }));
    tr.appendChild(makeCell(lead.mol_id));

    // 2D 結構縮圖欄
    const svgTd = document.createElement("td");
    svgTd.className = "mol-thumb-cell";
    const svgBox = document.createElement("div");
    svgBox.className = "mol-thumb-box";
    svgTd.appendChild(svgBox);
    tr.appendChild(svgTd);
    mountMolSvgThumb(svgBox, lead.smiles, { width: 110, height: 68, darkMode: true });

    tr.appendChild(
      lead.warhead_type
        ? makeCell(lead.warhead_type, { tagClass: "cov" })
        : makeCell("Non-covalent")
    );
    tr.appendChild(makeCell(lead.covdocker_kcal ?? "-"));
    tr.appendChild(makeCell(lead.autodock_kcal ?? "-"));
    tr.appendChild(makeCell(`${lead.adme_score} (${lead.esol_logs})`));
    tr.appendChild(makeCell(`${lead.md_ligand_rmsd_a} Å`));
    tr.appendChild(makeCell(lead.dg_fep_kcal, { bold: true }));
    tr.appendChild(makeCell(lead.predicted_kd_nm));
    tr.appendChild(
      makeCell(
        lead.kinact_ki_m_inv_s_inv != null
          ? Number(lead.kinact_ki_m_inv_s_inv).toLocaleString()
          : "-"
      )
    );

    const scoreText = lead.mpo_score != null
      ? `${lead.overall_lead_score} / MPO ${lead.mpo_score}`
      : String(lead.overall_lead_score);
    tr.appendChild(makeCell(scoreText, { tagClass: "pass" }));

    tr.addEventListener("click", () => focusCompound(lead.mol_id));
    leadBody.appendChild(tr);
  });
}

function renderReport(r) {
  if (!r || typeof r !== "object") return;
  const f = r.funnel_counts || {};
  document.getElementById("kpi-generated").textContent = f.generated ?? 0;
  document.getElementById("kpi-adme").textContent = `${f.adme_passed ?? 0} / ${f.adme_screened ?? 0}`;
  document.getElementById("kpi-docked").textContent = f.docked_poses ?? 0;
  document.getElementById("kpi-md").textContent = f.md_simulated ?? 0;
  document.getElementById("kpi-fep").textContent = f.free_energy_ranked ?? 0;

  const metaLabel = document.getElementById("run-meta-label");
  if (metaLabel) {
    const tName = r.target?.target_name || "";
    const pdb = r.target?.pdb_id ? `PDB ${r.target.pdb_id}` : "";
    const timeStr = formatRunTimestamp(r.created_at);
    metaLabel.textContent = [r.run_id, tName, pdb, timeStr].filter(Boolean).join(" · ");
  }
  updateOverviewRunButtons();

  // Lead ranking table (with 2D SVG thumbnails)
  renderLeadTable(r.lead_ranking || []);

  renderSafeMarkdown(document.getElementById("claude-sar-box"), r.claude_sar_summary || "");

  // Generative table (safe DOM nodes + 2D SVG thumbnails)
  const genBody = document.querySelector("#gen-table tbody");
  genBody.replaceChildren();
  (r.generated_molecules || []).forEach((m) => {
    const tr = document.createElement("tr");
    tr.appendChild(makeCell(m.mol_id));

    const svgTd = document.createElement("td");
    svgTd.className = "mol-thumb-cell";
    const svgBox = document.createElement("div");
    svgBox.className = "mol-thumb-box";
    svgTd.appendChild(svgBox);
    tr.appendChild(svgTd);
    mountMolSvgThumb(svgBox, m.smiles, { width: 100, height: 64, darkMode: true });

    tr.appendChild(makeCell(m.generation_mode));
    tr.appendChild(makeCell(m.warhead_type || "-"));
    tr.appendChild(makeCell(m.qed));
    tr.appendChild(makeCell(m.sa_score));
    tr.appendChild(makeCell(m.tanimoto_similarity));
    tr.appendChild(makeCell(m.smiles, { className: "mono", title: m.smiles }));
    genBody.appendChild(tr);
  });

  // ADME table & radar selector (safe DOM nodes)
  const admeBody = document.querySelector("#adme-table tbody");
  const admeSel = document.getElementById("adme-selector");
  admeBody.replaceChildren();
  if (admeSel) admeSel.replaceChildren();

  (r.adme_results || []).forEach((a, idx) => {
    const tr = document.createElement("tr");
    tr.appendChild(makeCell(a.mol_id));
    tr.appendChild(makeCell(a.mw));
    tr.appendChild(makeCell(a.logp));
    tr.appendChild(makeCell(a.tpsa));
    tr.appendChild(makeCell(a.esol_logs));
    tr.appendChild(makeCell(a.solubility_mg_ml));
    tr.appendChild(makeCell(a.solubility_class));
    tr.appendChild(makeCell(`${(a.hia_prob * 100).toFixed(0)}%`));
    tr.appendChild(makeCell(`${(a.herg_risk * 100).toFixed(0)}%`));
    tr.appendChild(makeCell(`${((a.cyp_inhibition?.CYP3A4 ?? 0) * 100).toFixed(0)}%`));
    tr.appendChild(makeCell(a.adme_score, { bold: true }));
    tr.appendChild(
      makeCell(a.passed_filter ? "PASS" : "FILTER", {
        tagClass: a.passed_filter ? "pass" : "fail",
      })
    );
    admeBody.appendChild(tr);

    if (admeSel) {
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = `${a.mol_id} (ADME ${a.adme_score} · LogS ${a.esol_logs})`;
      admeSel.appendChild(opt);
    }
  });
  if (admeSel) {
    admeSel.onchange = () => renderADMERadar();
  }

  // Docking selector & Multi-Pose 3D Overlay checkboxes
  const poseSel = document.getElementById("pose-selector");
  poseSel.replaceChildren();
  const poses = r.docking_poses || [];
  poses.forEach((p, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = `${p.pose_id} (${p.engine}: ${p.binding_energy_kcal} kcal/mol)`;
    poseSel.appendChild(opt);
  });
  syncPoseOverlayControls(poses);

  poseSel.onchange = () => {
    redockOverlayActive = false;
    selectPose(parseInt(poseSel.value, 10));
  };
  if (poses.length > 0) {
    redockOverlayActive = false;
    selectPose(0);
  } else {
    viewerAtoms = [];
    viewerBonds = [];
    currentPoseMeta = null;
    document.getElementById("docking-details").textContent = "本次報告無對接構型資料。";
    renderActive3DViewer();
    resetInteraction2DView("本次報告無對接構型資料，無法繪製 2D 交互作用圖。");
  }

  // MD selector
  const mdSel = document.getElementById("md-selector");
  const mdMetricSel = document.getElementById("md-metric-mode");
  mdSel.replaceChildren();
  (r.md_results || []).forEach((m, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = `${m.mol_id} (${m.duration_ns} ns · RMSD ${m.mean_ligand_rmsd_a} Å)`;
    mdSel.appendChild(opt);
  });
  mdSel.onchange = () => renderMDAndFEPCharts();
  if (mdMetricSel) {
    mdMetricSel.onchange = () => renderMDAndFEPCharts();
  }

  // Scripts
  document.getElementById("script-docker").textContent = r.backend_scripts?.docker_command || "";
  document.getElementById("script-openmm").textContent = r.backend_scripts?.top_openmm_script || "";
  document.getElementById("script-slurm").textContent = r.backend_scripts?.slurm_batch_script || "";

  renderADMERadar();
  renderMDAndFEPCharts();
}

function syncPoseOverlayControls(poses) {
  const bar = document.getElementById("pose-overlay-bar");
  const listEl = document.getElementById("pose-overlay-list");
  const clearBtn = document.getElementById("btn-clear-pose-overlay");
  selectedOverlayPoseIndices = new Set();

  if (!bar || !listEl) return;
  listEl.replaceChildren();
  if (!poses || poses.length < 2) {
    bar.classList.add("hidden");
    return;
  }

  bar.classList.remove("hidden");
  poses.slice(0, 12).forEach((p, idx) => {
    const palette = POSE_OVERLAY_COLORS[idx % POSE_OVERLAY_COLORS.length];
    const lbl = document.createElement("label");
    lbl.className = "pose-overlay-item";
    lbl.title = `${p.pose_id} (${p.engine}: ${p.binding_energy_kcal} kcal/mol)`;

    const chk = document.createElement("input");
    chk.type = "checkbox";
    chk.dataset.poseIdx = String(idx);
    chk.addEventListener("change", () => {
      redockOverlayActive = false;
      if (chk.checked) {
        selectedOverlayPoseIndices.add(idx);
      } else {
        selectedOverlayPoseIndices.delete(idx);
      }
      if (selectedOverlayPoseIndices.size === 1) {
        const onlyIdx = Array.from(selectedOverlayPoseIndices)[0];
        const poseSel = document.getElementById("pose-selector");
        if (poseSel) poseSel.value = String(onlyIdx);
        selectPose(onlyIdx);
      } else {
        renderActive3DViewer();
      }
    });

    const dot = document.createElement("span");
    dot.className = "pose-color-dot";
    dot.style.background = palette.dot;

    const txt = document.createElement("span");
    txt.textContent = `${p.mol_id} (${p.engine === "CovDocker" ? "Cov" : "Vina"})`;

    lbl.appendChild(chk);
    lbl.appendChild(dot);
    lbl.appendChild(txt);
    listEl.appendChild(lbl);
  });

  if (clearBtn) {
    clearBtn.onclick = () => {
      selectedOverlayPoseIndices.clear();
      redockOverlayActive = false;
      listEl.querySelectorAll("input[type='checkbox']").forEach((cb) => {
        cb.checked = false;
      });
      renderActive3DViewer();
    };
  }
}

function focusCompound(molId) {
  if (!latestReport) return;
  const poseIdx = (latestReport.docking_poses || []).findIndex((p) => p.mol_id === molId);
  if (poseIdx >= 0) {
    const poseSel = document.getElementById("pose-selector");
    poseSel.value = String(poseIdx);
    selectPose(poseIdx);
  }
  const admeIdx = (latestReport.adme_results || []).findIndex((a) => a.mol_id === molId);
  const admeSel = document.getElementById("adme-selector");
  if (admeIdx >= 0 && admeSel) {
    admeSel.value = String(admeIdx);
  }
  const mdIdx = (latestReport.md_results || []).findIndex((m) => m.mol_id === molId);
  const mdSel = document.getElementById("md-selector");
  if (mdIdx >= 0 && mdSel) {
    mdSel.value = String(mdIdx);
  }
  switchTab("tab-docking");
}

/* ==================== 3D Receptor Pocket & Ligand Viewer ==================== */

function selectPose(idx) {
  if (!latestReport || !latestReport.docking_poses || !latestReport.docking_poses[idx]) return;
  const pose = latestReport.docking_poses[idx];
  inspectDockingPose(pose, latestReport.target?.pdb_id || null);
}

function inspectDockingPose(pose, overridePdbId = null) {
  if (!pose) return;
  currentPoseMeta = pose;
  currentPosePdbId = String(
    overridePdbId ||
      pose.pdb_id ||
      latestReport?.target?.pdb_id ||
      document.getElementById("pdb-id")?.value ||
      ""
  ).trim();
  parsePDB(pose.pdb_block, pose.covalent_residue);
  renderActive3DViewer();

  const terms = Object.entries(pose.vina_terms || {})
    .map(([k, v]) => `  • ${k}: ${v} kcal/mol`)
    .join("\n");
  document.getElementById("docking-details").textContent =
    `Pose ID: ${pose.pose_id}\n` +
    `Engine: ${pose.engine}\n` +
    `Mode: ${pose.is_covalent ? `Covalent (${pose.covalent_residue}, Warhead=${pose.warhead_type}, d=${pose.covalent_bond_distance_a} Å)` : "Non-covalent"}\n` +
    `Binding Score: ${pose.binding_energy_kcal} kcal/mol\n` +
    `DiffDock Confidence: ${pose.diffdock_confidence ?? "N/A"}\n` +
    `Interacting Residues: ${(pose.interacting_residues || []).join(", ")}\n\n` +
    `Scoring Term Breakdown:\n${terms || "  (N/A)"}\n\n` +
    `CLI / Worker Command:\n${pose.execution_artifact?.cli_command || ""}`;

  loadAndRenderInteraction2D(pose);
}

function inferElement(atomName, isLig, elemCol) {
  const col = (elemCol || "").trim().toUpperCase();
  if (col && CPK_COLORS[col]) return col;
  const clean = (atomName || "").replace(/^[0-9]+/, "").trim().toUpperCase();
  if (!clean) return "C";
  if (isLig) {
    if (clean.startsWith("CL")) return "CL";
    if (clean.startsWith("BR")) return "BR";
  } else {
    // In protein ATOM records, CA/CB/CG/CD/CE/CZ are carbon atoms
    if (clean === "CA" || clean === "CB" || clean === "CG" || clean === "CD" || clean === "CE" || clean === "CZ") {
      return "C";
    }
  }
  const one = clean[0];
  return CPK_COLORS[one] ? one : "C";
}

function parsePDB(pdbText, covalentResidue = null) {
  viewerAtoms = [];
  viewerBonds = [];
  const serialMap = {};
  const seenBonds = new Set();
  const lines = (pdbText || "").split(/\r?\n/);
  let sx = 0, sy = 0, sz = 0;

  const targetResNorm = (covalentResidue || "").toUpperCase().replace(/[^A-Z0-9]/g, "");
  const hasExplicitLig = lines.some((ln) => {
    if (!ln.startsWith("HETATM")) return false;
    const rn = ln.slice(17, 20).trim();
    return rn === "LIG" || rn === "UNL";
  });
  const solventOrIon = new Set(["HOH", "WAT", "DOD", "MG", "ZN", "CA", "NA", "K", "FE", "MN", "CL"]);

  lines.forEach((line) => {
    if (line.startsWith("ATOM") || line.startsWith("HETATM")) {
      const serial = parseInt(line.slice(6, 11).trim(), 10);
      const atomName = line.slice(12, 16).trim();
      const resName = line.slice(17, 20).trim();
      const chain = line.slice(21, 22).trim();
      const resSeq = line.slice(22, 26).trim();
      const x = parseFloat(line.slice(30, 38));
      const y = parseFloat(line.slice(38, 46));
      const z = parseFloat(line.slice(46, 54));
      if (!Number.isFinite(serial) || !Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
        return;
      }
      const isLig = line.startsWith("HETATM") && (
        hasExplicitLig
          ? (resName === "LIG" || resName === "UNL")
          : !solventOrIon.has(resName)
      );
      const elem = inferElement(atomName, isLig, line.slice(76, 78));
      const resKey = `${resName}${resSeq}`.toUpperCase();
      const isTargetResidue = !isLig && (
        (targetResNorm && resKey === targetResNorm) ||
        (!targetResNorm && resName === "CYS")
      );
      const isNucleophile = isTargetResidue && (atomName === "SG" || atomName === "OG" || atomName === "OG1" || atomName === "NZ");

      const atom = {
        serial,
        atomName,
        resName,
        chain,
        resSeq,
        x,
        y,
        z,
        isLig,
        elem,
        isTargetResidue,
        isNucleophile,
      };
      serialMap[serial] = atom;
      viewerAtoms.push(atom);
      sx += x;
      sy += y;
      sz += z;
    } else if (line.startsWith("CONECT")) {
      const a = parseInt(line.slice(6, 11).trim(), 10);
      if (!Number.isFinite(a) || !serialMap[a]) return;
      // Parse all 4 PDB CONECT neighbor fields: [11:16], [16:21], [21:26], [26:31]
      for (let col = 11; col < 31; col += 5) {
        const raw = line.slice(col, col + 5).trim();
        if (!raw) continue;
        const b = parseInt(raw, 10);
        if (!Number.isFinite(b) || !serialMap[b] || a === b) continue;
        const key = a < b ? `${a}-${b}` : `${b}-${a}`;
        if (!seenBonds.has(key)) {
          seenBonds.add(key);
          viewerBonds.push({ a: serialMap[a], b: serialMap[b], isRec: false });
        }
      }
    }
  });

  // Infer subtle intra-residue / backbone bonds for pocket atoms so the receptor pocket looks coherent
  const recAtoms = viewerAtoms.filter((a) => !a.isLig);
  for (let i = 0; i < recAtoms.length; i++) {
    const a = recAtoms[i];
    for (let j = i + 1; j < recAtoms.length; j++) {
      const b = recAtoms[j];
      if (a.chain !== b.chain) continue;
      const dx = a.x - b.x;
      const dy = a.y - b.y;
      const dz = a.z - b.z;
      const d2 = dx * dx + dy * dy + dz * dz;
      const sameRes = a.resSeq === b.resSeq;
      const isPeptideBond = !sameRes && ((a.atomName === "C" && b.atomName === "N") || (a.atomName === "N" && b.atomName === "C"));
      if ((sameRes && d2 <= 3.7) || (isPeptideBond && d2 <= 2.9)) {
        const key = a.serial < b.serial ? `${a.serial}-${b.serial}` : `${b.serial}-${a.serial}`;
        if (!seenBonds.has(key)) {
          seenBonds.add(key);
          viewerBonds.push({ a, b, isRec: true });
        }
      }
    }
  }

  if (viewerAtoms.length > 0) {
    const cx = sx / viewerAtoms.length;
    const cy = sy / viewerAtoms.length;
    const cz = sz / viewerAtoms.length;
    viewerAtoms.forEach((a) => {
      a.x -= cx;
      a.y -= cy;
      a.z -= cz;
    });
  }
}

function schedule3DRender() {
  if (render3DRafPending) return;
  render3DRafPending = true;
  requestAnimationFrame(() => {
    render3DRafPending = false;
    if (isTabActive("tab-docking")) {
      render3DScene();
    }
  });
}

function init3DControls() {
  const canvas = document.getElementById("viewer-3d");
  const tooltip = document.getElementById("viewer-3d-tooltip");
  const resetBtn = document.getElementById("btn-reset-view");

  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      if (use3Dmol && viewer3Dmol) {
        try {
          viewer3Dmol.zoomTo();
          viewer3Dmol.render();
        } catch (_) {}
        return;
      }
      rotX = 0.35;
      rotY = 0.55;
      panX = 0;
      panY = 0;
      zoomScale = 14.0;
      render3DScene();
    });
  }

  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  canvas.addEventListener("pointerdown", (e) => {
    activePointerId = e.pointerId;
    dragMode = e.button === 2 || e.shiftKey ? "pan" : "rotate";
    lastPointer = { x: e.clientX, y: e.clientY };
    if (canvas.setPointerCapture) {
      try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
    }
    if (tooltip) tooltip.classList.add("hidden");
  });

  const endDrag = (e) => {
    if (activePointerId !== null && e.pointerId !== undefined && e.pointerId !== activePointerId) return;
    dragMode = null;
    activePointerId = null;
  };
  window.addEventListener("pointerup", endDrag);
  window.addEventListener("pointercancel", endDrag);

  canvas.addEventListener("pointermove", (e) => {
    if (dragMode) {
      const dx = e.clientX - lastPointer.x;
      const dy = e.clientY - lastPointer.y;
      lastPointer = { x: e.clientX, y: e.clientY };
      if (dragMode === "pan") {
        panX += dx;
        panY += dy;
      } else {
        rotY += dx * 0.01;
        rotX += dy * 0.01;
      }
      schedule3DRender();
      return;
    }

    // Hover atom tooltip
    if (!tooltip || !isTabActive("tab-docking") || lastProjectedAtoms.length === 0) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    let best = null;
    let bestDist2 = 110;
    for (let i = lastProjectedAtoms.length - 1; i >= 0; i--) {
      const item = lastProjectedAtoms[i];
      const dx = item.sx - mx;
      const dy = item.sy - my;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestDist2) {
        bestDist2 = d2;
        best = item;
      }
    }
    if (best) {
      const a = best.atom;
      const role = a.isLig ? "Ligand" : "Pocket";
      tooltip.textContent = `${role} · ${a.resName}${a.resSeq}${a.chain ? `(${a.chain})` : ""} · ${a.atomName} [${a.elem}]`;
      tooltip.style.left = `${Math.min(rect.width - 170, Math.max(8, mx + 12))}px`;
      tooltip.style.top = `${Math.max(8, my - 26)}px`;
      tooltip.classList.remove("hidden");
    } else {
      tooltip.classList.add("hidden");
    }
  });

  canvas.addEventListener("pointerleave", () => {
    if (tooltip) tooltip.classList.add("hidden");
  });

  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      zoomScale = Math.max(5, Math.min(45, zoomScale - e.deltaY * 0.012));
      schedule3DRender();
    },
    { passive: false }
  );
}

function projectPoint(a, w, h) {
  const cy = Math.cos(rotY), sy = Math.sin(rotY);
  const cx = Math.cos(rotX), sx = Math.sin(rotX);
  const x1 = a.x * cy - a.z * sy;
  const z1 = a.x * sy + a.z * cy;
  const y2 = a.y * cx - z1 * sx;
  const z2 = a.y * sx + z1 * cx;
  // Clamp perspective denominator with Math.max(40, ...) to prevent singularity / sign flip at high zoom or large coordinates
  const camDist = 80;
  const denom = Math.max(40, camDist - z2);
  const persp = camDist / denom;
  return {
    sx: w / 2 + panX + x1 * zoomScale * persp,
    sy: h / 2 + panY + y2 * zoomScale * persp,
    depth: z2,
    persp,
  };
}

function render3DScene() {
  const canvas = document.getElementById("viewer-3d");
  if (!canvas) return;
  const { ctx, w, h } = setupHiDPICanvas(canvas);
  ctx.clearRect(0, 0, w, h);

  // Subtle pocket coordinate grid
  ctx.strokeStyle = "rgba(96, 165, 250, 0.07)";
  ctx.lineWidth = 1;
  for (let gx = 40; gx < w; gx += 40) {
    ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke();
  }
  for (let gy = 40; gy < h; gy += 40) {
    ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke();
  }

  if (viewerAtoms.length === 0) {
    lastProjectedAtoms = [];
    ctx.fillStyle = "#93a3c7";
    ctx.font = "12px Segoe UI";
    ctx.textAlign = "center";
    ctx.fillText("執行管線或選擇歷史實驗後，將顯示 3D 口袋與配體對接結構", w / 2, h / 2);
    ctx.textAlign = "left";
    return;
  }

  const projMap = new Map();
  const projectedList = [];
  const renderQueue = [];

  viewerAtoms.forEach((a) => {
    const p = projectPoint(a, w, h);
    projMap.set(a, p);
    projectedList.push({ atom: a, ...p });
    renderQueue.push({ kind: "atom", depth: p.depth, atom: a, p });
  });

  viewerBonds.forEach((bond) => {
    const p1 = projMap.get(bond.a);
    const p2 = projMap.get(bond.b);
    if (!p1 || !p2) return;
    const isCov = bond.a.isLig !== bond.b.isLig;
    // Slight offset (-0.02) ensures endpoints render cleanly above bonds at equal depth
    const depth = (p1.depth + p2.depth) * 0.5 - 0.02;
    renderQueue.push({
      kind: "bond",
      depth,
      a: bond.a,
      b: bond.b,
      p1,
      p2,
      isCov,
      isRec: bond.isRec,
    });
  });

  // Unified Painter's Algorithm: sort all bonds & atoms back-to-front by projected Z depth
  renderQueue.sort((u, v) => u.depth - v.depth);

  ctx.lineCap = "round";
  renderQueue.forEach((item) => {
    if (item.kind === "bond") {
      const { p1, p2, isCov, isRec } = item;
      ctx.beginPath();
      if (isCov) {
        ctx.strokeStyle = "#f43f5e";
        ctx.lineWidth = 3.2;
        ctx.setLineDash([5, 3]);
      } else if (!isRec) {
        ctx.strokeStyle = "#cbd5e1";
        ctx.lineWidth = 2.3;
        ctx.setLineDash([]);
      } else {
        ctx.strokeStyle = "rgba(96, 165, 250, 0.34)";
        ctx.lineWidth = 1.3;
        ctx.setLineDash([]);
      }
      ctx.moveTo(p1.sx, p1.sy);
      ctx.lineTo(p2.sx, p2.sy);
      ctx.stroke();
      ctx.setLineDash([]);

      if (isCov && currentPoseMeta?.covalent_bond_distance_a != null) {
        const mx = (p1.sx + p2.sx) * 0.5;
        const my = (p1.sy + p2.sy) * 0.5;
        ctx.fillStyle = "#fda4af";
        ctx.font = "bold 10px Segoe UI";
        ctx.fillText(`${currentPoseMeta.covalent_bond_distance_a} Å`, mx + 6, my - 4);
      }
      return;
    }

    // Atom rendering with standard CPK coloring
    const { atom, p } = item;
    const cpk = CPK_COLORS[atom.elem] || CPK_COLORS.C;
    const fill = atom.isLig ? cpk.fill : cpk.recFill;
    const stroke = atom.isLig ? cpk.stroke : cpk.recStroke;
    const baseRadius = atom.isLig
      ? cpk.r
      : (atom.isNucleophile ? 5.2 : 2.9);
    const radius = Math.max(2.0, baseRadius * (0.78 + 0.24 * p.persp));

    if (atom.isNucleophile) {
      ctx.beginPath();
      ctx.arc(p.sx, p.sy, radius + 3.0, 0, Math.PI * 2);
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 1.8;
      ctx.stroke();
    }

    const grad = ctx.createRadialGradient(
      p.sx - radius * 0.3,
      p.sy - radius * 0.3,
      radius * 0.12,
      p.sx,
      p.sy,
      radius
    );
    grad.addColorStop(0, "#ffffff");
    grad.addColorStop(0.28, fill);
    grad.addColorStop(1, fill);

    ctx.beginPath();
    ctx.arc(p.sx, p.sy, radius, 0, Math.PI * 2);
    ctx.fillStyle = grad;
    ctx.fill();
    ctx.lineWidth = atom.isLig ? 0.9 : 0.6;
    ctx.strokeStyle = stroke;
    ctx.stroke();

    if (!atom.isLig && (atom.atomName === "CA" || atom.isNucleophile)) {
      ctx.fillStyle = atom.isTargetResidue ? "#fde047" : "#93c5fd";
      ctx.font = atom.isNucleophile ? "bold 10.5px Segoe UI" : "9.5px Segoe UI";
      ctx.fillText(`${atom.resName}${atom.resSeq}`, p.sx + radius + 4, p.sy - 3);
    }
  });

  projectedList.sort((a, b) => a.depth - b.depth);
  lastProjectedAtoms = projectedList;
}

/* ==================== ADME Radar & MD / FEP Charts ==================== */

function renderADMERadar() {
  const canvas = document.getElementById("adme-radar");
  if (!canvas) return;
  const { ctx, w, h } = setupHiDPICanvas(canvas);
  ctx.clearRect(0, 0, w, h);

  const list = latestReport?.adme_results || [];
  if (!list.length) {
    ctx.fillStyle = "#93a3c7";
    ctx.font = "12px Segoe UI";
    ctx.textAlign = "center";
    ctx.fillText("尚無 ADME 篩選數據", w / 2, h / 2);
    ctx.textAlign = "left";
    return;
  }

  const admeSel = document.getElementById("adme-selector");
  const idx = admeSel ? parseInt(admeSel.value || "0", 10) : 0;
  const top = list[idx] || list[0];

  const cx = w / 2;
  const cy = h / 2 + 12;
  const rad = Math.max(60, Math.min(w, h) * 0.31);

  const axes = [
    ["ADME Score", top.adme_score / 100],
    ["Solubility", Math.max(0, Math.min(1, (top.esol_logs + 7) / 6))],
    ["HIA Abs", top.hia_prob],
    ["hERG Safe", 1 - top.herg_risk],
    ["Ames Safe", 1 - top.ames_prob],
    ["CYP3A4 Safe", 1 - (top.cyp_inhibition?.CYP3A4 ?? 0.3)],
  ];

  // Web rings
  [0.25, 0.5, 0.75, 1.0].forEach((rFrac) => {
    ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    axes.forEach((_, i) => {
      const ang = (Math.PI * 2 * i) / axes.length - Math.PI / 2;
      const x = cx + Math.cos(ang) * rad * rFrac;
      const y = cy + Math.sin(ang) * rad * rFrac;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.stroke();
  });

  // Labels & Spokes
  ctx.fillStyle = "#cbd5e1";
  ctx.font = "11px Segoe UI";
  axes.forEach(([label], i) => {
    const ang = (Math.PI * 2 * i) / axes.length - Math.PI / 2;
    const lx = cx + Math.cos(ang) * (rad + 22);
    const ly = cy + Math.sin(ang) * (rad + 18);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + Math.cos(ang) * rad, cy + Math.sin(ang) * rad);
    ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillText(label, lx, ly);
  });

  // Polygon
  ctx.fillStyle = "rgba(76, 201, 240, 0.28)";
  ctx.strokeStyle = "#4cc9f0";
  ctx.lineWidth = 2;
  ctx.beginPath();
  axes.forEach(([, val], i) => {
    const ang = (Math.PI * 2 * i) / axes.length - Math.PI / 2;
    const clamped = Math.max(0.08, Math.min(1.0, val));
    const x = cx + Math.cos(ang) * rad * clamped;
    const y = cy + Math.sin(ang) * rad * clamped;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#93c5fd";
  ctx.font = "bold 11px Segoe UI";
  ctx.textAlign = "left";
  ctx.fillText(`${top.mol_id} · Score ${top.adme_score}/100`, 10, 16);
}

function renderMDAndFEPCharts() {
  const mdCanvas = document.getElementById("md-chart");
  const feCanvas = document.getElementById("fep-chart");
  if (!mdCanvas || !feCanvas) return;

  const { ctx, w, h } = setupHiDPICanvas(mdCanvas);
  const { ctx: fctx, w: fw, h: fh } = setupHiDPICanvas(feCanvas);
  ctx.clearRect(0, 0, w, h);
  fctx.clearRect(0, 0, fw, fh);

  const mdList = latestReport?.md_results || [];
  if (!mdList.length) {
    setupMDTrajectoryPlayer(null);
    ctx.fillStyle = "#93a3c7";
    ctx.font = "12px Segoe UI";
    ctx.textAlign = "center";
    ctx.fillText("尚無 MD 模擬軌跡數據", w / 2, h / 2);
    fctx.fillStyle = "#93a3c7";
    fctx.font = "12px Segoe UI";
    fctx.textAlign = "center";
    fctx.fillText("尚無自由能熱點殘基數據", fw / 2, fh / 2);
    ctx.textAlign = "left";
    fctx.textAlign = "left";
    return;
  }

  const idx = parseInt(document.getElementById("md-selector").value || "0", 10);
  const md = mdList[idx] || mdList[0];
  const fe = (latestReport.free_energy_results || []).find((x) => x.mol_id === md.mol_id) ||
    (latestReport.free_energy_results || [])[0];
  const metricMode = document.getElementById("md-metric-mode")?.value || "rmsd";
  setupMDTrajectoryPlayer(md);

  // 1. MD Trajectory Chart (with dedicated top legend zone and Y-axis ticks — zero overlap)
  const margin = { top: 42, right: 20, bottom: 34, left: 56 };
  const plotW = Math.max(40, w - margin.left - margin.right);
  const plotH = Math.max(40, h - margin.top - margin.bottom);

  const drawSeries = (series, color, yMin, yMax) => {
    if (!series || series.length === 0) return;
    const span = Math.max(1e-6, yMax - yMin);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    series.forEach((val, i) => {
      const x = margin.left + (i / Math.max(1, series.length - 1)) * plotW;
      const y = margin.top + plotH - ((val - yMin) / span) * plotH;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };

  if (metricMode === "energy" && Array.isArray(md.potential_energy_series) && md.potential_energy_series.length > 0) {
    const eSeries = md.potential_energy_series;
    const rawMin = Math.min(...eSeries);
    const rawMax = Math.max(...eSeries);
    const padRange = Math.max(5.0, (rawMax - rawMin) * 0.15);
    const yMin = rawMin - padRange;
    const yMax = rawMax + padRange;

    drawMDGridAndAxes(ctx, w, h, margin, plotW, plotH, yMin, yMax, md.duration_ns, "kcal/mol", 0);
    drawSeries(eSeries, "#fbbf24", yMin, yMax);

    ctx.fillStyle = "#fde68a";
    ctx.font = "11px Segoe UI";
    ctx.fillText("● Potential Energy (kcal/mol)", margin.left, 18);
  } else {
    const protSeries = md.protein_rmsd_series || [];
    const ligSeries = md.ligand_rmsd_series || [];
    const maxRmsd = Math.max(3.5, ...protSeries, ...ligSeries) * 1.1;

    drawMDGridAndAxes(ctx, w, h, margin, plotW, plotH, 0, maxRmsd, md.duration_ns, "Å", 1);
    drawSeries(protSeries, "#60a5fa", 0, maxRmsd);
    drawSeries(ligSeries, "#34d399", 0, maxRmsd);

    ctx.font = "11px Segoe UI";
    ctx.fillStyle = "#93c5fd";
    ctx.fillText("● Protein RMSD (Å)", margin.left, 18);
    ctx.fillStyle = "#6ee7b7";
    ctx.fillText("● Ligand RMSD (Å)", margin.left + 128, 18);
  }

  setMetricsPills(document.getElementById("md-metrics"), [
    { label: "Ligand RMSD", value: `${md.mean_ligand_rmsd_a} Å` },
    { label: "Protein RMSD", value: `${md.mean_protein_rmsd_a} Å` },
    { label: "H-Bond Occupancy", value: `${(md.hbond_occupancy * 100).toFixed(0)}%` },
    { label: "Pocket Stability", value: `${md.pocket_stability_score}/100` },
  ]);

  // 2. Free Energy Bidirectional Per-Residue Hotspot Chart (with 0.0 kcal/mol baseline)
  if (!fe) return;
  const entries = Object.entries(fe.per_residue_decomposition || {});
  if (entries.length === 0) {
    fctx.fillStyle = "#93a3c7";
    fctx.font = "12px Segoe UI";
    fctx.textAlign = "center";
    fctx.fillText("無逐殘基分解數據", fw / 2, fh / 2);
    fctx.textAlign = "left";
  } else {
    drawBidirectionalFEPChart(fctx, fw, fh, entries);
  }

  setMetricsPills(document.getElementById("fep-metrics"), [
    { label: "ΔG (OpenFE FEP)", value: `${fe.dg_fep_kcal} ± ${fe.dg_fep_uncertainty_kcal} kcal/mol` },
    { label: "ΔG (MM-GBSA)", value: `${fe.dg_mmgbsa_kcal} kcal/mol` },
    { label: "Pred Kd", value: `${fe.predicted_kd_nm} nM` },
    { label: "vdW / Elec", value: `${fe.vdw_term_kcal} / ${fe.elec_term_kcal}` },
    { label: "Polar Solv / Nonpolar", value: `${fe.polar_solvation_kcal} / ${fe.nonpolar_sasa_kcal}` },
    { label: "-TΔS Entropy", value: `${fe.entropy_tds_kcal} kcal/mol` },
  ]);
}

function drawMDGridAndAxes(ctx, w, h, margin, plotW, plotH, yMin, yMax, durationNs, unitLabel, decimals) {
  const ticks = 4;
  ctx.font = "10px Segoe UI";
  ctx.textAlign = "right";
  for (let i = 0; i <= ticks; i++) {
    const frac = i / ticks;
    const y = margin.top + plotH - frac * plotH;
    const val = yMin + frac * (yMax - yMin);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(margin.left, y);
    ctx.lineTo(margin.left + plotW, y);
    ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.fillText(val.toFixed(decimals), margin.left - 6, y + 3);
  }

  // Axes
  ctx.strokeStyle = "#475569";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(margin.left, margin.top);
  ctx.lineTo(margin.left, margin.top + plotH);
  ctx.lineTo(margin.left + plotW, margin.top + plotH);
  ctx.stroke();

  // Y-axis unit header placed safely in left margin above top tick
  ctx.textAlign = "left";
  ctx.fillStyle = "#94a3b8";
  ctx.fillText(unitLabel, 8, margin.top - 8);

  // X-axis time ticks
  ctx.fillStyle = "#cbd5e1";
  ctx.textAlign = "left";
  ctx.fillText("0 ns", margin.left, h - 10);
  ctx.textAlign = "center";
  ctx.fillText(`${(durationNs / 2).toFixed(0)} ns`, margin.left + plotW / 2, h - 10);
  ctx.textAlign = "right";
  ctx.fillText(`${durationNs} ns`, margin.left + plotW, h - 10);
  ctx.textAlign = "left";
}

function drawBidirectionalFEPChart(fctx, fw, fh, entries) {
  const margin = { top: 44, right: 16, bottom: 56, left: 54 };
  const plotW = Math.max(60, fw - margin.left - margin.right);
  const plotH = Math.max(60, fh - margin.top - margin.bottom);

  // Legend at top (clear of plotting area)
  fctx.font = "10.5px Segoe UI";
  fctx.fillStyle = "#4ade80";
  fctx.fillRect(margin.left, 10, 9, 9);
  fctx.fillStyle = "#bbf7d0";
  fctx.fillText("▼ < 0 有利結合熱點", margin.left + 13, 18);

  fctx.fillStyle = "#f87171";
  fctx.fillRect(margin.left + 145, 10, 9, 9);
  fctx.fillStyle = "#fecaca";
  fctx.fillText("▲ > 0 立體排斥/衝突 (kcal/mol)", margin.left + 158, 18);

  const posMax = Math.max(0.8, ...entries.map(([, v]) => (v > 0 ? v : 0)));
  const negMax = Math.max(0.8, ...entries.map(([, v]) => (v < 0 ? Math.abs(v) : 0)));
  const posBound = posMax * 1.25;
  const negBound = negMax * 1.25;
  const totalSpan = posBound + negBound;

  const zeroY = margin.top + (posBound / totalSpan) * plotH;
  const topPxPerUnit = (zeroY - margin.top) / posBound;
  const botPxPerUnit = (margin.top + plotH - zeroY) / negBound;

  // Horizontal reference lines & Y-axis ticks
  fctx.font = "10px Segoe UI";
  fctx.textAlign = "right";

  // Top (+posBound)
  fctx.strokeStyle = "rgba(248, 113, 113, 0.16)";
  fctx.lineWidth = 1;
  fctx.beginPath();
  fctx.moveTo(margin.left, margin.top);
  fctx.lineTo(margin.left + plotW, margin.top);
  fctx.stroke();
  fctx.fillStyle = "#fca5a5";
  fctx.fillText(`+${posBound.toFixed(1)}`, margin.left - 6, margin.top + 4);

  // Bottom (-negBound)
  fctx.strokeStyle = "rgba(74, 222, 128, 0.16)";
  fctx.beginPath();
  fctx.moveTo(margin.left, margin.top + plotH);
  fctx.lineTo(margin.left + plotW, margin.top + plotH);
  fctx.stroke();
  fctx.fillStyle = "#86efac";
  fctx.fillText(`-${negBound.toFixed(1)}`, margin.left - 6, margin.top + plotH + 3);

  // Zero baseline (0.0 kcal/mol)
  fctx.strokeStyle = "#94a3b8";
  fctx.lineWidth = 1.4;
  fctx.beginPath();
  fctx.moveTo(margin.left, zeroY);
  fctx.lineTo(margin.left + plotW, zeroY);
  fctx.stroke();
  fctx.fillStyle = "#f8fafc";
  fctx.font = "bold 10px Segoe UI";
  fctx.fillText("0.0", margin.left - 6, zeroY + 3);

  // Y-axis vertical spine
  fctx.strokeStyle = "#475569";
  fctx.lineWidth = 1.1;
  fctx.beginPath();
  fctx.moveTo(margin.left, margin.top);
  fctx.lineTo(margin.left, margin.top + plotH);
  fctx.stroke();

  const count = entries.length;
  const slotW = plotW / Math.max(1, count);
  const barW = Math.max(10, Math.min(40, slotW * 0.64));

  entries.forEach(([res, val], i) => {
    const cx = margin.left + (i + 0.5) * slotW;
    const x = cx - barW / 2;
    const numVal = Number(val) || 0;

    if (numVal < 0) {
      // Favorable binding contribution: bar goes DOWNWARD from zeroY
      const barH = Math.max(2, Math.abs(numVal) * botPxPerUnit);
      fctx.fillStyle = numVal <= -1.5 ? "#76b900" : "#22c55e";
      fctx.fillRect(x, zeroY, barW, barH);
      fctx.fillStyle = "#bbf7d0";
      fctx.font = "bold 10px Segoe UI";
      fctx.textAlign = "center";
      fctx.fillText(numVal.toFixed(1), cx, Math.min(margin.top + plotH + 11, zeroY + barH + 11));
    } else if (numVal > 0) {
      // Steric clash / unfavorable desolvation: bar goes UPWARD from zeroY
      const barH = Math.max(2, numVal * topPxPerUnit);
      const y = zeroY - barH;
      fctx.fillStyle = "#ef4444";
      fctx.fillRect(x, y, barW, barH);
      fctx.fillStyle = "#fecaca";
      fctx.font = "bold 10px Segoe UI";
      fctx.textAlign = "center";
      fctx.fillText(`+${numVal.toFixed(1)}`, cx, Math.max(margin.top - 4, y - 4));
    } else {
      fctx.fillStyle = "#cbd5e1";
      fctx.fillRect(x, zeroY - 1, barW, 2);
      fctx.font = "10px Segoe UI";
      fctx.textAlign = "center";
      fctx.fillText("0.0", cx, zeroY - 5);
    }

    // Residue label neatly placed in bottom margin
    fctx.save();
    fctx.fillStyle = "#cbd5e1";
    fctx.font = count > 8 ? "9.5px Segoe UI" : "10px Segoe UI";
    if (count > 8) {
      fctx.translate(cx, fh - 26);
      fctx.rotate(-0.35);
      fctx.textAlign = "right";
      fctx.fillText(res, 6, 4);
    } else {
      fctx.textAlign = "center";
      fctx.fillText(res, cx, fh - 16);
    }
    fctx.restore();
  });

  fctx.textAlign = "left";
}

/* ==================== MD 3D Trajectory Player ==================== */

function splitPdbTrajectoryFrames(trajPdb) {
  if (!trajPdb || typeof trajPdb !== "string") return [];
  const frames = [];
  const modelRegex = /MODEL\b[\s\S]*?ENDMDL/g;
  let match;
  while ((match = modelRegex.exec(trajPdb)) !== null) {
    frames.push(match[0]);
  }
  if (frames.length === 0 && trajPdb.includes("ATOM")) {
    frames.push(trajPdb);
  }
  return frames;
}

function stopMDTrajectoryPlayback() {
  if (mdTrajectoryTimer) {
    clearInterval(mdTrajectoryTimer);
    mdTrajectoryTimer = null;
  }
  const playBtn = document.getElementById("btn-md-traj-play");
  if (playBtn) playBtn.textContent = "▶ 播放";
}

function initMDTrajectoryControls() {
  const playBtn = document.getElementById("btn-md-traj-play");
  const slider = document.getElementById("md-traj-slider");

  if (playBtn) {
    playBtn.addEventListener("click", () => {
      if (mdTrajectoryFrames.length <= 1) return;
      if (mdTrajectoryTimer) {
        stopMDTrajectoryPlayback();
        return;
      }
      playBtn.textContent = "⏸ 暫停";
      mdTrajectoryTimer = setInterval(() => {
        if (!isTabActive("tab-md-fep") || mdTrajectoryFrames.length === 0) {
          stopMDTrajectoryPlayback();
          return;
        }
        const nextIdx = (mdTrajectoryCurrentFrame + 1) % mdTrajectoryFrames.length;
        showMDTrajectoryFrame(nextIdx);
      }, 340);
    });
  }

  if (slider) {
    slider.addEventListener("input", () => {
      stopMDTrajectoryPlayback();
      const idx = parseInt(slider.value || "0", 10);
      showMDTrajectoryFrame(idx);
    });
  }
}

function showMDTrajectoryFrame(frameIdx) {
  const total = mdTrajectoryFrames.length;
  const idx = Math.max(0, Math.min(total - 1, Number(frameIdx) || 0));
  mdTrajectoryCurrentFrame = idx;

  const slider = document.getElementById("md-traj-slider");
  const frameLabel = document.getElementById("md-traj-frame-label");
  if (slider) slider.value = String(idx);
  if (frameLabel) frameLabel.textContent = total > 0 ? `Frame ${idx + 1} / ${total}` : "Frame 0 / 0";

  if (!mdTrajViewer3Dmol || total === 0) return;
  try {
    if (typeof mdTrajViewer3Dmol.setFrame === "function" && mdTrajViewer3Dmol.getNumFrames?.() > 1) {
      mdTrajViewer3Dmol.setFrame(idx);
      mdTrajViewer3Dmol.render();
    } else {
      mdTrajViewer3Dmol.clear();
      const model = mdTrajViewer3Dmol.addModel(mdTrajectoryFrames[idx], "pdb");
      mdTrajViewer3Dmol.setStyle({ model, hetflag: false }, { line: { color: "#60a5fa", opacity: 0.48 } });
      mdTrajViewer3Dmol.setStyle({ model, hetflag: true }, { stick: { radius: 0.22, colorscheme: "greenCarbon" } });
      if (idx === 0) mdTrajViewer3Dmol.zoomTo({ model, hetflag: true });
      mdTrajViewer3Dmol.render();
    }
  } catch (err) {
    console.warn("MD trajectory frame render warning:", err);
  }
}

function setupMDTrajectoryPlayer(mdResult) {
  stopMDTrajectoryPlayback();
  const container = document.getElementById("md-traj-3dmol");
  const emptyEl = document.getElementById("md-traj-empty");
  const statusEl = document.getElementById("md-traj-status");
  const playBtn = document.getElementById("btn-md-traj-play");
  const slider = document.getElementById("md-traj-slider");
  const frameLabel = document.getElementById("md-traj-frame-label");

  const trajPdb = mdResult?.execution_artifact?.trajectory_pdb || "";
  const frames = splitPdbTrajectoryFrames(trajPdb);
  mdTrajectoryFrames = frames;
  mdTrajectoryCurrentFrame = 0;

  if (!trajPdb || frames.length === 0) {
    if (container) container.classList.add("hidden");
    if (emptyEl) {
      emptyEl.textContent = "目前選取的 MD 結果無 3D 軌跡幀資料（trajectory_pdb）。請先執行完整管線或載入支援軌跡輸出的實驗。";
      emptyEl.classList.remove("hidden");
    }
    if (playBtn) playBtn.disabled = true;
    if (slider) {
      slider.disabled = true;
      slider.min = "0";
      slider.max = "0";
      slider.value = "0";
    }
    if (frameLabel) frameLabel.textContent = "Frame 0 / 0";
    if (statusEl) statusEl.textContent = "尚無 3D 軌跡資料";
    return;
  }

  if (typeof window.$3Dmol === "undefined") {
    if (container) container.classList.add("hidden");
    if (emptyEl) {
      emptyEl.textContent = `已取得 ${frames.length} 幀 3D 軌跡資料，但目前處於離線環境（未載入 3Dmol.js），無法播放 3D 動畫。`;
      emptyEl.classList.remove("hidden");
    }
    if (playBtn) playBtn.disabled = true;
    if (slider) slider.disabled = true;
    if (frameLabel) frameLabel.textContent = `Frames: ${frames.length}`;
    return;
  }

  if (emptyEl) emptyEl.classList.add("hidden");
  if (container) container.classList.remove("hidden");
  if (statusEl) {
    statusEl.textContent = `${mdResult.mol_id || "Lead"} · ${frames.length} 幀採樣軌跡（${mdResult.duration_ns} ns）`;
  }

  if (!mdTrajViewer3Dmol && container) {
    try {
      mdTrajViewer3Dmol = window.$3Dmol.createViewer(container, { backgroundColor: "#090e1a" });
    } catch (err) {
      console.warn("MD 3Dmol init failed:", err);
      mdTrajViewer3Dmol = null;
    }
  }

  if (mdTrajViewer3Dmol) {
    try {
      mdTrajViewer3Dmol.resize();
      mdTrajViewer3Dmol.clear();
      if (typeof mdTrajViewer3Dmol.addModelsAsFrames === "function" && frames.length > 1) {
        mdTrajViewer3Dmol.addModelsAsFrames(trajPdb, "pdb");
      } else {
        mdTrajViewer3Dmol.addModel(frames[0], "pdb");
      }
      mdTrajViewer3Dmol.setStyle({ hetflag: false }, { line: { color: "#60a5fa", opacity: 0.48 } });
      mdTrajViewer3Dmol.setStyle({ hetflag: true }, { stick: { radius: 0.22, colorscheme: "greenCarbon" } });
      mdTrajViewer3Dmol.zoomTo({ hetflag: true });
      mdTrajViewer3Dmol.render();
    } catch (err) {
      console.warn("MD 3Dmol load frames failed:", err);
    }
  }

  if (slider) {
    slider.min = "0";
    slider.max = String(Math.max(0, frames.length - 1));
    slider.value = "0";
    slider.disabled = frames.length <= 1;
  }
  if (playBtn) playBtn.disabled = frames.length <= 1;
  showMDTrajectoryFrame(0);
}

/* ==================== Multi-Turn AI Scientist Copilot (SSE Streaming + Fallback) ==================== */

function createStreamBotMessage() {
  const log = document.getElementById("chat-log");
  const div = document.createElement("div");
  div.className = "msg bot";

  const metaEl = document.createElement("div");
  metaEl.className = "msg-meta";
  metaEl.textContent = "AI 科學助手 · 串流連線中...";
  div.appendChild(metaEl);

  const toolsBar = document.createElement("div");
  toolsBar.className = "stream-tools-bar";
  div.appendChild(toolsBar);

  const bodyEl = document.createElement("div");
  bodyEl.className = "stream-body";
  bodyEl.textContent = "正在思考與分析科學數據...";
  div.appendChild(bodyEl);

  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return { div, metaEl, toolsBar, bodyEl, log };
}

async function applyCopilotStructuredResults(sr) {
  if (!sr || typeof sr !== "object") return;
  if (sr.funnel_counts) {
    latestReport = sr;
    renderReport(latestReport);
    await loadRunsHistory({ autoLoadLatest: false, selectRunId: latestReport.run_id });
    return;
  }
  if (sr.module === "detect_pockets" && Array.isArray(sr.pockets)) {
    renderPocketResults(sr, sr.target?.pdb_id || "");
  } else if (sr.module === "biologics" && sr.biologics_result) {
    lastBiologicsReport = sr.biologics_result;
    renderBiologicsReport(sr.biologics_result);
  } else if (sr.module === "dock" && Array.isArray(sr.docking_poses) && sr.docking_poses.length > 0) {
    inspectDockingPose(sr.docking_poses[0], sr.target?.pdb_id || null);
  }
}

function initChatControls() {
  const clearBtn = document.getElementById("btn-clear-chat");
  if (clearBtn) {
    clearBtn.addEventListener("click", () => {
      chatHistory = [];
      const log = document.getElementById("chat-log");
      log.replaceChildren();
      appendMsg("對話記憶已清除，請輸入新的科學問題或設計指令。", "bot");
    });
  }

  document.querySelectorAll(".chip").forEach((c) => {
    c.addEventListener("click", () => {
      document.getElementById("chat-input").value = c.dataset.prompt;
      document.getElementById("chat-form").requestSubmit();
    });
  });

  document.getElementById("chat-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = document.getElementById("chat-input");
    const msg = input.value.trim();
    if (!msg) return;
    input.value = "";
    appendMsg(msg, "user");

    const streamBubble = createStreamBotMessage();
    const llmProvider = document.getElementById("llm-provider-select").value;
    const localModel = document.getElementById("local-model-select").value || null;
    const pipelineCtx = latestReport
      ? {
          run_id: latestReport.run_id,
          target: latestReport.target,
          funnel_counts: latestReport.funnel_counts,
          lead_ranking: (latestReport.lead_ranking || []).slice(0, 5),
          adme_results: (latestReport.adme_results || []).slice(0, 8),
          md_results: (latestReport.md_results || []).slice(0, 5).map(({ openmm_script, slurm_script, ...rest }) => rest),
          free_energy_results: (latestReport.free_energy_results || []).slice(0, 5),
        }
      : null;

    const requestBody = JSON.stringify({
      message: msg,
      history: chatHistory.slice(-MAX_CHAT_HISTORY_MESSAGES),
      execution_mode: document.getElementById("execution-mode").value,
      llm_provider: llmProvider,
      local_model: localModel,
      pipeline_context: pipelineCtx,
    });

    const finalizeResponse = async (replyText, provider, model, structuredResults) => {
      streamBubble.metaEl.textContent = `${provider || "claude"} · ${model || ""}`;
      renderSafeMarkdown(streamBubble.bodyEl, replyText || "");
      streamBubble.log.scrollTop = streamBubble.log.scrollHeight;

      chatHistory.push({ role: "user", content: msg });
      chatHistory.push({ role: "assistant", content: replyText || "" });
      if (chatHistory.length > MAX_CHAT_HISTORY_MESSAGES * 2) {
        chatHistory = chatHistory.slice(-MAX_CHAT_HISTORY_MESSAGES * 2);
      }
      await applyCopilotStructuredResults(structuredResults);
    };

    try {
      const headers = { "Content-Type": "application/json", Accept: "text/event-stream" };
      const token = getStoredToken();
      if (token) headers["Authorization"] = `Bearer ${token}`;

      let usedStreaming = false;
      const streamRes = await fetch("/api/agent/chat/stream", {
        method: "POST",
        headers,
        body: requestBody,
      });

      if (streamRes.status === 401) {
        showAuthModal("存取密碼無效或尚未驗證，請重新輸入。");
        streamBubble.div.remove();
        return;
      }

      const contentType = streamRes.headers.get("content-type") || "";
      if (streamRes.ok && streamRes.body && typeof streamRes.body.getReader === "function" && contentType.includes("text/event-stream")) {
        usedStreaming = true;
        const reader = streamRes.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";
        let accumulatedReply = "";
        let donePayload = null;
        const activeToolChips = new Map();

        const handleSseEvent = (evName, rawData) => {
          if (!rawData) return;
          let payload = {};
          try {
            payload = JSON.parse(rawData);
          } catch (_) {
            payload = { text: rawData };
          }

          if (evName === "status") {
            streamBubble.metaEl.textContent = payload.message || "分析中...";
          } else if (evName === "tool_start") {
            const tName = payload.tool || "tool";
            const chip = document.createElement("span");
            chip.className = "stream-tool-chip";
            chip.textContent = `⚙ 執行中: ${tName}`;
            streamBubble.toolsBar.appendChild(chip);
            activeToolChips.set(tName, chip);
          } else if (evName === "tool_result") {
            const tName = payload.tool || "tool";
            const chip = activeToolChips.get(tName) || document.createElement("span");
            chip.className = "stream-tool-chip done";
            chip.textContent = `✓ ${tName}`;
            if (!chip.parentNode) streamBubble.toolsBar.appendChild(chip);
          } else if (evName === "token") {
            accumulatedReply += String(payload.text || "");
            renderSafeMarkdown(streamBubble.bodyEl, accumulatedReply);
          } else if (evName === "done") {
            donePayload = payload;
          }
          streamBubble.log.scrollTop = streamBubble.log.scrollHeight;
        };

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const blocks = buffer.split(/\r?\n\r?\n/);
          buffer = blocks.pop() || "";

          for (const block of blocks) {
            if (!block.trim()) continue;
            let evName = "message";
            const dataLines = [];
            block.split(/\r?\n/).forEach((ln) => {
              if (ln.startsWith("event:")) {
                evName = ln.slice(6).trim();
              } else if (ln.startsWith("data:")) {
                dataLines.push(ln.slice(5).trimStart());
              }
            });
            handleSseEvent(evName, dataLines.join("\n"));
          }
        }

        if (buffer.trim()) {
          let evName = "message";
          const dataLines = [];
          buffer.split(/\r?\n/).forEach((ln) => {
            if (ln.startsWith("event:")) evName = ln.slice(6).trim();
            else if (ln.startsWith("data:")) dataLines.push(ln.slice(5).trimStart());
          });
          handleSseEvent(evName, dataLines.join("\n"));
        }

        if (donePayload) {
          await finalizeResponse(
            donePayload.reply || accumulatedReply,
            donePayload.provider,
            donePayload.model,
            donePayload.structured_results
          );
        } else {
          await finalizeResponse(accumulatedReply, "claude-stream", "", null);
        }
      }

      if (!usedStreaming) {
        const res = await apiFetch("/api/agent/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: requestBody,
        });
        const data = await res.json();
        await finalizeResponse(data.reply || "", data.provider, data.model, data.structured_results);
      }
    } catch (err) {
      streamBubble.div.remove();
      if (!err.message.includes("401")) {
        appendMsg("Agent 連線錯誤: " + err.message, "bot");
      }
    }
  });
}

async function loadLlmModels() {
  const badge = document.getElementById("llm-status-badge");
  const modelSelect = document.getElementById("local-model-select");
  try {
    const res = await apiFetch("/api/agent/models");
    const info = await res.json();
    modelSelect.replaceChildren();
    if (info.local_models && info.local_models.length > 0) {
      info.local_models.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m;
        opt.textContent = m;
        if (m === info.default_local_model) opt.selected = true;
        modelSelect.appendChild(opt);
      });
    } else {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "未偵測到本機模型";
      modelSelect.appendChild(opt);
    }

    if (info.anthropic_configured && info.local_llm_available) {
      badge.textContent = "Claude + Local LLM";
      badge.className = "cap-tag yes";
    } else if (info.local_llm_available) {
      badge.textContent = `Local LLM (${info.local_llm_backend})`;
      badge.className = "cap-tag yes";
    } else if (info.anthropic_configured) {
      badge.textContent = "Claude Live";
      badge.className = "cap-tag yes";
    } else {
      badge.textContent = "離線規則模式";
      badge.className = "cap-tag no";
    }
  } catch (_) {
    badge.textContent = "離線規則模式";
    badge.className = "cap-tag no";
  }
}

function appendMsg(text, cls, meta = "") {
  const log = document.getElementById("chat-log");
  const div = document.createElement("div");
  div.className = `msg ${cls}`;
  if (meta) {
    const metaEl = document.createElement("div");
    metaEl.className = "msg-meta";
    metaEl.textContent = meta;
    div.appendChild(metaEl);
  }
  const body = document.createElement("div");
  if (cls === "bot") {
    renderSafeMarkdown(body, text);
  } else {
    body.textContent = text;
  }
  div.appendChild(body);
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return div;
}


/* ==================== Discovery Studio 3Dmol.js & Canvas Fallback ==================== */

function init3DmolAndToolbar() {
  const container = document.getElementById("viewer-3dmol");
  const canvas = document.getElementById("viewer-3d");
  const badge = document.getElementById("viewer-engine-badge");
  const toggleBtn = document.getElementById("btn-toggle-renderer");

  const syncModeUI = () => {
    if (!container || !canvas) return;
    if (use3Dmol && viewer3Dmol) {
      container.classList.remove("hidden");
      canvas.classList.add("hidden");
      if (badge) {
        badge.textContent = "3Dmol.js WebGL";
        badge.className = "cap-tag yes";
      }
      if (toggleBtn) toggleBtn.textContent = "切換 Canvas";
    } else {
      container.classList.add("hidden");
      canvas.classList.remove("hidden");
      if (badge) {
        badge.textContent = typeof window.$3Dmol !== "undefined" ? "Canvas 檢視模式" : "Canvas 離線備援";
        badge.className = "cap-tag no";
      }
      if (toggleBtn) {
        toggleBtn.textContent = "切換 3Dmol.js";
        toggleBtn.disabled = typeof window.$3Dmol === "undefined";
      }
    }
  };

  if (container && typeof window.$3Dmol !== "undefined") {
    try {
      viewer3Dmol = window.$3Dmol.createViewer(container, {
        backgroundColor: "#090e1a",
      });
      use3Dmol = true;
    } catch (err) {
      console.warn("3Dmol.js WebGL init failed, falling back to Canvas:", err);
      viewer3Dmol = null;
      use3Dmol = false;
    }
  } else {
    use3Dmol = false;
  }
  syncModeUI();

  const bindStyleToggle = (id, key) => {
    const el = document.getElementById(id);
    if (!el) return;
    current3DStyle[key] = Boolean(el.checked);
    el.addEventListener("change", () => {
      current3DStyle[key] = Boolean(el.checked);
      renderActive3DViewer();
    });
  };
  bindStyleToggle("chk-3d-cartoon", "cartoon");
  bindStyleToggle("chk-3d-surface", "surface");
  bindStyleToggle("chk-3d-sticks", "sticks");
  bindStyleToggle("chk-3d-labels", "labels");
  bindStyleToggle("chk-3d-pockets", "pockets");

  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      if (typeof window.$3Dmol === "undefined") {
        showStatusBanner("3Dmol.js 尚未載入（可能處於離線環境），目前使用內建 HTML5 Canvas 備援。", "info");
        return;
      }
      if (!viewer3Dmol && container) {
        try {
          viewer3Dmol = window.$3Dmol.createViewer(container, { backgroundColor: "#090e1a" });
        } catch (err) {
          showStatusBanner(`無法初始化 3Dmol.js WebGL: ${err.message}`, "error");
          return;
        }
      }
      use3Dmol = !use3Dmol;
      syncModeUI();
      renderActive3DViewer();
    });
  }

  const refresh2DBtn = document.getElementById("btn-refresh-2d");
  if (refresh2DBtn) {
    refresh2DBtn.addEventListener("click", () => {
      if (currentPoseMeta) {
        loadAndRenderInteraction2D(currentPoseMeta);
      } else {
        showStatusBanner("請先載入對接構型後再分析 2D 交互作用圖。", "info");
      }
    });
  }
}

function parseResidueToken(token) {
  const cleaned = String(token || "").trim().toUpperCase();
  if (!cleaned) return null;
  // Supports "CYS12", "A:CYS12", "CYS-12", "CYS 12"
  const m = cleaned.match(/(?:([A-Z]):)?([A-Z]{3})[^0-9-]*(-?\d+)/);
  if (!m) return null;
  return { chain: m[1] || null, resn: m[2], resi: parseInt(m[3], 10) };
}

const POCKET_SPHERE_COLORS = ["#2dd4bf", "#38bdf8", "#fbbf24", "#a78bfa", "#fb7185", "#34d399"];

async function fetchFullReceptorPdb(pdbId) {
  const key = String(pdbId || "").trim().toUpperCase();
  if (!key) return null;
  if (fullReceptorPdbCache.has(key)) {
    return fullReceptorPdbCache.get(key);
  }
  try {
    const res = await apiFetch(`/api/targets/${encodeURIComponent(key)}/pdb`);
    const data = await res.json();
    const content = typeof data?.pdb_content === "string" && data.pdb_content.trim()
      ? data.pdb_content
      : null;
    fullReceptorPdbCache.set(key, content);
    return content;
  } catch (err) {
    if (err.status === 401 || err.message.includes("401")) {
      return null;
    }
    if (err.status === 404) {
      fullReceptorPdbCache.set(key, null);
      return null;
    }
    console.warn(`Full receptor PDB fetch skipped for ${key}:`, err.message);
    return null;
  }
}

function extractRawCovalentBonds(pdbText) {
  if (!pdbText) return [];
  const atoms = new Map();
  const lines = pdbText.split(/\r?\n/);
  const hasExplicitLig = /^HETATM.{11}(LIG|UNL)/m.test(pdbText);
  const solventOrIon = new Set(["HOH", "WAT", "DOD", "MG", "ZN", "CA", "NA", "K", "FE", "MN", "CL"]);

  lines.forEach((line) => {
    if (line.startsWith("ATOM") || line.startsWith("HETATM")) {
      const serial = parseInt(line.slice(6, 11).trim(), 10);
      const resName = line.slice(17, 20).trim();
      const x = parseFloat(line.slice(30, 38));
      const y = parseFloat(line.slice(38, 46));
      const z = parseFloat(line.slice(46, 54));
      if (!Number.isFinite(serial) || !Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return;
      const isLig = line.startsWith("HETATM") && (
        hasExplicitLig ? (resName === "LIG" || resName === "UNL") : !solventOrIon.has(resName)
      );
      atoms.set(serial, { x, y, z, isLig });
    }
  });

  const pairs = [];
  const seen = new Set();
  lines.forEach((line) => {
    if (!line.startsWith("CONECT")) return;
    const a = parseInt(line.slice(6, 11).trim(), 10);
    const atomA = atoms.get(a);
    if (!atomA) return;
    for (let col = 11; col < 31; col += 5) {
      const raw = line.slice(col, col + 5).trim();
      if (!raw) continue;
      const b = parseInt(raw, 10);
      const atomB = atoms.get(b);
      if (!atomB || a === b || atomA.isLig === atomB.isLig) continue;
      const key = a < b ? `${a}-${b}` : `${b}-${a}`;
      if (seen.has(key)) continue;
      seen.add(key);
      pairs.push({
        start: { x: atomA.x, y: atomA.y, z: atomA.z },
        end: { x: atomB.x, y: atomB.y, z: atomB.z },
      });
    }
  });
  return pairs;
}

function renderActive3DViewer() {
  if (use3Dmol && viewer3Dmol) {
    render3DmolPose(currentPoseMeta);
  } else {
    render3DScene();
  }
}

async function render3DmolPose(pose) {
  if (!viewer3Dmol) return;
  const gen = ++render3DmolGen;

  const isRedockOverlay = Boolean(redockOverlayActive && lastRedockResult);
  const overlayIndices = Array.from(selectedOverlayPoseIndices)
    .filter((i) => Boolean(latestReport?.docking_poses?.[i]?.pdb_block))
    .sort((a, b) => a - b);
  const isMultiPoseOverlay = !isRedockOverlay && overlayIndices.length >= 2;

  const targetPdbId = String(
    isRedockOverlay
      ? lastRedockResult.pdb_id
      : (currentPosePdbId ||
          pose?.pdb_id ||
          latestReport?.target?.pdb_id ||
          lastDetectedPocketsPdbId ||
          document.getElementById("pdb-id")?.value ||
          "")
  ).trim();

  const fullPdbContent = targetPdbId ? await fetchFullReceptorPdb(targetPdbId) : null;
  if (gen !== render3DmolGen || !use3Dmol || !viewer3Dmol) return;

  try {
    viewer3Dmol.resize();
    viewer3Dmol.clear();
    viewer3Dmol.removeAllLabels();
    viewer3Dmol.removeAllSurfaces();
    viewer3Dmol.removeAllShapes();

    const badge = document.getElementById("viewer-engine-badge");
    const hasPose = Boolean(pose && pose.pdb_block);
    const hasPocketsForTarget =
      Boolean(current3DStyle.pockets) &&
      lastDetectedPockets.length > 0 &&
      (!lastDetectedPocketsPdbId || !targetPdbId || lastDetectedPocketsPdbId.toUpperCase() === targetPdbId.toUpperCase());

    if (!isRedockOverlay && !isMultiPoseOverlay && !hasPose && !fullPdbContent) {
      if (badge) {
        badge.textContent = "3Dmol.js WebGL";
        badge.className = "cap-tag yes";
      }
      viewer3Dmol.render();
      return;
    }

    let fullModel = null;
    if (fullPdbContent) {
      fullModel = viewer3Dmol.addModel(fullPdbContent, "pdb");
      // Hide co-crystallized HETATM/waters on the full crystal background so the docked ligand stands out
      viewer3Dmol.setStyle({ model: fullModel, hetflag: true }, {});
      if (current3DStyle.cartoon) {
        viewer3Dmol.setStyle(
          { model: fullModel, hetflag: false },
          { cartoon: { color: "spectrum", opacity: 0.56 } }
        );
      } else {
        viewer3Dmol.setStyle(
          { model: fullModel, hetflag: false },
          { line: { color: "#64748b", opacity: 0.32 } }
        );
      }
    }

    let zoomSel = null;

    if (isRedockOverlay) {
      if (lastRedockResult.crystal_ligand_pdb) {
        const crysModel = viewer3Dmol.addModel(lastRedockResult.crystal_ligand_pdb, "pdb");
        const crysSel = { model: crysModel, hetflag: true };
        viewer3Dmol.setStyle(crysSel, { stick: { radius: 0.24, colorscheme: "cyanCarbon" } });
        viewer3Dmol.addLabel(`晶體配體 (${lastRedockResult.ligand_resname || "Crystal"})`, {
          fontSize: 10.5,
          fontColor: "#67e8f9",
          backgroundColor: "rgba(15, 23, 42, 0.85)",
          borderColor: "#06b6d4",
          borderThickness: 1,
          inFront: true,
        }, crysSel);
        zoomSel = crysSel;
      }
      if (lastRedockResult.redocked_pdb) {
        const redockModel = viewer3Dmol.addModel(lastRedockResult.redocked_pdb, "pdb");
        const hasExplicit = /^HETATM.{11}(LIG|UNL)/m.test(lastRedockResult.redocked_pdb);
        const redockLigSel = hasExplicit
          ? { model: redockModel, hetflag: true, resn: ["LIG", "UNL"] }
          : { model: redockModel, hetflag: true, not: { resn: ["HOH", "WAT", "DOD", "MG", "ZN", "NA", "CL"] } };
        viewer3Dmol.setStyle({ model: redockModel, hetflag: false }, { line: { colorscheme: "default", opacity: 0.35 } });
        viewer3Dmol.setStyle(redockLigSel, { stick: { radius: 0.2, colorscheme: "greenCarbon" } });
        viewer3Dmol.addLabel(`重對接 Pose (RMSD ${lastRedockResult.rmsd_a} Å)`, {
          fontSize: 10.5,
          fontColor: "#86efac",
          backgroundColor: "rgba(15, 23, 42, 0.85)",
          borderColor: "#22c55e",
          borderThickness: 1,
          inFront: true,
        }, redockLigSel);
        if (!zoomSel) zoomSel = redockLigSel;
      }
      if (badge) {
        badge.textContent = `3Dmol.js · Redocking 疊合 (${targetPdbId} · ${lastRedockResult.rmsd_a} Å)`;
        badge.className = "cap-tag yes";
      }
    } else if (isMultiPoseOverlay) {
      overlayIndices.forEach((pIdx, orderIdx) => {
        const pItem = latestReport.docking_poses[pIdx];
        const palette = POSE_OVERLAY_COLORS[pIdx % POSE_OVERLAY_COLORS.length];
        const m = viewer3Dmol.addModel(pItem.pdb_block, "pdb");
        const hasExp = /^HETATM.{11}(LIG|UNL)/m.test(pItem.pdb_block);
        const ligSel = hasExp
          ? { model: m, hetflag: true, resn: ["LIG", "UNL"] }
          : { model: m, hetflag: true, not: { resn: ["HOH", "WAT", "DOD", "MG", "ZN", "NA", "CL"] } };
        const recSel = { model: m, hetflag: false };
        if (orderIdx === 0) {
          zoomSel = ligSel;
          if (!fullModel && current3DStyle.cartoon) {
            viewer3Dmol.setStyle(recSel, { cartoon: { color: "spectrum", opacity: 0.85 }, line: { opacity: 0.25 } });
          } else {
            viewer3Dmol.setStyle(recSel, { line: { colorscheme: "default", opacity: 0.34 } });
          }
          if (current3DStyle.surface && window.$3Dmol?.SurfaceType) {
            try {
              viewer3Dmol.addSurface(window.$3Dmol.SurfaceType.VDW, { opacity: 0.28, color: "#38bdf8" }, recSel);
            } catch (_) {}
          }
        } else {
          viewer3Dmol.setStyle(recSel, {});
        }
        if (current3DStyle.sticks) {
          viewer3Dmol.setStyle(ligSel, { stick: { radius: 0.2, colorscheme: palette.scheme } });
        } else {
          viewer3Dmol.setStyle(ligSel, { sphere: { scale: 0.3, colorscheme: palette.scheme } });
        }
        if (current3DStyle.labels) {
          viewer3Dmol.addLabel(`${pItem.mol_id} (${pItem.binding_energy_kcal})`, {
            fontSize: 10,
            fontColor: "#f8fafc",
            backgroundColor: "rgba(15, 23, 42, 0.82)",
            borderColor: palette.dot,
            borderThickness: 1,
            inFront: true,
          }, ligSel);
        }
      });
      if (badge) {
        badge.textContent = `3Dmol.js · 多 Pose 疊合 (${overlayIndices.length} 個構型)`;
        badge.className = "cap-tag yes";
      }
    } else if (hasPose) {
      const poseModel = viewer3Dmol.addModel(pose.pdb_block, "pdb");
      const hasExplicitLig = /^HETATM.{11}(LIG|UNL)/m.test(pose.pdb_block);
      const ligSel = hasExplicitLig
        ? { model: poseModel, hetflag: true, resn: ["LIG", "UNL"] }
        : { model: poseModel, hetflag: true, not: { resn: ["HOH", "WAT", "DOD", "MG", "ZN", "NA", "CL"] } };
      const recSel = { model: poseModel, hetflag: false };
      zoomSel = ligSel;

      // Receptor pocket context: if full crystal ribbon is already shown, draw pocket lines subtly; otherwise cartoon
      if (fullModel) {
        viewer3Dmol.setStyle(recSel, {
          line: { colorscheme: "default", opacity: 0.38 },
        });
      } else if (current3DStyle.cartoon) {
        viewer3Dmol.setStyle(recSel, {
          cartoon: { color: "spectrum", opacity: 0.9 },
          line: { colorscheme: "default", opacity: 0.32 },
        });
      } else {
        viewer3Dmol.setStyle(recSel, {
          line: { colorscheme: "default", opacity: 0.65 },
        });
      }

      // Binding Pocket Surface (focused around pocket residues so the full ribbon remains clear)
      if (current3DStyle.surface && window.$3Dmol?.SurfaceType) {
        try {
          viewer3Dmol.addSurface(
            window.$3Dmol.SurfaceType.VDW,
            { opacity: 0.34, color: "#38bdf8" },
            recSel
          );
        } catch (surfErr) {
          console.warn("3Dmol surface warning:", surfErr);
        }
      }

      // Ligand Stick / Sphere
      if (current3DStyle.sticks) {
        viewer3Dmol.setStyle(ligSel, {
          stick: { radius: 0.22, colorscheme: "greenCarbon" },
        });
      } else {
        viewer3Dmol.setStyle(ligSel, {
          sphere: { scale: 0.34, colorscheme: "greenCarbon" },
        });
      }

      // Covalent bond & Key Interacting Residue Labels
      if (current3DStyle.labels) {
        const labeledSet = new Set();
        if (pose.covalent_residue) {
          const covParsed = parseResidueToken(pose.covalent_residue);
          if (covParsed) {
            const covSel = { model: poseModel, hetflag: false, resi: covParsed.resi, resn: covParsed.resn };
            if (covParsed.chain) covSel.chain = covParsed.chain;
            viewer3Dmol.addStyle(covSel, { stick: { radius: 0.24, color: "#facc15" } });
            const covText = pose.covalent_bond_distance_a != null
              ? `${covParsed.resn}${covParsed.resi} (共價 ${pose.covalent_bond_distance_a} Å)`
              : `${covParsed.resn}${covParsed.resi} (共價)`;
            viewer3Dmol.addLabel(covText, {
              fontSize: 11,
              fontColor: "#fef08a",
              backgroundColor: "rgba(15, 23, 42, 0.85)",
              borderColor: "#facc15",
              borderThickness: 1,
              inFront: true,
            }, covSel);
            labeledSet.add(`${covParsed.resn}${covParsed.resi}`);
          }
        }

        if (pose.is_covalent && typeof viewer3Dmol.addCylinder === "function") {
          const covPairs = extractRawCovalentBonds(pose.pdb_block);
          covPairs.forEach((pair) => {
            viewer3Dmol.addCylinder({
              start: pair.start,
              end: pair.end,
              radius: 0.14,
              color: "#f43f5e",
              dashed: true,
              dashLength: 0.22,
              gapLength: 0.12,
            });
          });
        }

        (pose.interacting_residues || []).slice(0, 8).forEach((resToken) => {
          const parsed = parseResidueToken(resToken);
          if (!parsed) return;
          const key = `${parsed.resn}${parsed.resi}`;
          if (labeledSet.has(key)) return;
          labeledSet.add(key);
          const sel = { model: poseModel, hetflag: false, resi: parsed.resi, resn: parsed.resn };
          if (parsed.chain) sel.chain = parsed.chain;
          viewer3Dmol.addStyle(sel, { stick: { radius: 0.14, colorscheme: "cyanCarbon" } });
          viewer3Dmol.addLabel(key, {
            fontSize: 10,
            fontColor: "#bae6fd",
            backgroundColor: "rgba(15, 23, 42, 0.72)",
            inFront: true,
          }, sel);
        });
      }
    }

    // Detected Top-K Binding Pocket Spheres & Labels (from Tab 6)
    if (hasPocketsForTarget && typeof viewer3Dmol.addSphere === "function") {
      lastDetectedPockets.forEach((p, idx) => {
        if (!Array.isArray(p.center) || p.center.length !== 3) return;
        const [x, y, z] = p.center.map(Number);
        if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return;
        const vol = Math.max(80, Number(p.volume_a3 || 260));
        const radius = Math.max(2.0, Math.min(5.8, Math.cbrt((3 * vol) / (4 * Math.PI)) * 0.58));
        const color = POCKET_SPHERE_COLORS[idx % POCKET_SPHERE_COLORS.length];

        viewer3Dmol.addSphere({
          center: { x, y, z },
          radius,
          color,
          opacity: 0.34,
        });
        viewer3Dmol.addLabel(
          `${p.pocket_id || `POCKET-${idx + 1}`} (D=${Number(p.druggability_score ?? 0).toFixed(2)})`,
          {
            position: { x, y, z },
            fontSize: 10,
            fontColor: "#f8fafc",
            backgroundColor: "rgba(11, 16, 32, 0.82)",
            borderColor: color,
            borderThickness: 1,
            inFront: true,
          }
        );
      });
    }

    if (badge && !isRedockOverlay && !isMultiPoseOverlay) {
      const modeTag = fullModel ? `3Dmol.js WebGL · 完整蛋白 ${targetPdbId}` : "3Dmol.js WebGL";
      badge.textContent = hasPocketsForTarget ? `${modeTag} + 口袋球體` : modeTag;
      badge.className = "cap-tag yes";
    }

    if (zoomSel) {
      viewer3Dmol.zoomTo(zoomSel);
    } else {
      viewer3Dmol.zoomTo();
    }
    viewer3Dmol.render();
  } catch (err) {
    console.warn("3Dmol render failed, falling back to Canvas:", err);
    use3Dmol = false;
    const container = document.getElementById("viewer-3dmol");
    const canvas = document.getElementById("viewer-3d");
    if (container) container.classList.add("hidden");
    if (canvas) canvas.classList.remove("hidden");
    render3DScene();
  }
}

/* ==================== Co-Crystal Redocking Validation ==================== */

function initRedockControls() {
  const runBtn = document.getElementById("btn-run-redock");
  const view3DBtn = document.getElementById("btn-redock-view-3d");
  if (runBtn) {
    runBtn.addEventListener("click", runRedockingValidation);
  }
  if (view3DBtn) {
    view3DBtn.addEventListener("click", () => {
      if (!lastRedockResult) return;
      redockOverlayActive = true;
      currentPosePdbId = lastRedockResult.pdb_id || currentPosePdbId;
      if (lastRedockResult.redocked_pdb) {
        parsePDB(lastRedockResult.redocked_pdb, null);
      }
      renderActive3DViewer();
    });
  }
}

async function runRedockingValidation() {
  const btn = document.getElementById("btn-run-redock");
  const viewBtn = document.getElementById("btn-redock-view-3d");
  const box = document.getElementById("redock-result-box");
  const pdbId = (document.getElementById("redock-pdb-id")?.value || "").trim() || "6OIM";
  const ligResn = (document.getElementById("redock-ligand-resname")?.value || "").trim() || null;

  btn.disabled = true;
  btn.textContent = "驗證中...";
  try {
    const cachedPdb = fullReceptorPdbCache.get(pdbId.toUpperCase()) || null;
    const res = await apiFetch("/api/modules/redock", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pdb_id: pdbId,
        pdb_content: cachedPdb,
        ligand_resname: ligResn,
        execution_mode: document.getElementById("execution-mode")?.value || "local",
      }),
    });
    const data = await res.json();
    lastRedockResult = data;
    if (viewBtn) viewBtn.disabled = false;
    renderRedockResult(data);
    showStatusBanner(
      `Redocking 驗證完成 (${data.pdb_id} · ${data.ligand_resname})：RMSD = ${data.rmsd_a} Å (${data.status})。`,
      data.status === "pass" ? "success" : "info"
    );
  } catch (err) {
    if (box) box.textContent = `Redocking 驗證失敗：${err.message}`;
    if (!err.message.includes("401")) {
      showStatusBanner(`Redocking 驗證失敗：${err.message}`, "error");
    }
  } finally {
    btn.disabled = false;
    btn.textContent = "Redocking 驗證";
  }
}

function renderRedockResult(data) {
  const box = document.getElementById("redock-result-box");
  if (!box) return;
  box.replaceChildren();
  box.className = "";

  const statusMap = {
    pass: { label: "🟢 綠燈 PASS (< 2.0 Å)", cls: "pass" },
    warning: { label: "🟡 黃燈 WARNING (2.0–3.0 Å)", cls: "warning" },
    fail: { label: "🔴 紅燈 FAIL (> 3.0 Å)", cls: "fail" },
  };
  const st = statusMap[data.status] || statusMap.warning;

  const strip = document.createElement("div");
  strip.className = "metrics-strip";
  strip.style.marginTop = "0";

  const badge = document.createElement("span");
  badge.className = `traffic-badge ${st.cls}`;
  badge.textContent = st.label;
  strip.appendChild(badge);

  const items = [
    { label: "PDB / 共結晶配體", value: `${data.pdb_id} · ${data.ligand_resname}` },
    { label: "RMSD", value: `${data.rmsd_a} Å` },
    { label: "Vina Score", value: `${data.docking_score_kcal} kcal/mol` },
    {
      label: "晶體中心",
      value: Array.isArray(data.crystal_center)
        ? `(${data.crystal_center.map((v) => Number(v).toFixed(1)).join(", ")})`
        : "-",
    },
  ];
  items.forEach(({ label, value }) => {
    const pill = document.createElement("span");
    pill.className = "metric-pill";
    pill.appendChild(document.createTextNode(`${label}: `));
    const strong = document.createElement("strong");
    strong.textContent = String(value);
    pill.appendChild(strong);
    strip.appendChild(pill);
  });
  box.appendChild(strip);
}

/* ==================== Discovery Studio 2D Interaction Diagram (Pure SVG) ==================== */

function resolvePoseSmiles(pose) {
  if (pose?.smiles) return pose.smiles;
  if (pose?.mol_id && latestReport?.generated_molecules) {
    const found = latestReport.generated_molecules.find((m) => m.mol_id === pose.mol_id);
    if (found?.smiles) return found.smiles;
  }
  return (document.getElementById("seed-smiles")?.value || "").trim();
}

function resetInteraction2DView(message) {
  const wrap = document.getElementById("interaction-2d-wrap");
  const summaryEl = document.getElementById("interaction-2d-summary");
  const statusEl = document.getElementById("interaction-2d-status");
  if (summaryEl) summaryEl.replaceChildren();
  if (statusEl) statusEl.textContent = message || "";
  if (wrap) {
    wrap.replaceChildren();
    const ph = document.createElement("div");
    ph.className = "empty-placeholder";
    ph.textContent = message || "尚無 2D 交互作用圖資料。";
    wrap.appendChild(ph);
  }
}

async function loadAndRenderInteraction2D(pose) {
  const statusEl = document.getElementById("interaction-2d-status");
  if (!pose || !pose.pdb_block) {
    resetInteraction2DView("當前對接構型缺少 PDB 座標，無法分析 2D 交互作用。");
    return;
  }
  const smiles = resolvePoseSmiles(pose);
  if (!smiles) {
    resetInteraction2DView("缺少配體 SMILES，無法繪製 2D 結構與殘基交互作用圖。");
    return;
  }

  if (statusEl) statusEl.textContent = `正在分析 ${pose.pose_id} 的 2D 配體-殘基交互作用...`;
  try {
    const res = await apiFetch("/api/modules/interaction-2d", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pdb_block: pose.pdb_block,
        smiles,
      }),
    });
    const data = await res.json();
    lastInteraction2D = data;
    renderInteraction2DSVG(data, pose);
  } catch (err) {
    if (!err.message.includes("401")) {
      resetInteraction2DView(`2D 交互作用分析失敗：${err.message}`);
    }
  }
}

function createSvgEl(tag, attrs = {}) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attrs).forEach(([k, v]) => {
    if (v !== undefined && v !== null) el.setAttribute(k, String(v));
  });
  return el;
}

function renderInteraction2DSVG(data, pose) {
  const wrap = document.getElementById("interaction-2d-wrap");
  const summaryEl = document.getElementById("interaction-2d-summary");
  const statusEl = document.getElementById("interaction-2d-status");
  if (!wrap) return;

  const summary = data.summary || {};
  setMetricsPills(summaryEl, [
    { label: "總交互作用", value: data.total_interactions ?? (data.interactions || []).length },
    { label: "共價鍵", value: summary.covalent ?? 0 },
    { label: "氫鍵", value: summary.hbond ?? 0 },
    { label: "鹽橋", value: summary.salt_bridge ?? 0 },
    { label: "π-π 堆積", value: summary.pi_stacking ?? 0 },
    { label: "鹵鍵", value: summary.halogen ?? 0 },
    { label: "疏水接觸", value: summary.hydrophobic ?? 0 },
  ]);

  if (statusEl) {
    statusEl.textContent = `${pose?.pose_id || "Ligand"} · 偵測 ${(data.residues || []).length} 個口袋殘基、${data.total_interactions ?? 0} 條分子間作用力`;
  }

  const W = 760;
  const H = 430;
  const CX = W / 2;
  const CY = H / 2;

  const svg = createSvgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": "2D 配體-殘基交互作用圖",
  });

  // Subtle pocket contour rings
  svg.appendChild(createSvgEl("ellipse", {
    cx: CX,
    cy: CY,
    rx: 255,
    ry: 172,
    fill: "rgba(30, 41, 59, 0.25)",
    stroke: "rgba(76, 201, 240, 0.16)",
    "stroke-width": 1.2,
    "stroke-dasharray": "6,6",
  }));
  svg.appendChild(createSvgEl("ellipse", {
    cx: CX,
    cy: CY,
    rx: 155,
    ry: 112,
    fill: "rgba(15, 23, 42, 0.45)",
    stroke: "rgba(148, 163, 184, 0.12)",
    "stroke-width": 1,
  }));

  // Normalize ligand 2D atom coordinates into central zone
  const atoms = data.ligand_atoms || [];
  const bonds = data.ligand_bonds || [];
  const atomPosMap = new Map();

  if (atoms.length > 0) {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    atoms.forEach((a) => {
      if (a.x < minX) minX = a.x;
      if (a.x > maxX) maxX = a.x;
      if (a.y < minY) minY = a.y;
      if (a.y > maxY) maxY = a.y;
    });
    const spanX = Math.max(1e-3, maxX - minX);
    const spanY = Math.max(1e-3, maxY - minY);
    const midX = (minX + maxX) * 0.5;
    const midY = (minY + maxY) * 0.5;
    const scale = Math.min(230 / spanX, 165 / spanY, 32);

    atoms.forEach((a) => {
      const sx = CX + (a.x - midX) * scale;
      const sy = CY - (a.y - midY) * scale;
      atomPosMap.set(a.idx, { ...a, sx, sy });
    });
  }

  // Place interacting residues cleanly on an outer elliptical ring
  const residues = data.residues || [];
  const resPosMap = new Map();
  residues.forEach((r, idx) => {
    const angleRad = Number.isFinite(r.angle_deg)
      ? (r.angle_deg * Math.PI) / 180
      : (Math.PI * 2 * idx) / Math.max(1, residues.length) - Math.PI / 2;
    const rx = CX + Math.cos(angleRad) * 288;
    const ry = CY + Math.sin(angleRad) * 172;
    const clampedX = Math.max(54, Math.min(W - 54, rx));
    const clampedY = Math.max(40, Math.min(H - 40, ry));
    resPosMap.set(r.residue, { ...r, sx: clampedX, sy: clampedY });
  });

  // Layer 1: Interaction dashed lines & distance pills
  const interactionsLayer = createSvgEl("g", { class: "svg-interactions" });
  const seenPairs = new Set();
  (data.interactions || []).forEach((inter) => {
    const resNode = resPosMap.get(inter.residue);
    if (!resNode) return;
    const atomNode = atomPosMap.get(inter.ligand_atom_idx) || { sx: CX, sy: CY };
    const pairKey = `${inter.residue}-${inter.type}`;
    if (seenPairs.has(pairKey)) return;
    seenPairs.add(pairKey);

    const style = INTERACTION_2D_STYLES[inter.type] || INTERACTION_2D_STYLES.hydrophobic;
    const lineAttrs = {
      x1: atomNode.sx.toFixed(1),
      y1: atomNode.sy.toFixed(1),
      x2: resNode.sx.toFixed(1),
      y2: resNode.sy.toFixed(1),
      stroke: style.color,
      "stroke-width": style.width,
      "stroke-opacity": 0.88,
    };
    if (style.dash) lineAttrs["stroke-dasharray"] = style.dash;
    interactionsLayer.appendChild(createSvgEl("line", lineAttrs));

    if (inter.distance != null) {
      const mx = atomNode.sx * 0.42 + resNode.sx * 0.58;
      const my = atomNode.sy * 0.42 + resNode.sy * 0.58;
      const pill = createSvgEl("rect", {
        x: (mx - 20).toFixed(1),
        y: (my - 8).toFixed(1),
        width: 40,
        height: 15,
        rx: 4,
        fill: "#0b1020",
        stroke: style.color,
        "stroke-width": 0.8,
        "fill-opacity": 0.9,
      });
      const txt = createSvgEl("text", {
        x: mx.toFixed(1),
        y: (my + 3).toFixed(1),
        fill: style.color,
        "font-size": 9.5,
        "font-family": "Segoe UI, sans-serif",
        "text-anchor": "middle",
        "font-weight": "600",
      });
      txt.textContent = `${Number(inter.distance).toFixed(1)}Å`;
      interactionsLayer.appendChild(pill);
      interactionsLayer.appendChild(txt);
    }
  });
  svg.appendChild(interactionsLayer);

  // Layer 2: Ligand 2D Chemical Structure Bonds
  const bondsLayer = createSvgEl("g", { class: "svg-bonds" });
  bonds.forEach((b) => {
    const a1 = atomPosMap.get(b.begin_idx);
    const a2 = atomPosMap.get(b.end_idx);
    if (!a1 || !a2) return;
    const dx = a2.sx - a1.sx;
    const dy = a2.sy - a1.sy;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len;
    const ny = dx / len;
    const order = Number(b.order || 1);

    const drawBondLine = (off, dashed = false) => {
      const attrs = {
        x1: (a1.sx + nx * off).toFixed(1),
        y1: (a1.sy + ny * off).toFixed(1),
        x2: (a2.sx + nx * off).toFixed(1),
        y2: (a2.sy + ny * off).toFixed(1),
        stroke: "#e2e8f0",
        "stroke-width": dashed ? 1.5 : 2.1,
        "stroke-linecap": "round",
      };
      if (dashed) attrs["stroke-dasharray"] = "3,3";
      bondsLayer.appendChild(createSvgEl("line", attrs));
    };

    if (b.is_aromatic || order === 1.5) {
      drawBondLine(-1.7, false);
      drawBondLine(1.9, true);
    } else if (order >= 3) {
      drawBondLine(-3.0, false);
      drawBondLine(0, false);
      drawBondLine(3.0, false);
    } else if (order >= 2) {
      drawBondLine(-2.1, false);
      drawBondLine(2.1, false);
    } else {
      drawBondLine(0, false);
    }
  });
  svg.appendChild(bondsLayer);

  // Layer 3: Ligand Heteroatom Labels
  const atomsLayer = createSvgEl("g", { class: "svg-atoms" });
  atomPosMap.forEach((a) => {
    const sym = String(a.symbol || "C").toUpperCase();
    if (sym === "C" && !a.formal_charge) return;
    const cpk = CPK_COLORS[sym] || CPK_COLORS.C;
    atomsLayer.appendChild(createSvgEl("circle", {
      cx: a.sx.toFixed(1),
      cy: a.sy.toFixed(1),
      r: 8.5,
      fill: "#090e1a",
    }));
    const chargeStr = a.formal_charge > 0 ? "+" : (a.formal_charge < 0 ? "-" : "");
    const label = createSvgEl("text", {
      x: a.sx.toFixed(1),
      y: (a.sy + 4).toFixed(1),
      fill: cpk.fill,
      "font-size": 11.5,
      "font-weight": "700",
      "font-family": "Segoe UI, sans-serif",
      "text-anchor": "middle",
    });
    label.textContent = `${a.symbol}${chargeStr}`;
    atomsLayer.appendChild(label);
  });
  svg.appendChild(atomsLayer);

  // Layer 4: Outer Interacting Residue Circles
  const resLayer = createSvgEl("g", { class: "svg-residues" });
  resPosMap.forEach((r) => {
    const style = INTERACTION_2D_STYLES[r.primary_type] || INTERACTION_2D_STYLES.hydrophobic;
    const g = createSvgEl("g", {});
    const titleEl = createSvgEl("title", {});
    titleEl.textContent = `${r.residue} (${(r.interaction_types || [r.primary_type]).join(", ")}, min ${r.min_distance ?? "-"} Å)`;
    g.appendChild(titleEl);

    g.appendChild(createSvgEl("circle", {
      cx: r.sx.toFixed(1),
      cy: r.sy.toFixed(1),
      r: 27,
      fill: "#131a2e",
      stroke: style.color,
      "stroke-width": 2.3,
    }));
    g.appendChild(createSvgEl("circle", {
      cx: r.sx.toFixed(1),
      cy: r.sy.toFixed(1),
      r: 23,
      fill: style.badgeBg,
    }));

    const tName = createSvgEl("text", {
      x: r.sx.toFixed(1),
      y: (r.sy - 1).toFixed(1),
      fill: "#f8fafc",
      "font-size": 10.5,
      "font-weight": "700",
      "font-family": "Segoe UI, sans-serif",
      "text-anchor": "middle",
    });
    tName.textContent = r.residue;
    g.appendChild(tName);

    const tDist = createSvgEl("text", {
      x: r.sx.toFixed(1),
      y: (r.sy + 12).toFixed(1),
      fill: style.color,
      "font-size": 9,
      "font-family": "Segoe UI, sans-serif",
      "text-anchor": "middle",
    });
    tDist.textContent = style.label;
    g.appendChild(tDist);
    resLayer.appendChild(g);
  });
  svg.appendChild(resLayer);

  wrap.replaceChildren();
  wrap.appendChild(svg);
}

/* ==================== Tab 6: Blind Pocket Detection & 3D Pharmacophore ==================== */

function makeScoreBarCell(scoreFloat, maxVal = 1.0) {
  const td = document.createElement("td");
  const wrap = document.createElement("span");
  wrap.className = "score-bar-wrap";
  const pct = Math.max(0, Math.min(100, (Number(scoreFloat || 0) / maxVal) * 100));
  const bar = document.createElement("span");
  bar.className = "score-bar";
  const fill = document.createElement("span");
  fill.className = "score-bar-fill";
  fill.style.width = `${pct.toFixed(0)}%`;
  bar.appendChild(fill);
  const txt = document.createElement("strong");
  txt.textContent = Number(scoreFloat || 0).toFixed(2);
  wrap.appendChild(bar);
  wrap.appendChild(txt);
  td.appendChild(wrap);
  return td;
}

const BUILTIN_TARGET_PDB_IDS = new Set(["6OIM", "4I24", "6LU7", "2HYY"]);

function sanitizeCustomPdbId(rawValue) {
  const cleaned = String(rawValue || "")
    .trim()
    .replace(/\.[^/.]+$/, "")
    .replace(/[^A-Za-z0-9_-]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .toUpperCase()
    .slice(0, 32);
  return cleaned || "CUSTOM_TARGET";
}

async function ensureCustomPdbUploaded(rawPdbId, pdbContent) {
  const trimmedContent = String(pdbContent || "").trim();
  if (!trimmedContent) return null;

  const rawTrimmed = String(rawPdbId || "").trim();
  const desiredId = (!rawTrimmed || BUILTIN_TARGET_PDB_IDS.has(rawTrimmed.toUpperCase()))
    ? sanitizeCustomPdbId(lastUploadedPdbFilenameStem || "CUSTOM_TARGET")
    : sanitizeCustomPdbId(rawTrimmed);

  if (lastUploadedCustomPdb.content === trimmedContent && lastUploadedCustomPdb.pdbId === desiredId) {
    const pocketPdbEl = document.getElementById("pocket-pdb-id");
    const sidePdbEl = document.getElementById("pdb-id");
    if (pocketPdbEl) pocketPdbEl.value = desiredId;
    if (sidePdbEl) sidePdbEl.value = desiredId;
    fullReceptorPdbCache.set(desiredId.toUpperCase(), trimmedContent);
    return { pdb_id: desiredId, atom_count: null, cached: true };
  }

  const res = await apiFetch("/api/targets/upload", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      pdb_id: desiredId,
      pdb_content: trimmedContent,
    }),
  });
  const uploaded = await res.json();
  const cleanId = String(uploaded.pdb_id || desiredId).trim();

  const pocketPdbEl = document.getElementById("pocket-pdb-id");
  const sidePdbEl = document.getElementById("pdb-id");
  if (pocketPdbEl) pocketPdbEl.value = cleanId;
  if (sidePdbEl) sidePdbEl.value = cleanId;
  fullReceptorPdbCache.set(cleanId.toUpperCase(), trimmedContent);
  lastUploadedCustomPdb = { pdbId: cleanId, content: trimmedContent };
  return uploaded;
}

function initPocketPharmaControls() {
  const pdbFileInput = document.getElementById("pocket-pdb-file");
  const pdbTextarea = document.getElementById("pocket-pdb-content");
  const pocketPdbIdInput = document.getElementById("pocket-pdb-id");
  const clearPdbBtn = document.getElementById("btn-clear-pocket-pdb");
  const detectBtn = document.getElementById("btn-detect-pockets");

  if (pdbFileInput && pdbTextarea) {
    pdbFileInput.addEventListener("change", () => {
      const file = pdbFileInput.files?.[0];
      if (!file) return;
      const stem = sanitizeCustomPdbId(file.name);
      lastUploadedPdbFilenameStem = stem;
      if (pocketPdbIdInput) {
        pocketPdbIdInput.value = stem;
      }
      const reader = new FileReader();
      reader.onload = () => {
        pdbTextarea.value = String(reader.result || "");
        showStatusBanner(
          `已載入自訂 PDB 檔案：${file.name}（預設 ID：${stem}，共 ${pdbTextarea.value.length} 字元），點擊偵測或套用口袋將自動上傳儲存。`,
          "info"
        );
      };
      reader.readAsText(file);
    });
  }

  if (clearPdbBtn) {
    clearPdbBtn.addEventListener("click", () => {
      if (pdbTextarea) pdbTextarea.value = "";
      if (pdbFileInput) pdbFileInput.value = "";
      lastUploadedPdbFilenameStem = "";
      lastUploadedCustomPdb = { pdbId: "", content: "" };
    });
  }

  if (detectBtn) {
    detectBtn.addEventListener("click", runPocketDetection);
  }

  const useSeedBtn = document.getElementById("btn-pharma-use-seed");
  if (useSeedBtn) {
    useSeedBtn.addEventListener("click", () => {
      const seed = (document.getElementById("seed-smiles")?.value || "").trim();
      const target = document.getElementById("pharma-ref-smiles");
      if (target && seed) target.value = seed;
    });
  }

  const loadPipeBtn = document.getElementById("btn-pharma-load-pipeline");
  if (loadPipeBtn) {
    loadPipeBtn.addEventListener("click", () => {
      const candBox = document.getElementById("pharma-candidates");
      if (!candBox) return;
      const mols = latestReport?.generated_molecules || [];
      if (mols.length > 0) {
        candBox.value = mols.map((m) => `${m.mol_id},${m.smiles}`).join("\n");
        showStatusBanner(`已從目前實驗報告載入 ${mols.length} 個候選分子。`, "info");
      } else {
        candBox.value = SAMPLE_VS_LIBRARY_CSV.split("\n").slice(1, 6).join("\n");
        showStatusBanner("目前尚無管線結果，已載入 5 個內建範例候選分子。", "info");
      }
    });
  }

  const runPharmaBtn = document.getElementById("btn-run-pharma");
  if (runPharmaBtn) {
    runPharmaBtn.addEventListener("click", runPharmacophoreAnalysis);
  }

  const recPharmaBtn = document.getElementById("btn-receptor-pharma");
  if (recPharmaBtn) {
    recPharmaBtn.addEventListener("click", runReceptorPharmacophore);
  }
}

async function runPocketDetection() {
  const btn = document.getElementById("btn-detect-pockets");
  const rawPdbId = (document.getElementById("pocket-pdb-id")?.value || "").trim();
  const pdbContent = (document.getElementById("pocket-pdb-content")?.value || "").trim();
  const topK = parseInt(document.getElementById("pocket-top-k")?.value || "5", 10);

  if (!rawPdbId && !pdbContent) {
    showStatusBanner("請輸入 PDB ID 或上傳/貼上自訂 .pdb 內容。", "error");
    return;
  }

  btn.disabled = true;
  btn.textContent = pdbContent ? "上傳並探測口袋中..." : "口袋探測中...";
  try {
    let effectivePdbId = rawPdbId;
    let uploadInfo = null;
    if (pdbContent) {
      uploadInfo = await ensureCustomPdbUploaded(rawPdbId, pdbContent);
      effectivePdbId = uploadInfo?.pdb_id || rawPdbId;
    }

    const payload = {
      pdb_id: effectivePdbId || null,
      pdb_content: pdbContent || null,
      top_k: Number.isFinite(topK) ? Math.max(1, Math.min(10, topK)) : 5,
    };
    const res = await apiFetch("/api/modules/detect-pockets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    renderPocketResults(data, effectivePdbId);
    const uploadNote = uploadInfo
      ? `（自訂蛋白 ${effectivePdbId}${uploadInfo.atom_count != null ? `，${uploadInfo.atom_count} 原子` : ""} 已存至靶點庫並同步左側 PDB ID）`
      : "";
    showStatusBanner(
      `已完成結合口袋探測，共偵測到 ${(data.pockets || []).length} 個候選凹腔${uploadNote}。`,
      "success"
    );
  } catch (err) {
    if (!err.message.includes("401")) {
      showStatusBanner(`結合口袋偵測失敗：${err.message}`, "error");
    }
  } finally {
    btn.disabled = false;
    btn.textContent = "偵測 Top-K 結合口袋";
  }
}

function renderPocketResults(data, requestedPdbId) {
  const pockets = data.pockets || [];
  const resolvedPdbId = String(data.pdb_id || requestedPdbId || "").trim();
  lastDetectedPockets = pockets;
  lastDetectedPocketsPdbId = resolvedPdbId.toUpperCase();

  const summaryEl = document.getElementById("pocket-summary");
  const tbody = document.querySelector("#pocket-table tbody");
  if (!tbody) return;

  const top = pockets[0];
  setMetricsPills(summaryEl, [
    { label: "來源", value: data.source === "custom_pdb" ? `自訂 PDB (${resolvedPdbId || "Uploaded"})` : `PDB ${resolvedPdbId}` },
    { label: "偵測口袋數", value: pockets.length },
    { label: "Top-1 成藥性", value: top ? top.druggability_score : "-" },
    { label: "Top-1 體積", value: top ? `${top.volume_a3} Å³` : "-" },
  ]);

  tbody.replaceChildren();
  if (pockets.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 8;
    td.className = "muted-label";
    td.textContent = "未偵測到明顯結合凹腔，請確認 PDB 結構是否包含完整蛋白質座標。";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  pockets.forEach((p) => {
    const tr = document.createElement("tr");
    tr.appendChild(makeCell(p.pocket_id || `POCKET-${p.rank}`, { bold: true }));
    const centerStr = Array.isArray(p.center)
      ? p.center.map((v) => Number(v).toFixed(1)).join(", ")
      : "-";
    tr.appendChild(makeCell(`(${centerStr})`, { className: "mono" }));
    tr.appendChild(makeCell(`${p.volume_a3} Å³`));
    tr.appendChild(makeScoreBarCell(p.druggability_score, 1.0));
    tr.appendChild(
      makeCell(
        `${Math.round((p.hydrophobic_ratio || 0) * 100)}% / ${Math.round((p.polar_ratio || 0) * 100)}%`
      )
    );

    const nucList = p.nucleophilic_residues || [];
    tr.appendChild(
      nucList.length > 0
        ? makeCell(nucList.slice(0, 4).join(", "), { tagClass: "cov", title: nucList.join(", ") })
        : makeCell("無")
    );

    const resList = p.residues || [];
    tr.appendChild(makeCell(`${resList.length} 殘基`, { title: resList.slice(0, 15).join(", ") }));

    const actTd = document.createElement("td");
    const applyBtn = document.createElement("button");
    applyBtn.type = "button";
    applyBtn.className = "btn-secondary btn-xs";
    applyBtn.textContent = "套用為對接口袋";
    applyBtn.addEventListener("click", () => applyDetectedPocket(p, resolvedPdbId));
    actTd.appendChild(applyBtn);
    tr.appendChild(actTd);

    tbody.appendChild(tr);
  });
}

async function applyDetectedPocket(pocket, pdbId) {
  let effectivePdbId = String(pdbId || document.getElementById("pocket-pdb-id")?.value || "").trim();
  const pdbContent = (document.getElementById("pocket-pdb-content")?.value || "").trim();

  if (pdbContent) {
    try {
      const uploaded = await ensureCustomPdbUploaded(effectivePdbId, pdbContent);
      if (uploaded?.pdb_id) {
        effectivePdbId = uploaded.pdb_id;
        lastDetectedPocketsPdbId = effectivePdbId.toUpperCase();
      }
    } catch (err) {
      if (!err.message.includes("401")) {
        showStatusBanner(`自訂 PDB 上傳儲存失敗：${err.message}`, "error");
      }
      return;
    }
  }

  appliedCustomPocket = {
    pocket_id: pocket.pocket_id,
    pdb_id: effectivePdbId || document.getElementById("pdb-id")?.value || "",
    center: pocket.center,
    box_size: pocket.box_size,
    volume_a3: pocket.volume_a3,
    nucleophilic_residues: pocket.nucleophilic_residues || [],
  };

  const pdbInput = document.getElementById("pdb-id");
  if (pdbInput && effectivePdbId) pdbInput.value = effectivePdbId;

  const nucList = pocket.nucleophilic_residues || [];
  if (nucList.length > 0) {
    const covInput = document.getElementById("cov-residue");
    const covChk = document.getElementById("chk-covdocker");
    const cleanRes = String(nucList[0]).replace(/^[A-Za-z]:/, "").trim();
    if (covInput) covInput.value = cleanRes;
    if (covChk) covChk.checked = Boolean(cleanRes);
  }

  const badge = document.getElementById("applied-pocket-badge");
  if (badge) {
    const cStr = (pocket.center || []).map((v) => Number(v).toFixed(1)).join(", ");
    const pdbPart = effectivePdbId ? ` [${effectivePdbId}]` : "";
    badge.textContent = `已套用口袋 ${pocket.pocket_id}${pdbPart} · 中心 (${cStr}) · 體積 ${pocket.volume_a3} Å³`;
    badge.classList.remove("hidden");
  }
  showStatusBanner(
    `已將 ${pocket.pocket_id}${effectivePdbId ? ` (PDB: ${effectivePdbId})` : ""} 套用至左側靶點設定，可直接執行完整 5 階段管線對接！`,
    "success"
  );
}

function parseCandidateLines(rawText) {
  const lines = String(rawText || "").split(/\r?\n/);
  const out = [];
  lines.forEach((raw, idx) => {
    const line = raw.trim();
    if (!line || line.startsWith("#")) return;
    if (line.includes(",")) {
      const parts = line.split(",");
      const first = parts[0].trim();
      const rest = parts.slice(1).join(",").trim();
      if (first.toLowerCase() === "mol_id" && rest.toLowerCase() === "smiles") return;
      out.push({ mol_id: first || `CAND-${idx + 1}`, smiles: rest });
    } else {
      const parts = line.split(/\s+/);
      out.push({
        mol_id: parts[1] || `CAND-${idx + 1}`,
        smiles: parts[0],
      });
    }
  });
  return out.filter((c) => c.smiles);
}

async function runPharmacophoreAnalysis() {
  const btn = document.getElementById("btn-run-pharma");
  const refSmiles = (document.getElementById("pharma-ref-smiles")?.value || "").trim();
  const minFit = parseFloat(document.getElementById("pharma-min-fit")?.value || "0.4");
  const candidates = parseCandidateLines(document.getElementById("pharma-candidates")?.value || "");

  if (!refSmiles) {
    showStatusBanner("請輸入參考配體 SMILES 以擷取 3D 藥效團。", "error");
    return;
  }

  btn.disabled = true;
  btn.textContent = "藥效團分析中...";
  try {
    const res = await apiFetch("/api/modules/pharmacophore", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        reference_smiles: refSmiles,
        candidates,
        min_fit_score: Number.isFinite(minFit) ? minFit : 0.4,
      }),
    });
    const data = await res.json();
    renderPharmacophoreResults(data);
    showStatusBanner(
      `已完成 3D 藥效團擷取（共 ${data.pharmacophore?.total_features ?? 0} 個特徵）與 ${candidates.length} 個候選分子比對。`,
      "success"
    );
  } catch (err) {
    if (!err.message.includes("401")) {
      showStatusBanner(`3D 藥效團分析失敗：${err.message}`, "error");
    }
  } finally {
    btn.disabled = false;
    btn.textContent = "擷取 3D 藥效團 & 比對";
  }
}

function renderPharmacophoreResults(data) {
  const pharma = data.pharmacophore || {};
  const counts = pharma.feature_counts || {};
  const countsEl = document.getElementById("pharma-feature-counts");
  const distEl = document.getElementById("pharma-dist-summary");
  const tbody = document.querySelector("#pharma-table tbody");

  if (countsEl) {
    countsEl.replaceChildren();
    const defs = [
      ["Donor", "HBD 氫鍵供體", "#22c55e"],
      ["Acceptor", "HBA 氫鍵受體", "#ef4444"],
      ["Aromatic", "芳香環 Aromatic", "#06b6d4"],
      ["Hydrophobe", "疏水中心 Hydrophobe", "#fbbf24"],
      ["PosIonizable", "正離子化中心", "#60a5fa"],
      ["NegIonizable", "負離子化中心", "#f97316"],
    ];
    defs.forEach(([key, label, color]) => {
      const card = document.createElement("div");
      card.className = "pharma-card";
      card.style.borderLeftColor = color;
      const sp = document.createElement("span");
      sp.textContent = label;
      const st = document.createElement("strong");
      st.textContent = String(counts[key] ?? 0);
      card.appendChild(sp);
      card.appendChild(st);
      countsEl.appendChild(card);
    });
  }

  const dm = pharma.distance_matrix_summary || {};
  setMetricsPills(distEl, [
    { label: "3D 特徵總數", value: pharma.total_features ?? (pharma.features || []).length },
    { label: "特徵對數", value: dm.pair_count ?? 0 },
    { label: "最小 / 最大距離", value: dm.pair_count ? `${dm.min_distance} / ${dm.max_distance} Å` : "-" },
    { label: "平均特徵距離", value: dm.pair_count ? `${dm.mean_distance} Å` : "-" },
  ]);

  if (!tbody) return;
  tbody.replaceChildren();
  const rows = data.screening_results || [];
  if (rows.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 9;
    td.className = "muted-label";
    td.textContent = "已完成參考配體 3D 藥效團擷取；若要排序候選分子，請於上方輸入候選清單或點擊「載入管線候選分子」。";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  rows.forEach((item, idx) => {
    const tr = document.createElement("tr");
    tr.appendChild(makeCell(`#${idx + 1}`, { bold: true }));
    tr.appendChild(makeCell(item.mol_id));
    tr.appendChild(makeScoreBarCell(item.fit_score, 1.0));
    tr.appendChild(makeCell(`${Math.round((item.feature_coverage || 0) * 100)}%`));
    tr.appendChild(makeCell(Number(item.distance_similarity ?? 0).toFixed(2)));
    tr.appendChild(makeCell(Number(item.fp_similarity ?? 0).toFixed(2)));
    tr.appendChild(makeCell((item.matched_features || []).join(", ") || "-"));
    tr.appendChild(makeCell(item.passed ? "PASS" : "LOW", { tagClass: item.passed ? "pass" : "fail" }));
    tr.appendChild(makeCell(item.smiles, { className: "mono", title: item.smiles }));
    tbody.appendChild(tr);
  });
}

async function runReceptorPharmacophore() {
  const btn = document.getElementById("btn-receptor-pharma");
  const pdbId =
    (document.getElementById("pocket-pdb-id")?.value || "").trim() ||
    (document.getElementById("pdb-id")?.value || "").trim() ||
    "6OIM";
  const pdbContent =
    (document.getElementById("pocket-pdb-content")?.value || "").trim() ||
    fullReceptorPdbCache.get(pdbId.toUpperCase()) ||
    null;

  let pocketCenter = null;
  if (appliedCustomPocket && Array.isArray(appliedCustomPocket.center) && appliedCustomPocket.center.length === 3) {
    pocketCenter = appliedCustomPocket.center;
  } else if (lastDetectedPockets.length > 0 && Array.isArray(lastDetectedPockets[0].center)) {
    pocketCenter = lastDetectedPockets[0].center;
  }

  btn.disabled = true;
  btn.textContent = "反推受體藥效團中...";
  try {
    const res = await apiFetch("/api/modules/receptor-pharmacophore", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pdb_id: pdbId,
        pdb_content: pdbContent,
        pocket_center: pocketCenter,
        radius: 8.0,
      }),
    });
    const data = await res.json();
    renderReceptorPharmacophoreResults(data);
    showStatusBanner(
      `已從受體口袋 (${data.pdb_id}) 反推 ${data.total_features ?? 0} 個互補 3D 藥效團特徵。`,
      "success"
    );
  } catch (err) {
    if (!err.message.includes("401")) {
      showStatusBanner(`受體反推藥效團失敗：${err.message}`, "error");
    }
  } finally {
    btn.disabled = false;
    btn.textContent = "從蛋白質口袋反推受體藥效團";
  }
}

function renderReceptorPharmacophoreResults(data) {
  const panel = document.getElementById("receptor-pharma-panel");
  const metaEl = document.getElementById("receptor-pharma-meta");
  const countsEl = document.getElementById("receptor-pharma-counts");
  const tbody = document.querySelector("#receptor-pharma-table tbody");

  if (panel) panel.classList.remove("hidden");
  if (metaEl) {
    const centerStr = Array.isArray(data.pocket_center)
      ? data.pocket_center.map((v) => Number(v).toFixed(1)).join(", ")
      : "-";
    metaEl.textContent = `PDB ${data.pdb_id || "-"} · 口袋中心 (${centerStr}) · 半徑 ${data.radius ?? 8} Å · 總計 ${data.total_features ?? 0} 特徵`;
  }

  const counts = data.feature_counts || {};
  if (countsEl) {
    countsEl.replaceChildren();
    const defs = [
      ["Donor", "互補 HBD 供體", "#22c55e"],
      ["Acceptor", "互補 HBA 受體", "#ef4444"],
      ["Aromatic", "互補芳香環", "#06b6d4"],
      ["Hydrophobe", "互補疏水中心", "#fbbf24"],
      ["PosIonizable", "互補正離子中心", "#60a5fa"],
      ["NegIonizable", "互補負離子中心", "#f97316"],
    ];
    defs.forEach(([key, label, color]) => {
      const card = document.createElement("div");
      card.className = "pharma-card";
      card.style.borderLeftColor = color;
      const sp = document.createElement("span");
      sp.textContent = label;
      const st = document.createElement("strong");
      st.textContent = String(counts[key] ?? 0);
      card.appendChild(sp);
      card.appendChild(st);
      countsEl.appendChild(card);
    });
  }

  if (!tbody) return;
  tbody.replaceChildren();
  const features = data.features || [];
  if (features.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 5;
    td.className = "muted-label";
    td.textContent = "此口袋半徑內未偵測到互補藥效團特徵。";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  features.forEach((f) => {
    const tr = document.createElement("tr");
    tr.appendChild(makeCell(f.id || "-", { bold: true }));
    tr.appendChild(makeCell(f.type || f.family, { tagClass: "info" }));
    tr.appendChild(makeCell(f.receptor_residue || "-"));
    tr.appendChild(makeCell(f.receptor_atom || "-", { className: "mono" }));
    tr.appendChild(makeCell(`(${Number(f.x).toFixed(2)}, ${Number(f.y).toFixed(2)}, ${Number(f.z).toFixed(2)})`, { className: "mono" }));
    tbody.appendChild(tr);
  });
}

/* ==================== Tab 7: Compound Library Virtual Screening ==================== */

function initVirtualScreenControls() {
  const fileInput = document.getElementById("vs-file-input");
  const fmtSel = document.getElementById("vs-format");
  const libText = document.getElementById("vs-library-text");
  const loadSampleBtn = document.getElementById("btn-vs-load-sample");
  const runBtn = document.getElementById("btn-run-vs");
  const exportCsvBtn = document.getElementById("btn-vs-export-csv");
  const exportSdfBtn = document.getElementById("btn-vs-export-sdf");

  if (fileInput && libText) {
    fileInput.addEventListener("change", () => {
      const file = fileInput.files?.[0];
      if (!file) return;
      const ext = file.name.split(".").pop().toLowerCase();
      if (fmtSel && ["csv", "sdf", "smi"].includes(ext)) {
        fmtSel.value = ext;
      }
      const reader = new FileReader();
      reader.onload = () => {
        libText.value = String(reader.result || "");
        showStatusBanner(`已載入化合物庫檔案：${file.name}`, "info");
      };
      reader.readAsText(file);
    });
  }

  if (loadSampleBtn && libText) {
    loadSampleBtn.addEventListener("click", () => {
      libText.value = SAMPLE_VS_LIBRARY_CSV;
      if (fmtSel) fmtSel.value = "csv";
      showStatusBanner("已載入 8 個內建範例化合物庫（CSV 格式）。", "info");
    });
  }

  if (runBtn) {
    runBtn.addEventListener("click", runVirtualScreeningTask);
  }
  const cancelVsBtn = document.getElementById("btn-cancel-vs-job");
  if (cancelVsBtn) {
    cancelVsBtn.addEventListener("click", cancelActiveVsJob);
  }
  const pickActivesBtn = document.getElementById("btn-vs-pick-top-actives");
  if (pickActivesBtn) {
    pickActivesBtn.addEventListener("click", () => {
      const box = document.getElementById("vs-active-ids");
      if (!box) return;
      const hits = lastVirtualScreenResult?.hits || [];
      if (hits.length > 0) {
        box.value = hits.slice(0, 3).map((h) => h.mol_id).join(", ");
      } else {
        box.value = "VS-001, VS-002, VS-004";
      }
    });
  }
  const enrichBtn = document.getElementById("btn-run-enrichment");
  if (enrichBtn) {
    enrichBtn.addEventListener("click", runEnrichmentAnalysis);
  }
  if (exportCsvBtn) {
    exportCsvBtn.addEventListener("click", exportVirtualScreenCsv);
  }
  if (exportSdfBtn) {
    exportSdfBtn.addEventListener("click", exportVirtualScreenPoses);
  }
}

function downloadBlobFile(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function escapeCsvField(val) {
  const text = val == null ? "" : String(val);
  if (/[",\r\n]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

function exportVirtualScreenCsv() {
  const hits = lastVirtualScreenResult?.hits || [];
  if (hits.length === 0) {
    showStatusBanner("目前尚無可匯出的虛擬篩選命中資料。", "info");
    return;
  }
  const columns = [
    "rank",
    "mol_id",
    "smiles",
    "docking_kcal",
    "adme_score",
    "esol_logs",
    "solubility_class",
    "pharmacophore_fit",
    "lipinski_violations",
    "pains_alerts",
    "passed_adme",
    "is_covalent",
    "warhead_type",
    "composite_score",
    "docking_error",
  ];
  const lines = [columns.join(",")];
  hits.forEach((h) => {
    const row = columns.map((col) => {
      const val = h[col];
      if (Array.isArray(val)) return escapeCsvField(val.join("; "));
      return escapeCsvField(val);
    });
    lines.push(row.join(","));
  });
  const pdbSlug = sanitizeCustomPdbId(lastVirtualScreenResult?.pdb_id || "TARGET");
  const stamp = new Date().toISOString().slice(0, 10);
  downloadBlobFile(`\uFEFF${lines.join("\r\n")}`, `virtual_screening_${pdbSlug}_${stamp}.csv`, "text/csv;charset=utf-8;");
  showStatusBanner(`已匯出 ${hits.length} 筆虛擬篩選命中結果 CSV 檔案。`, "success");
}

function exportVirtualScreenPoses() {
  if (!lastVirtualScreenPoses || lastVirtualScreenPoses.length === 0) {
    showStatusBanner("目前尚無可匯出的對接 3D 構型資料。", "info");
    return;
  }
  const pdbSlug = sanitizeCustomPdbId(lastVirtualScreenResult?.pdb_id || "TARGET");
  const stamp = new Date().toISOString().slice(0, 10);

  const hasSdfBlocks = lastVirtualScreenPoses.some((p) => typeof p.sdf_block === "string" && p.sdf_block.trim());
  if (hasSdfBlocks) {
    const sdfParts = lastVirtualScreenPoses
      .filter((p) => typeof p.sdf_block === "string" && p.sdf_block.trim())
      .map((p) => {
        const block = p.sdf_block.trimEnd();
        return block.endsWith("$$$$") ? block : `${block}\n$$$$`;
      });
    downloadBlobFile(sdfParts.join("\n") + "\n", `virtual_screening_${pdbSlug}_${stamp}.sdf`, "chemical/x-mdl-sdfile;charset=utf-8;");
    showStatusBanner(`已匯出 ${sdfParts.length} 筆 3D 對接構型 (.sdf)。`, "success");
    return;
  }

  const pdbModels = lastVirtualScreenPoses
    .filter((p) => typeof p.pdb_block === "string" && p.pdb_block.trim())
    .map((p, idx) => {
      const cleanedBody = p.pdb_block
        .split(/\r?\n/)
        .filter((ln) => !/^(MODEL|ENDMDL|END)\b/.test(ln.trim()))
        .join("\n");
      const remarks = [
        `MODEL     ${String(idx + 1).padStart(4, " ")}`,
        `REMARK   1 POSE_ID: ${p.pose_id || `POSE-${idx + 1}`}`,
        `REMARK   1 MOL_ID: ${p.mol_id || ""}`,
        `REMARK   1 ENGINE: ${p.engine || ""}`,
        `REMARK   1 BINDING_ENERGY_KCAL: ${p.binding_energy_kcal ?? ""}`,
        p.smiles ? `REMARK   1 SMILES: ${p.smiles}` : null,
      ].filter(Boolean);
      return `${remarks.join("\n")}\n${cleanedBody}\nENDMDL`;
    });

  if (pdbModels.length === 0) {
    showStatusBanner("命中對接構型缺少 PDB/SDF 座標內容，無法匯出。", "error");
    return;
  }
  downloadBlobFile(`${pdbModels.join("\n")}\nEND\n`, `virtual_screening_${pdbSlug}_${stamp}_poses.pdb`, "chemical/x-pdb;charset=utf-8;");
  showStatusBanner(`已匯出 ${pdbModels.length} 筆 3D 對接複合體構型 (.pdb)。`, "success");
}

function updateVsProgressUI(job) {
  const panel = document.getElementById("vs-progress-panel");
  const stageEl = document.getElementById("vs-stage-label");
  const msgEl = document.getElementById("vs-message-text");
  const pctEl = document.getElementById("vs-progress-pct");
  const fillEl = document.getElementById("vs-progress-fill");
  const cancelBtn = document.getElementById("btn-cancel-vs-job");
  if (!panel) return;

  const pct = Math.max(0, Math.min(100, Math.round(Number(job?.progress_pct ?? 0))));
  const status = String(job?.status || "running").toLowerCase();

  panel.classList.remove("hidden");
  panel.classList.toggle("completed", status === "completed");

  const stageLabel =
    status === "completed"
      ? "虛擬篩選完成"
      : status === "cancelled"
        ? "虛擬篩選已取消"
        : status === "failed"
          ? "虛擬篩選失敗"
          : `虛擬篩選進行中 (${job?.stage || "running"})`;

  if (stageEl) stageEl.textContent = stageLabel;
  if (msgEl) msgEl.textContent = `${job?.job_id ? `[${job.job_id}] ` : ""}${job?.message || ""}`;
  if (pctEl) pctEl.textContent = `${pct}%`;
  if (fillEl) fillEl.style.width = `${pct}%`;

  if (cancelBtn) {
    cancelBtn.classList.toggle("hidden", status === "completed" || status === "failed" || status === "cancelled");
  }
}

function resetVsRunControls({ hidePanel = false } = {}) {
  if (vsPollTimer) {
    clearTimeout(vsPollTimer);
    vsPollTimer = null;
  }
  activeVsJobId = null;
  vsPollErrorCount = 0;

  const btn = document.getElementById("btn-run-vs");
  if (btn) {
    btn.disabled = false;
    btn.textContent = "執行化合物庫虛擬篩選";
  }
  const cancelBtn = document.getElementById("btn-cancel-vs-job");
  if (cancelBtn) {
    cancelBtn.disabled = false;
    cancelBtn.textContent = "取消篩選";
  }
  if (hidePanel) {
    const panel = document.getElementById("vs-progress-panel");
    if (panel) {
      panel.classList.add("hidden");
      panel.classList.remove("completed");
    }
  }
}

async function pollVsJob(jobId) {
  if (!jobId || activeVsJobId !== jobId) return;
  try {
    const res = await apiFetch(`/api/jobs/vs/${encodeURIComponent(jobId)}`);
    const job = await res.json();
    if (activeVsJobId !== jobId) return;

    vsPollErrorCount = 0;
    updateVsProgressUI(job);

    const status = String(job.status || "").toLowerCase();
    if (status === "completed") {
      resetVsRunControls({ hidePanel: false });
      const data = job.result;
      if (data) {
        renderVirtualScreenResults(data);
        const failedCount = (data.docking_errors || []).length;
        const warnSuffix = failedCount > 0 ? `（另有 ${failedCount} 個分子對接失敗，詳見下方警示條）` : "";
        showStatusBanner(
          `虛擬篩選完成：共解析 ${data.funnel?.valid_smiles ?? 0} 筆化合物，Top-${data.funnel?.docked_hits ?? 0} 已完成對接${warnSuffix}。`,
          failedCount > 0 ? "info" : "success"
        );
      }
      if (vsHideTimer) clearTimeout(vsHideTimer);
      vsHideTimer = setTimeout(() => {
        if (!activeVsJobId) {
          const panel = document.getElementById("vs-progress-panel");
          if (panel) {
            panel.classList.add("hidden");
            panel.classList.remove("completed");
          }
        }
      }, 4000);
      return;
    }

    if (status === "cancelled" || status === "canceled") {
      resetVsRunControls({ hidePanel: true });
      showStatusBanner(`已取消虛擬篩選任務（Job ID: ${jobId}）。`, "info");
      return;
    }

    if (status === "failed" || status === "error") {
      resetVsRunControls({ hidePanel: true });
      showStatusBanner(`虛擬篩選失敗：${job.error || job.message || "未知錯誤"}`, "error");
      return;
    }

    vsPollTimer = setTimeout(() => pollVsJob(jobId), 1000);
  } catch (err) {
    if (activeVsJobId !== jobId) return;
    if (err.status === 401 || err.message.includes("401")) {
      resetVsRunControls({ hidePanel: true });
      return;
    }
    if (err.status === 404) {
      resetVsRunControls({ hidePanel: true });
      showStatusBanner(`查無虛擬篩選任務 ${jobId}。`, "error");
      return;
    }
    vsPollErrorCount += 1;
    if (vsPollErrorCount <= 3) {
      vsPollTimer = setTimeout(() => pollVsJob(jobId), 1500);
    } else {
      resetVsRunControls({ hidePanel: true });
      showStatusBanner(`輪詢虛擬篩選進度失敗：${err.message}`, "error");
    }
  }
}

async function cancelActiveVsJob() {
  const jobId = activeVsJobId;
  if (!jobId) return;
  const cancelBtn = document.getElementById("btn-cancel-vs-job");
  if (cancelBtn) {
    cancelBtn.disabled = true;
    cancelBtn.textContent = "取消中...";
  }
  try {
    const res = await apiFetch(`/api/jobs/vs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
    const data = await res.json();
    updateVsProgressUI({ ...data, job_id: jobId });
    if (String(data.status || "").toLowerCase() === "cancelled") {
      resetVsRunControls({ hidePanel: true });
      showStatusBanner(`已取消虛擬篩選任務（Job ID: ${jobId}）。`, "info");
    }
  } catch (err) {
    if (!err.message.includes("401")) {
      showStatusBanner(`取消虛擬篩選失敗：${err.message}`, "error");
    }
    if (cancelBtn) {
      cancelBtn.disabled = false;
      cancelBtn.textContent = "取消篩選";
    }
  }
}

async function runVirtualScreeningTask() {
  if (activeVsJobId) {
    showStatusBanner("目前已有虛擬篩選任務執行中，請稍候或點擊「取消篩選」。", "info");
    return;
  }

  const btn = document.getElementById("btn-run-vs");
  const cancelBtn = document.getElementById("btn-cancel-vs-job");
  const libraryText = (document.getElementById("vs-library-text")?.value || "").trim();
  const fileFormat = document.getElementById("vs-format")?.value || "csv";
  const minAdme = parseFloat(document.getElementById("vs-min-adme")?.value || "40");
  const minEsol = parseFloat(document.getElementById("vs-min-esol")?.value || "-6.5");
  const maxLipinski = parseInt(document.getElementById("vs-max-lipinski")?.value || "1", 10);
  const dockTopK = parseInt(document.getElementById("vs-dock-top-k")?.value || "5", 10);
  const refPharma = (document.getElementById("vs-pharma-smiles")?.value || "").trim() || null;

  if (!libraryText) {
    showStatusBanner("請先上傳化合物庫檔案或點擊「載入內建範例化合物庫」。", "error");
    return;
  }

  const covRes = (document.getElementById("cov-residue")?.value || "").trim() || null;
  const targetPayload = {
    target_name: document.getElementById("target-preset")?.value || "KRAS-G12C",
    pdb_id: (document.getElementById("pdb-id")?.value || "6OIM").trim(),
    covalent_residue: covRes,
  };
  if (appliedCustomPocket && Array.isArray(appliedCustomPocket.center) && appliedCustomPocket.center.length === 3) {
    targetPayload.binding_site_center = appliedCustomPocket.center;
    if (Array.isArray(appliedCustomPocket.box_size) && appliedCustomPocket.box_size.length === 3) {
      targetPayload.box_size = appliedCustomPocket.box_size;
    }
  }

  btn.disabled = true;
  btn.textContent = "虛擬篩選排隊中...";
  if (vsHideTimer) {
    clearTimeout(vsHideTimer);
    vsHideTimer = null;
  }
  if (cancelBtn) {
    cancelBtn.disabled = false;
    cancelBtn.textContent = "取消篩選";
    cancelBtn.classList.remove("hidden");
  }
  updateVsProgressUI({ status: "queued", stage: "queued", progress_pct: 0, message: "正在提交虛擬篩選任務..." });

  try {
    const res = await apiFetch("/api/jobs/virtual-screen", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        library_text: libraryText,
        file_format: fileFormat,
        target: targetPayload,
        min_adme_score: Number.isFinite(minAdme) ? minAdme : 40.0,
        min_esol_logs: Number.isFinite(minEsol) ? minEsol : -6.5,
        max_lipinski: Number.isFinite(maxLipinski) ? maxLipinski : 1,
        dock_top_k: Number.isFinite(dockTopK) ? dockTopK : 5,
        reference_pharmacophore_smiles: refPharma,
        execution_mode: document.getElementById("execution-mode")?.value || "local",
      }),
    });
    const job = await res.json();
    if (!job || !job.job_id) {
      throw new Error("後端未回傳有效的虛擬篩選 job_id");
    }
    activeVsJobId = job.job_id;
    vsPollErrorCount = 0;
    updateVsProgressUI(job);
    const st = String(job.status || "").toLowerCase();
    if (st === "completed" || st === "failed" || st === "cancelled") {
      await pollVsJob(job.job_id);
    } else {
      vsPollTimer = setTimeout(() => pollVsJob(job.job_id), 1000);
    }
  } catch (err) {
    resetVsRunControls({ hidePanel: true });
    if (!err.message.includes("401")) {
      showStatusBanner(`啟動虛擬篩選任務失敗：${err.message}`, "error");
    }
  }
}

async function runEnrichmentAnalysis() {
  const hits = lastVirtualScreenResult?.hits || [];
  if (hits.length === 0) {
    showStatusBanner("請先執行化合物庫虛擬篩選以取得排序 hits，再計算富集指標。", "info");
    return;
  }
  const rawActives = (document.getElementById("vs-active-ids")?.value || "").trim();
  const activeIds = rawActives
    .split(/[\s,;]+/)
    .map((s) => s.trim())
    .filter(Boolean);
  if (activeIds.length === 0) {
    showStatusBanner("請至少輸入一個已知活性分子 ID（或點擊「帶入 Top-3 為範例 Active」）。", "error");
    return;
  }

  const btn = document.getElementById("btn-run-enrichment");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "計算中...";
  }
  try {
    const res = await apiFetch("/api/modules/enrichment", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ hits, active_ids: activeIds }),
    });
    const data = await res.json();
    lastEnrichmentResult = data;
    setMetricsPills(document.getElementById("vs-enrichment-metrics"), [
      { label: "ROC-AUC", value: data.roc_auc },
      { label: "EF 1%", value: `${data.ef_1pct}x` },
      { label: "EF 5%", value: `${data.ef_5pct}x` },
      { label: "EF 10%", value: `${data.ef_10pct}x` },
      { label: "命中 Active / 總數", value: `${data.found_actives} / ${data.total_actives} (共 ${data.total_compounds} 筆)` },
    ]);
    renderEnrichmentROCChart(data);
    showStatusBanner(`已完成富集分析：ROC-AUC = ${data.roc_auc}，EF1% = ${data.ef_1pct}x。`, "success");
  } catch (err) {
    if (!err.message.includes("401")) {
      showStatusBanner(`計算富集分析失敗：${err.message}`, "error");
    }
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "計算 ROC / AUC / EF";
    }
  }
}

function renderEnrichmentROCChart(data) {
  const canvas = document.getElementById("vs-roc-canvas");
  if (!canvas) return;
  const { ctx, w, h } = setupHiDPICanvas(canvas);
  ctx.clearRect(0, 0, w, h);

  const curve = data?.roc_curve || [];
  if (curve.length === 0) {
    ctx.fillStyle = "#93a3c7";
    ctx.font = "12px Segoe UI";
    ctx.textAlign = "center";
    ctx.fillText("點擊「計算 ROC / AUC / EF」繪製 ROC 富集曲線", w / 2, h / 2);
    ctx.textAlign = "left";
    return;
  }

  const margin = { top: 28, right: 18, bottom: 34, left: 46 };
  const plotW = Math.max(40, w - margin.left - margin.right);
  const plotH = Math.max(40, h - margin.top - margin.bottom);
  const xOf = (fpr) => margin.left + Math.max(0, Math.min(1, fpr)) * plotW;
  const yOf = (tpr) => margin.top + plotH - Math.max(0, Math.min(1, tpr)) * plotH;

  // Grid lines
  ctx.font = "10px Segoe UI";
  ctx.textAlign = "right";
  [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
    const y = yOf(v);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(margin.left, y);
    ctx.lineTo(margin.left + plotW, y);
    ctx.stroke();
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(v.toFixed(2), margin.left - 6, y + 3);
  });

  // Random baseline diagonal
  ctx.strokeStyle = "rgba(148, 163, 184, 0.5)";
  ctx.lineWidth = 1.2;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(xOf(0), yOf(0));
  ctx.lineTo(xOf(1), yOf(1));
  ctx.stroke();
  ctx.setLineDash([]);

  // Shaded AUC area
  ctx.fillStyle = "rgba(45, 212, 191, 0.16)";
  ctx.beginPath();
  ctx.moveTo(xOf(0), yOf(0));
  curve.forEach((pt) => {
    ctx.lineTo(xOf(pt.fpr), yOf(pt.tpr));
  });
  ctx.lineTo(xOf(1), yOf(0));
  ctx.closePath();
  ctx.fill();

  // ROC Curve
  ctx.strokeStyle = "#2dd4bf";
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  curve.forEach((pt, idx) => {
    const x = xOf(pt.fpr);
    const y = yOf(pt.tpr);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Axes
  ctx.strokeStyle = "#475569";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(margin.left, margin.top);
  ctx.lineTo(margin.left, margin.top + plotH);
  ctx.lineTo(margin.left + plotW, margin.top + plotH);
  ctx.stroke();

  ctx.textAlign = "left";
  ctx.fillStyle = "#99f6e4";
  ctx.font = "bold 11px Segoe UI";
  ctx.fillText(`ROC-AUC = ${data.roc_auc} · EF1% = ${data.ef_1pct}x`, margin.left, 17);

  ctx.fillStyle = "#cbd5e1";
  ctx.font = "10px Segoe UI";
  ctx.fillText("FPR 0.0", margin.left, h - 10);
  ctx.textAlign = "center";
  ctx.fillText("False Positive Rate (FPR)", margin.left + plotW / 2, h - 10);
  ctx.textAlign = "right";
  ctx.fillText("1.0", margin.left + plotW, h - 10);
  ctx.textAlign = "left";
}

function renderVirtualScreenResults(data) {
  const f = data.funnel || {};
  lastVirtualScreenResult = data;
  lastVirtualScreenPoses = data.top_poses || [];
  lastVirtualScreenTargetPdbId = String(data.pdb_id || "").trim();

  const hits = data.hits || [];
  const exportCsvBtn = document.getElementById("btn-vs-export-csv");
  const exportSdfBtn = document.getElementById("btn-vs-export-sdf");
  if (exportCsvBtn) exportCsvBtn.disabled = hits.length === 0;
  if (exportSdfBtn) exportSdfBtn.disabled = lastVirtualScreenPoses.length === 0;

  const setText = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = String(val);
  };
  setText("vs-kpi-input", `${f.valid_smiles ?? 0} / ${f.total_input ?? 0}`);
  setText("vs-kpi-adme", f.passed_adme ?? 0);
  setText("vs-kpi-pharma", data.filters?.reference_pharmacophore_smiles ? (f.passed_adme ?? 0) : "未啟用");
  setText("vs-kpi-docked", f.docked_hits ?? 0);

  const meta = document.getElementById("vs-meta-label");
  if (meta) {
    meta.textContent = `靶點 ${data.target_name || ""} (PDB ${data.pdb_id || ""}) · 點擊已對接命中列可於 3D/2D 檢視器檢視構型`;
  }

  // Render single-molecule docking failure warnings safely without innerHTML
  const errBox = document.getElementById("vs-error-alert");
  if (errBox) {
    const collectedErrors = [];
    const seenErrKey = new Set();
    const pushErr = (molId, message) => {
      const m = String(molId || "Unknown").trim();
      const msg = String(message || "對接過程發生錯誤").trim();
      const key = `${m}::${msg}`;
      if (seenErrKey.has(key)) return;
      seenErrKey.add(key);
      collectedErrors.push({ mol_id: m, error: msg });
    };

    (data.docking_errors || []).forEach((item) => {
      if (typeof item === "string") {
        pushErr("Compound", item);
      } else if (item && typeof item === "object") {
        pushErr(item.mol_id, item.error || item.message);
      }
    });
    hits.forEach((h) => {
      if (h.docking_error) pushErr(h.mol_id, h.docking_error);
    });

    errBox.replaceChildren();
    if (collectedErrors.length > 0) {
      const title = document.createElement("strong");
      title.textContent = `⚠ 部分分子對接發生異常（共 ${collectedErrors.length} 筆已自動容錯跳過，其餘分子正常完成）：`;
      errBox.appendChild(title);
      const ul = document.createElement("ul");
      ul.className = "vs-error-list";
      collectedErrors.slice(0, 8).forEach((entry) => {
        const li = document.createElement("li");
        li.textContent = `${entry.mol_id}：${entry.error}`;
        ul.appendChild(li);
      });
      if (collectedErrors.length > 8) {
        const moreLi = document.createElement("li");
        moreLi.textContent = `…其餘 ${collectedErrors.length - 8} 筆請於匯出 CSV 的 docking_error 欄位檢視。`;
        ul.appendChild(moreLi);
      }
      errBox.appendChild(ul);
      errBox.classList.remove("hidden");
    } else {
      errBox.classList.add("hidden");
    }
  }

  const tbody = document.querySelector("#vs-hits-table tbody");
  if (!tbody) return;
  tbody.replaceChildren();

  if (hits.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 9;
    td.className = "muted-label";
    td.textContent = "無符合條件的化合物結果。";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  hits.forEach((h) => {
    const tr = document.createElement("tr");
    const pose = lastVirtualScreenPoses.find((p) => p.mol_id === h.mol_id);
    if (pose) {
      tr.style.cursor = "pointer";
      tr.title = `點擊檢視 ${h.mol_id} 的 3D 口袋與 2D 交互作用圖`;
      tr.addEventListener("click", () => {
        inspectDockingPose(pose, lastVirtualScreenTargetPdbId || null);
        switchTab("tab-docking");
      });
    }

    tr.appendChild(makeCell(`#${h.rank}`, { bold: true }));
    tr.appendChild(makeCell(h.mol_id, { bold: Boolean(pose) }));
    if (h.docking_kcal != null) {
      tr.appendChild(makeCell(`${h.docking_kcal}`, { bold: true }));
    } else if (h.docking_error) {
      tr.appendChild(makeCell("對接失敗", { tagClass: "fail", title: h.docking_error }));
    } else {
      tr.appendChild(makeCell("-"));
    }
    tr.appendChild(makeCell(h.adme_score));
    tr.appendChild(makeCell(h.esol_logs));
    tr.appendChild(makeCell(h.pharmacophore_fit != null ? h.pharmacophore_fit : "-"));
    tr.appendChild(
      makeCell(h.lipinski_violations, {
        tagClass: h.passed_adme ? "pass" : "fail",
      })
    );
    tr.appendChild(makeCell(h.composite_score, { tagClass: pose ? "cov" : "info" }));
    tr.appendChild(makeCell(h.smiles, { className: "mono", title: h.smiles }));
    tbody.appendChild(tr);
  });
}

/* ==================== Tab 8: Biologics / Antibody Developability ==================== */

function initBiologicsControls() {
  const vhBtn = document.getElementById("btn-bio-sample-vh");
  const vlBtn = document.getElementById("btn-bio-sample-vl");
  const pairBtn = document.getElementById("btn-bio-sample-pair");
  const runBtn = document.getElementById("btn-run-biologics");

  if (vhBtn) {
    vhBtn.addEventListener("click", () => {
      document.getElementById("bio-name").value = "Trastuzumab-VH";
      document.getElementById("bio-sequence").value = SAMPLE_ANTIBODY_VH;
      const vlBox = document.getElementById("bio-light-sequence");
      if (vlBox) vlBox.value = "";
      document.getElementById("bio-is-antibody").checked = true;
    });
  }
  if (vlBtn) {
    vlBtn.addEventListener("click", () => {
      document.getElementById("bio-name").value = "Trastuzumab-VL";
      document.getElementById("bio-sequence").value = SAMPLE_ANTIBODY_VL;
      const vlBox = document.getElementById("bio-light-sequence");
      if (vlBox) vlBox.value = "";
      document.getElementById("bio-is-antibody").checked = true;
    });
  }
  if (pairBtn) {
    pairBtn.addEventListener("click", () => {
      document.getElementById("bio-name").value = "Trastuzumab-Fv (VH+VL)";
      document.getElementById("bio-sequence").value = SAMPLE_ANTIBODY_VH;
      const vlBox = document.getElementById("bio-light-sequence");
      if (vlBox) vlBox.value = SAMPLE_ANTIBODY_VL;
      document.getElementById("bio-is-antibody").checked = true;
      showStatusBanner("已載入 Trastuzumab 雙鏈抗體範例（VH 重鏈 + VL 輕鏈）。", "info");
    });
  }
  if (runBtn) {
    runBtn.addEventListener("click", runBiologicsAnalysis);
  }
  const mutBtn = document.getElementById("btn-run-bio-mutate");
  if (mutBtn) {
    mutBtn.addEventListener("click", runBiologicsMutateCompare);
  }
  const clearMutBtn = document.getElementById("btn-clear-bio-mut");
  if (clearMutBtn) {
    clearMutBtn.addEventListener("click", () => {
      const mutInput = document.getElementById("bio-mutations-input");
      if (mutInput) mutInput.value = "";
      const cmpBox = document.getElementById("bio-mutate-compare");
      if (cmpBox) {
        cmpBox.replaceChildren();
        cmpBox.className = "muted-label";
        cmpBox.textContent = "已清空突變清單。";
      }
    });
  }
}

async function runBiologicsAnalysis() {
  const btn = document.getElementById("btn-run-biologics");
  const sequence = (document.getElementById("bio-sequence")?.value || "").trim();
  const lightChainSequence = (document.getElementById("bio-light-sequence")?.value || "").trim() || null;
  const pdbContent = (document.getElementById("bio-pdb-content")?.value || "").trim() || null;
  const name = (document.getElementById("bio-name")?.value || "mAb-Candidate").trim();
  const isAntibody = Boolean(document.getElementById("bio-is-antibody")?.checked);

  if (!sequence) {
    showStatusBanner("請輸入蛋白質或抗體主序列 (VH)，或點擊上方範例載入按鈕。", "error");
    return;
  }

  btn.disabled = true;
  btn.textContent = "序列分析中...";
  try {
    const res = await apiFetch("/api/modules/biologics", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sequence,
        light_chain_sequence: lightChainSequence,
        pdb_content: pdbContent,
        name,
        is_antibody: isAntibody,
      }),
    });
    const data = await res.json();
    lastBiologicsReport = data;
    renderBiologicsReport(data);
    const modeSuffix = data.is_dual_chain ? "（VH+VL 雙鏈 Fv 模式）" : "";
    showStatusBanner(
      `已完成 ${data.name}${modeSuffix} 可開發性評估：評分 ${data.developability_score}/100 (Grade ${data.developability_grade})。`,
      "success"
    );
  } catch (err) {
    if (!err.message.includes("401")) {
      showStatusBanner(`生物製劑序列分析失敗：${err.message}`, "error");
    }
  } finally {
    btn.disabled = false;
    btn.textContent = "執行可開發性分析";
  }
}

function suggestMutationFromPtm(ptm) {
  const chain = String(ptm.chain || "H").trim().toUpperCase() || "H";
  const pos = Number(ptm.chain_position || ptm.position || 1);
  const motif = String(ptm.motif || "").trim().toUpperCase();
  const ptmType = String(ptm.type || "");

  if (ptmType.includes("Deamidation") || motif.startsWith("N")) {
    return `${chain}:N${pos}Q`;
  }
  if (ptmType.includes("Isomerization") || ptmType.includes("Acid Cleavage") || motif.startsWith("D")) {
    return `${chain}:D${pos}E`;
  }
  if (ptmType.includes("Glycosylation")) {
    return `${chain}:N${pos}Q`;
  }
  if (motif === "M") {
    return `${chain}:M${pos}L`;
  }
  if (motif === "W") {
    return `${chain}:W${pos}F`;
  }
  if (motif.startsWith("C")) {
    return `${chain}:C${pos}S`;
  }
  const firstAa = /^[A-Z]/.test(motif) ? motif[0] : "N";
  return `${chain}:${firstAa}${pos}Q`;
}

function addMutationToList(mutToken) {
  const input = document.getElementById("bio-mutations-input");
  if (!input || !mutToken) return;
  const existing = input.value
    .split(/[\s,;]+/)
    .map((s) => s.trim().toUpperCase())
    .filter(Boolean);
  const norm = mutToken.trim().toUpperCase();
  if (!existing.includes(norm)) {
    existing.push(norm);
  }
  input.value = existing.join(", ");
  showStatusBanner(`已將突變 ${norm} 加入突變清單。`, "info");
}

async function runBiologicsMutateCompare() {
  const sequence = (document.getElementById("bio-sequence")?.value || "").trim();
  const lightChainSequence = (document.getElementById("bio-light-sequence")?.value || "").trim() || null;
  const name = (document.getElementById("bio-name")?.value || "mAb-Mutant").trim();
  const isAntibody = Boolean(document.getElementById("bio-is-antibody")?.checked);
  const rawMuts = (document.getElementById("bio-mutations-input")?.value || "").trim();

  if (!sequence) {
    showStatusBanner("請先輸入主序列 (VH) 再執行突變對比。", "error");
    return;
  }
  const mutations = rawMuts
    .split(/[\s,;]+/)
    .map((s) => s.trim())
    .filter(Boolean);
  if (mutations.length === 0) {
    showStatusBanner("請輸入至少一個突變（例如 H:N54Q）或從 PTM 熱點表點擊「加入突變清單」。", "error");
    return;
  }

  const btn = document.getElementById("btn-run-bio-mutate");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "模擬突變中...";
  }
  try {
    const res = await apiFetch("/api/modules/biologics/mutate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sequence,
        mutations,
        name: `${name}-Mutant`,
        is_antibody: isAntibody,
        light_chain_sequence: lightChainSequence,
      }),
    });
    const data = await res.json();
    renderBiologicsMutationComparison(data);
    const dScore = Number(data.delta_score ?? 0);
    showStatusBanner(
      `突變前後對比完成（${mutations.join(", ")}）：評分變化 ${dScore >= 0 ? "+" : ""}${dScore}，已消除 ${(data.resolved_ptms || []).length} 處 PTM。`,
      "success"
    );
  } catch (err) {
    if (!err.message.includes("401")) {
      showStatusBanner(`突變工程模擬失敗：${err.message}`, "error");
    }
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "執行突變前後對比";
    }
  }
}

function renderBiologicsMutationComparison(data) {
  const box = document.getElementById("bio-mutate-compare");
  if (!box) return;
  box.replaceChildren();
  box.className = "";

  const fmtSigned = (v, unit = "") => {
    const n = Number(v ?? 0);
    return `${n >= 0 ? "+" : ""}${n}${unit}`;
  };

  const pills = document.createElement("div");
  pills.className = "metrics-strip";
  pills.style.marginTop = "0";
  setMetricsPills(pills, [
    { label: "套用突變", value: (data.applied_mutations || []).map((m) => m.mutation).join(", ") || "-" },
    { label: "分數變化 (ΔScore)", value: fmtSigned(data.delta_score) },
    { label: "ΔpI", value: fmtSigned(data.delta_pi) },
    { label: "ΔGRAVY", value: fmtSigned(data.delta_gravy) },
    { label: "Δ不穩定指數", value: fmtSigned(data.delta_instability_index) },
    { label: "已消除 PTM", value: `${(data.resolved_ptms || []).length} 處` },
    { label: "新增 PTM", value: `${(data.new_ptms || []).length} 處` },
  ]);
  box.appendChild(pills);

  const grid = document.createElement("div");
  grid.className = "compare-grid";

  const makeBioCard = (title, rep, cls) => {
    const card = document.createElement("div");
    card.className = `compare-card ${cls}`;
    const h4 = document.createElement("h4");
    h4.textContent = `${title} · Score ${rep.developability_score}/100 (Grade ${rep.developability_grade})`;
    card.appendChild(h4);

    const ptmSum = rep.ptm_summary || {};
    const lines = [
      `pI: ${rep.isoelectric_point} · Net Charge (pH 7.4): ${fmtSigned(rep.net_charge_ph74)}`,
      `GRAVY: ${rep.gravy} · SAP: ${rep.sap_score} · Instability: ${rep.instability_index}`,
      `PTM 熱點總數: ${ptmSum.total ?? (rep.ptm_liabilities || []).length} (High: ${ptmSum.high ?? 0}, CDR: ${ptmSum.cdr_ptm_count ?? 0})`,
      `Humanness: ${rep.humanness_score}/100 · Viscosity: ${rep.viscosity_risk}`,
    ];
    lines.forEach((ln) => {
      const div = document.createElement("div");
      div.textContent = ln;
      card.appendChild(div);
    });
    return card;
  };

  if (data.wild_type) grid.appendChild(makeBioCard("Wild-Type (WT)", data.wild_type, "wt"));
  if (data.mutant) grid.appendChild(makeBioCard("Mutant (突變體)", data.mutant, "mutant"));
  box.appendChild(grid);

  const resolved = data.resolved_ptms || [];
  const added = data.new_ptms || [];
  if (resolved.length > 0 || added.length > 0) {
    const detailStrip = document.createElement("div");
    detailStrip.className = "metrics-strip";
    resolved.forEach((p) => {
      const tag = document.createElement("span");
      tag.className = "tag pass";
      tag.textContent = `✓ 已消除: ${p.chain || "H"}:${p.motif}@${p.position} (${p.type})`;
      detailStrip.appendChild(tag);
    });
    added.forEach((p) => {
      const tag = document.createElement("span");
      tag.className = "tag fail";
      tag.textContent = `⚠ 新增: ${p.chain || "H"}:${p.motif}@${p.position} (${p.type})`;
      detailStrip.appendChild(tag);
    });
    box.appendChild(detailStrip);
  }
}

function renderBiologicsReport(data) {
  const setText = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = String(val);
  };
  setText("bio-kpi-len", `${data.length} aa`);
  setText("bio-kpi-mw", `${data.mw_kda} kDa`);
  setText("bio-kpi-pi", data.isoelectric_point);
  const chargeVal = Number(data.net_charge_ph74 ?? 0);
  setText("bio-kpi-charge", `${chargeVal >= 0 ? "+" : ""}${chargeVal.toFixed(2)}`);
  setText("bio-kpi-gravy", data.gravy);
  setText("bio-kpi-score", `${data.developability_score} (${data.developability_grade || "-"})`);

  // Dual-chain / CDR summary strip
  const chainSummaryEl = document.getElementById("bio-chain-summary");
  if (chainSummaryEl) {
    const chains = data.chains || {};
    const chainKeys = Object.keys(chains);
    if (data.is_dual_chain || chainKeys.length > 0) {
      const pills = [
        { label: "分析模式", value: data.is_dual_chain ? "VH + VL 雙鏈 Fv 合併" : "單鏈分析" },
      ];
      chainKeys.forEach((ck) => {
        const ch = chains[ck];
        if (!ch || typeof ch !== "object") return;
        const cdrTag = ch.cdr_annotated ? `CDR 熱點 ${ch.cdr_ptm_count ?? 0}` : "一般結構域";
        pills.push({
          label: `${ck} 鏈`,
          value: `${ch.length} aa · ${ch.mw_kda} kDa · pI ${ch.isoelectric_point} · ${cdrTag}`,
        });
      });
      setMetricsPills(chainSummaryEl, pills);
      chainSummaryEl.classList.remove("hidden");
    } else {
      chainSummaryEl.replaceChildren();
      chainSummaryEl.classList.add("hidden");
    }
  }

  // Recommendations list
  const recBox = document.getElementById("bio-recommendations");
  if (recBox) {
    recBox.replaceChildren();
    const recs = data.engineering_recommendations || [];
    recs.forEach((recText) => {
      const item = document.createElement("div");
      item.className = "bio-rec-item";
      appendInlineMarkdown(item, recText);
      recBox.appendChild(item);
    });
  }

  // Aggregation metrics pills (including 3D SASA-weighted SAP if PDB provided)
  const aggMetrics = [
    { label: "SAP 聚集分數", value: data.sap_score },
    { label: "聚集熱點區段", value: `${(data.aggregation_hotspots || []).length} 處` },
    { label: "黏度風險", value: `${data.viscosity_risk} (${data.viscosity_score})` },
    { label: "不穩定指數", value: `${data.instability_index} (${data.is_stable ? "Stable" : "Unstable"})` },
    { label: "Humanness", value: `${data.humanness_score}/100` },
  ];
  if (data.sasa_weighted_sap_score != null) {
    aggMetrics.splice(1, 0, { label: "3D SASA 加權 SAP", value: data.sasa_weighted_sap_score });
  }
  setMetricsPills(document.getElementById("bio-agg-metrics"), aggMetrics);

  // PTM liabilities table
  const ptms = data.ptm_liabilities || [];
  const ptmCount = document.getElementById("bio-ptm-count");
  const ptmSummary = data.ptm_summary || {};
  const cdrPtmTotal = ptmSummary.cdr_ptm_count != null
    ? ptmSummary.cdr_ptm_count
    : ptms.filter((p) => Boolean(p.in_cdr) || /^CDR/i.test(String(p.region || ""))).length;
  if (ptmCount) {
    const cdrPart = cdrPtmTotal > 0 ? ` · CDR 區熱點 ${cdrPtmTotal}` : "";
    ptmCount.textContent = `總計 ${ptmSummary.total ?? ptms.length} 處（高風險 ${ptmSummary.high ?? 0} · 中風險 ${ptmSummary.medium ?? 0} · 低風險 ${ptmSummary.low ?? 0}${cdrPart}）`;
  }

  const tbody = document.querySelector("#bio-ptm-table tbody");
  if (tbody) {
    tbody.replaceChildren();
    if (ptms.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 7;
      td.className = "muted-label";
      td.textContent = "未偵測到典型 PTM 化學降解熱點。";
      tr.appendChild(td);
      tbody.appendChild(tr);
    } else {
      ptms.forEach((p) => {
        const regionText = String(p.region || "Domain");
        const chainText = String(p.chain || "").trim();
        const isCdr = Boolean(p.in_cdr) || /^CDR/i.test(regionText);

        const tr = document.createElement("tr");
        if (isCdr) tr.classList.add("cdr-ptm-row");

        const posStr = p.end_position && p.end_position !== p.position
          ? `${p.position}-${p.end_position}`
          : String(p.position);
        tr.appendChild(makeCell(posStr, { bold: true }));

        // Chain / Region cell with prominent CDR badge
        const regTd = document.createElement("td");
        if (chainText) {
          const chSpan = document.createElement("span");
          chSpan.className = "tag chain-pill";
          chSpan.textContent = `${chainText} 鏈`;
          regTd.appendChild(chSpan);
        }
        const regSpan = document.createElement("span");
        regSpan.className = `tag ${isCdr ? "cdr" : "region"}`;
        regSpan.textContent = isCdr ? `★ ${regionText}` : regionText;
        if (p.cdr_risk_elevated) {
          regSpan.title = "落於抗體 CDR 抗原結合區，風險等級與扣分權重已自動提升";
        }
        regTd.appendChild(regSpan);
        tr.appendChild(regTd);

        tr.appendChild(makeCell(p.motif, { className: "mono" }));
        tr.appendChild(makeCell(p.type));
        const sevClass = p.severity === "High" ? "fail" : (p.severity === "Medium" ? "warn" : "pass");
        tr.appendChild(makeCell(p.severity, { tagClass: sevClass }));
        const recTd = document.createElement("td");
        recTd.style.whiteSpace = "normal";
        recTd.textContent = p.recommendation || "";
        tr.appendChild(recTd);

        const actTd = document.createElement("td");
        const mutToken = suggestMutationFromPtm(p);
        const addMutBtn = document.createElement("button");
        addMutBtn.type = "button";
        addMutBtn.className = "btn-secondary btn-xs";
        addMutBtn.textContent = `加入 ${mutToken}`;
        addMutBtn.title = `將建議突變 ${mutToken} 加入突變清單`;
        addMutBtn.addEventListener("click", () => addMutationToList(mutToken));
        actTd.appendChild(addMutBtn);
        tr.appendChild(actTd);

        tbody.appendChild(tr);
      });
    }
  }

  renderBiologicsAggChart(data);
}

function renderBiologicsAggChart(data) {
  const canvas = document.getElementById("bio-agg-chart");
  if (!canvas) return;
  const { ctx, w, h } = setupHiDPICanvas(canvas);
  ctx.clearRect(0, 0, w, h);

  const profile = data?.hydropathy_profile || [];
  if (profile.length === 0) {
    ctx.fillStyle = "#93a3c7";
    ctx.font = "12px Segoe UI";
    ctx.textAlign = "center";
    ctx.fillText("執行生物製劑序列分析後將顯示 7-mer 疏水聚集風險曲線", w / 2, h / 2);
    ctx.textAlign = "left";
    return;
  }

  const margin = { top: 34, right: 18, bottom: 32, left: 48 };
  const plotW = Math.max(40, w - margin.left - margin.right);
  const plotH = Math.max(40, h - margin.top - margin.bottom);

  const scores = profile.map((p) => Number(p.score || 0));
  const yMin = Math.min(-3.0, Math.floor(Math.min(...scores) - 0.5));
  const yMax = Math.max(2.5, Math.ceil(Math.max(...scores) + 0.5));
  const span = Math.max(1e-3, yMax - yMin);
  const threshold = 1.15;

  const xOf = (idx) => margin.left + (idx / Math.max(1, profile.length - 1)) * plotW;
  const yOf = (val) => margin.top + plotH - ((val - yMin) / span) * plotH;

  // Grid & Y-axis ticks
  ctx.font = "10px Segoe UI";
  ctx.textAlign = "right";
  const ticks = 4;
  for (let i = 0; i <= ticks; i++) {
    const frac = i / ticks;
    const val = yMin + frac * span;
    const y = yOf(val);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(margin.left, y);
    ctx.lineTo(margin.left + plotW, y);
    ctx.stroke();
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(val.toFixed(1), margin.left - 6, y + 3);
  }

  // Zero line
  const zeroY = yOf(0);
  ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
  ctx.beginPath();
  ctx.moveTo(margin.left, zeroY);
  ctx.lineTo(margin.left + plotW, zeroY);
  ctx.stroke();

  // Aggregation risk threshold line (score >= 1.15)
  const threshY = yOf(threshold);
  ctx.strokeStyle = "#f87171";
  ctx.lineWidth = 1.3;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(margin.left, threshY);
  ctx.lineTo(margin.left + plotW, threshY);
  ctx.stroke();
  ctx.setLineDash([]);

  // Highlight hotspot spans
  (data.aggregation_hotspots || []).forEach((hs) => {
    const startIdx = Math.max(0, profile.findIndex((p) => p.position >= hs.start));
    let endIdx = profile.length - 1;
    for (let k = profile.length - 1; k >= 0; k--) {
      if (profile[k].position <= hs.end) {
        endIdx = k;
        break;
      }
    }
    const x1 = xOf(startIdx);
    const x2 = Math.max(x1 + 6, xOf(endIdx));
    ctx.fillStyle = "rgba(248, 113, 113, 0.18)";
    ctx.fillRect(x1, margin.top, x2 - x1, plotH);
  });

  // Main 7-mer hydropathy curve
  ctx.strokeStyle = "#4cc9f0";
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  profile.forEach((p, idx) => {
    const x = xOf(idx);
    const y = yOf(Number(p.score || 0));
    if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Highlight points above threshold in red
  profile.forEach((p, idx) => {
    const sc = Number(p.score || 0);
    if (sc >= threshold || Number(p.sap_window || 0) >= 0.22) {
      ctx.fillStyle = "#f87171";
      ctx.beginPath();
      ctx.arc(xOf(idx), yOf(sc), 3.0, 0, Math.PI * 2);
      ctx.fill();
    }
  });

  // Axes
  ctx.strokeStyle = "#475569";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(margin.left, margin.top);
  ctx.lineTo(margin.left, margin.top + plotH);
  ctx.lineTo(margin.left + plotW, margin.top + plotH);
  ctx.stroke();

  // Legend & labels
  ctx.textAlign = "left";
  ctx.font = "10.5px Segoe UI";
  ctx.fillStyle = "#7dd3fc";
  ctx.fillText("● 7-mer 疏水性指數 (Kyte-Doolittle)", margin.left, 16);
  ctx.fillStyle = "#fca5a5";
  ctx.fillText("┄ 聚集風險門檻 (1.15)", margin.left + 195, 16);

  ctx.fillStyle = "#cbd5e1";
  ctx.font = "10px Segoe UI";
  ctx.fillText(`Pos ${profile[0].position}`, margin.left, h - 10);
  ctx.textAlign = "center";
  ctx.fillText(`Pos ${profile[Math.floor(profile.length / 2)].position}`, margin.left + plotW / 2, h - 10);
  ctx.textAlign = "right";
  ctx.fillText(`Pos ${profile[profile.length - 1].position}`, margin.left + plotW, h - 10);
  ctx.textAlign = "left";
}
