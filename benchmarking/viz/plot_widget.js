/* ==========================================================================
   Tesseract-BP-OSD Interactive Plot & Telemetry Widget
   - Works standalone (in benchmarking/viz/explorer.html) AND embedded inside
     SlideEngine (`SlideEngine.registerAnimation("viz_plot", mountVizPlot)`).
   - Supports:
     1. Unified Speed-Accuracy Tradeoff Explorer (All Families & Decoders;
        arrows ONLY on [B] -> [G] -> [M] -> [O]; [R] and [T] standalone)
     2. Superdense Color Code Distance Scaling (d = 3..23, [B], [G], [M], [R], [O])
     3. Bivariate Bicycle & Gross Physical Error Rate Sweep (p = 0.001..0.005,
        [B], [G], [M], [R], [O])
     4. Dual-Panel Circuit Size Scaling Explorer (optional view_configs):
        Panel (a) LER Line Plot + Panel (b) Decode CPU Time per Round
     5. Grouped Round-Sweep Comparison (optional view_configs)
     6. Stage Shot-Flow & CPU Compute Breakdown Explorer (Stage 1 / Stage 2 / Stage 3)
   ========================================================================== */

(function () {
  "use strict";

  const DEC_ORDER = ["B", "G", "M", "O", "E", "E*", "R", "T", "L"];
  const SCALING_DEC_ORDER = ["B", "G", "M", "R", "O", "E", "E*", "L"];
  const SIZE_SCALING_DEC_ORDER = ["AQ", "H", "E*", "E", "O", "M", "R", "G", "B", "L"];
  const ROUND_SWEEP_DEC_ORDER = ["B", "M", "E", "E*"];

  const SERIES_STYLE_7 = [
    { id: "AQ", label: "AQ Baseline (AlphaQubit)", short: "AQ Baseline", color: "#283142", shape: "D", dash: [6, 4], lw: 2.2 },
    { id: "H", label: "External Reference Decoder", short: "Ref Decoder", color: "#BE123C", shape: "^", dash: [6, 3, 2, 3], lw: 2.2 },
    { id: "B", label: "[B] Baseline Tesseract", short: "[B] Base", color: "#202124", shape: "h", dash: [6, 3], lw: 2.0 },
    { id: "G", label: "[G] Gari Tesseract", short: "[G] Gari Tesseract", color: "#1E8E3E", shape: "^", dash: [4, 3], lw: 2.0 },
    { id: "M", label: "[M] Multi-Pass Tesseract (beam 20, 21 orders)", short: "[M] MP-Tess", color: "#1967D2", shape: "D", dash: [7, 3, 2, 3], lw: 2.1 },
    { id: "R", label: "[R] Relay-BP", short: "[R] Relay-BP", color: "#E66100", shape: "P", dash: [3, 3], lw: 2.0 },
    { id: "T", label: "[T] Telescoping-BP", short: "[T] Telescoping-BP", color: "#7B3F00", shape: "p", dash: [5, 2], lw: 2.0 },
    { id: "L", label: "[L] LDPC BP-OSD (stimbposd)", short: "[L] LDPC BP-OSD", color: "#8E24AA", shape: "*", dash: [2, 2], lw: 2.0 },
    { id: "O", label: "[O] Multi-Pass BP-OSD", short: "[O] MP-BP-OSD", color: "#0284C7", shape: "o", dash: [4, 2], lw: 2.1 },
    { id: "E", label: "[E] BP-EOSD", short: "[E] BP-EOSD", color: "#008080", shape: "s", dash: [], lw: 2.6 },
    { id: "E*", label: "[E*] BP-EOSD*", short: "[E*] BP-EOSD*", color: "#D97706", shape: "P", dash: [], lw: 2.6 }
  ];

  const LOW_STAT_NOTE = "hollow: <5 errors; \u25bc: 0 errors, 95% upper bound";

  function getErrCount(r) {
    if (!r) return 0;
    if (r.eff_failures !== undefined && r.eff_failures !== null) return Number(r.eff_failures);
    return Number(r.num_errors || 0) + Number(r.num_low_confidence || 0);
  }

  function isZeroErrRec(r) {
    if (r && r.reference_only) return false;
    return !r || Boolean(r.ler_upper_bound) || getErrCount(r) <= 0;
  }

  function isLowStatRec(r) {
    if (!r || r.reference_only || isZeroErrRec(r)) return false;
    const e = getErrCount(r);
    return e >= 1 && e <= 4;
  }

  function ubXOffsets(pts, spread = 8) {
    const out = pts.map((p) => p.x);
    const groups = [];
    pts.forEach((p, idx) => {
      let placed = false;
      for (const g of groups) {
        const rep = pts[g[0]];
        if (Math.abs(p.x - rep.x) < 4 && p.val > 0 && rep.val > 0 && Math.abs(Math.log10(p.val) - Math.log10(rep.val)) < 0.08) {
          g.push(idx);
          placed = true;
          break;
        }
      }
      if (!placed) groups.push([idx]);
    });
    groups.forEach((g) => {
      if (g.length <= 1) return;
      g.forEach((idx, pos) => {
        out[idx] = pts[idx].x + (pos - 0.5 * (g.length - 1)) * spread;
      });
    });
    return out;
  }

  function hexToRgba(hex, alpha) {
    const clean = String(hex || "#1967D2").replace("#", "");
    const num = parseInt(clean.length === 3 ? clean.replace(/(.)/g, "$1$1") : clean, 16);
    const r = (num >> 16) & 255;
    const g = (num >> 8) & 255;
    const b = num & 255;
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  const STAGE_COLORS = {
    stage1_bp: { color: "#1E8E3E", label: "Pass 0+1: BP converged" },
    stage1_osd: { color: "#1967D2", label: "Ensemble OSD post-processing" },
    stage2: { color: "#F59E0B", label: "Stage 2: Mono BP-EOSD" },
    stage3: { color: "#DC2626", label: "Stage 3: Tesseract A* Fallback" }
  };

  function formatSci(val, digits = 2) {
    if (val === null || val === undefined || isNaN(val)) return "n/a";
    if (val === 0) return "0";
    if (val >= 0.01 && val < 1000) return Number(val).toPrecision(digits + 1);
    const exp = Math.floor(Math.log10(Math.abs(val)));
    const mant = val / Math.pow(10, exp);
    return `${mant.toFixed(digits)}e${exp >= 0 ? "+" : ""}${exp}`;
  }

  function formatTime(sec) {
    if (sec === null || sec === undefined || isNaN(sec)) return "n/a";
    if (sec < 1e-3) return `${(sec * 1e6).toFixed(1)} µs`;
    if (sec < 1.0) return `${(sec * 1e3).toFixed(2)} ms`;
    return `${sec.toFixed(2)} s`;
  }

  function injectStylesOnce() {
    if (document.getElementById("tesseract-viz-widget-styles")) return;
    const style = document.createElement("style");
    style.id = "tesseract-viz-widget-styles";
    style.textContent = `
      .tviz-root {
        display: flex;
        flex-direction: column;
        width: 100%;
        height: 100%;
        min-height: 0;
        background: #ffffff;
        border: none;
        border-radius: 0;
        overflow: hidden;
        font-family: "Google Sans", "DM Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        color: #202124;
        position: relative;
        box-shadow: none;
      }
      .tviz-toolbar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 6px;
        padding: 6px 12px;
        background: #ffffff;
        border-bottom: 1px solid #ebecef;
        font-size: 0.72rem;
      }
      .tviz-toolbar-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 4px;
      }
      .tviz-group-label {
        font-family: "Google Sans", "Space Mono", sans-serif;
        font-size: 0.65rem;
        font-weight: 600;
        text-transform: uppercase;
        color: #5f6368;
        margin-right: 2px;
        letter-spacing: 0.04em;
      }
      .tviz-pill {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        padding: 3px 8px;
        border-radius: 4px;
        border: 1px solid #dadce0;
        background: #ffffff;
        color: #3c4043;
        font-size: 0.68rem;
        font-weight: 500;
        cursor: pointer;
        user-select: none;
        transition: all 0.12s ease;
        line-height: 1.2;
      }
      .tviz-pill:hover {
        border-color: #1967d2;
        color: #1967d2;
      }
      .tviz-pill.active {
        background: #1967d2;
        color: #ffffff;
        border-color: #1967d2;
      }
      .tviz-pill.quick-pill {
        background: #f8fafc;
        border-color: #cbd5e1;
        color: #0f172a;
        font-weight: 600;
      }
      .tviz-pill.quick-pill:hover {
        background: #eff6ff;
        border-color: #1967d2;
        color: #1967d2;
      }
      .tviz-pill.dec-pill.active {
        background: #202124;
        color: #ffffff;
        border-color: #202124;
      }
      .tviz-pill.prov-btn {
        background: #f8f9fa;
        color: #3c4043;
        border-color: #dadce0;
        font-family: "Space Mono", monospace;
        font-size: 0.65rem;
      }
      .tviz-pill.prov-btn.active {
        background: #202124;
        color: #ffffff;
        border-color: #202124;
      }
      .tviz-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        display: inline-block;
        border: 1.5px solid currentColor;
      }
      .tviz-canvas-wrap {
        flex: 1;
        position: relative;
        width: 100%;
        min-height: 0;
        background: #ffffff;
        overflow: hidden;
      }
      .tviz-canvas {
        width: 100%;
        height: 100%;
        display: block;
        cursor: crosshair;
      }
      .tviz-tooltip {
        position: absolute;
        pointer-events: none;
        background: rgba(15, 23, 42, 0.96);
        color: #f8fafc;
        padding: 9px 11px;
        border-radius: 7px;
        font-size: 0.72rem;
        line-height: 1.42;
        max-width: 340px;
        z-index: 30;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
        border: 1px solid rgba(148, 163, 184, 0.35);
        display: none;
      }
      .tviz-tooltip-title {
        font-weight: 700;
        font-size: 0.77rem;
        color: #38bdf8;
        margin-bottom: 4px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.25);
        padding-bottom: 3px;
      }
      .tviz-tooltip-grid {
        display: grid;
        grid-template-columns: auto 1fr;
        gap: 2px 8px;
      }
      .tviz-tooltip-key {
        color: #94a3b8;
        font-weight: 500;
      }
      .tviz-tooltip-val {
        color: #f8fafc;
        font-family: "Space Mono", monospace;
        font-size: 0.68rem;
        text-align: right;
      }
      .tviz-tooltip-cli {
        margin-top: 5px;
        padding-top: 4px;
        border-top: 1px solid rgba(148, 163, 184, 0.25);
        font-family: "Space Mono", monospace;
        font-size: 0.62rem;
        color: #a7f3d0;
        word-break: break-all;
      }
      .tviz-prov-drawer {
        position: absolute;
        inset: auto 10px 10px 10px;
        max-height: 62%;
        overflow-y: auto;
        background: rgba(15, 23, 42, 0.97);
        color: #e2e8f0;
        border-radius: 8px;
        padding: 12px 14px;
        z-index: 25;
        font-family: "Space Mono", monospace;
        font-size: 0.69rem;
        line-height: 1.48;
        border: 1px solid #334155;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
        display: none;
      }
      .tviz-prov-drawer.open {
        display: block;
      }
      .tviz-footer {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 4px 12px;
        background: #ffffff;
        border-top: 1px solid #ebecef;
        font-size: 0.65rem;
        color: #5f6368;
        font-family: "Space Mono", monospace;
      }
    `;
    document.head.appendChild(style);
  }

  function getViewConfigs(dataset) {
    return Object.assign(
      {},
      (typeof window !== "undefined" && window.TESSERACT_INTERNAL_VIEW_CONFIGS) || {},
      (dataset && dataset.view_configs) || {}
    );
  }

  function getSizeScalingConfig(dataset, family, preset, codes) {
    const viewConfigs = getViewConfigs(dataset);
    const byFam = viewConfigs.size_scaling_by_family || {};
    const byPreset = viewConfigs.size_scaling_by_preset || {};
    if (family && byFam[family]) return byFam[family];
    if (preset && byPreset[preset]) return byPreset[preset];
    if (Array.isArray(codes) && codes.length > 0) {
      const circuitsMap = (dataset && dataset.circuits) || {};
      const f0 = circuitsMap[codes[0]] && circuitsMap[codes[0]].family;
      if (f0 && byFam[f0]) return byFam[f0];
      const entries = Object.values(byFam);
      for (let i = 0; i < entries.length; i++) {
        if (Array.isArray(entries[i].tags) && codes.some((c) => entries[i].tags.includes(c))) {
          return entries[i];
        }
      }
    }
    return viewConfigs.size_scaling || {};
  }

  function getBasisGroupForFamily(dataset, family, codes) {
    const viewConfigs = getViewConfigs(dataset);
    const groups = viewConfigs.basis_groups || {};
    const circuitsMap = (dataset && dataset.circuits) || {};
    let fam = family || "";
    if (!fam && Array.isArray(codes) && codes.length > 0) {
      fam = (circuitsMap[codes[0]] && circuitsMap[codes[0]].family) || "";
    }
    if (!fam) return null;
    const entries = Object.values(groups);
    for (let i = 0; i < entries.length; i++) {
      const g = entries[i];
      if (g && Array.isArray(g.bases) && g.bases.some((b) => b.family === fam)) {
        return g;
      }
    }
    return null;
  }

  function getAllSizeScalingTags(dataset) {
    const circuitsMap = (dataset && dataset.circuits) || {};
    const viewConfigs = getViewConfigs(dataset);
    const byFam = viewConfigs.size_scaling_by_family || {};
    const out = [];
    Object.values(byFam).forEach((cfg) => {
      if (cfg && Array.isArray(cfg.tags)) {
        cfg.tags.forEach((t) => {
          if (circuitsMap[t] && !out.includes(t)) out.push(t);
        });
      }
    });
    if (out.length === 0 && viewConfigs.size_scaling && Array.isArray(viewConfigs.size_scaling.tags)) {
      viewConfigs.size_scaling.tags.forEach((t) => {
        if (circuitsMap[t] && !out.includes(t)) out.push(t);
      });
    }
    return out;
  }

  function resolveInitialState(props, dataset, byKey) {
    const p = props || {};
    const circuitsMap = dataset.circuits || {};
    const allCircuitTags = Object.keys(circuitsMap);
    const viewConfigs = getViewConfigs(dataset);
    const viewAliases = viewConfigs.view_aliases || {};
    const tagsByFamily = (fam) => allCircuitTags.filter((t) => circuitsMap[t] && circuitsMap[t].family === fam);
    const rsCfg = viewConfigs.round_sweep || {};
    const rsweepGroups = Array.isArray(rsCfg.groups) ? rsCfg.groups : [];
    const rsweepTagList = rsweepGroups.reduce(
      (acc, g) => acc.concat((g.rounds || []).map((r) => r.tag).filter((t) => circuitsMap[t])),
      []
    );
    const ssCfg = getSizeScalingConfig(dataset, p.family, p.preset, p.codes);
    const scaleTags = Array.isArray(ssCfg.tags)
      ? ssCfg.tags.filter((t) => circuitsMap[t])
      : [];

    const rawView = viewAliases[p.view] || viewAliases[p.plotType] || viewAliases[p.preset] || p.view || p.plotType || "tradeoff";
    let mode = "tradeoff";
    if (rawView === "cc_scaling" || p.preset === "cc_scaling") {
      mode = "cc_scaling";
    } else if (rawView === "bb_psweep" || p.preset === "bb_psweep") {
      mode = "bb_psweep";
    } else if (rawView === "round_sweep" || p.preset === "round_sweep") {
      mode = "round_sweep";
    } else if (rawView === "size_scaling" || p.preset === "size_scaling") {
      mode = "size_scaling";
    } else if (rawView === "stage_breakdown") {
      mode = "stage_breakdown";
    }

    const allCcTags = [
      "cc_d3",
      "cc_d5",
      "cc_d7",
      "cc_d9",
      "cc_d11",
      "cc_d13",
      "cc_d15",
      "cc_d17",
      "cc_d19",
      "cc_d21",
      "cc_d23"
    ].filter((c) => circuitsMap[c]);

    const bbCode =
      p.code === "bb_d12_gross" || p.code === "gross_d12" || p.preset === "bb_gross"
        ? "bb_d12_gross"
        : "bb_d6";

    const mapTradeoffCode = (c) =>
      c === "bb_d12_gross" && circuitsMap["bb_d12_gross_p0.004"] ? "bb_d12_gross_p0.004" : c;
    const inferFamilyFromCodes = (codes) => {
      const fams = Array.from(
        new Set((codes || []).map((c) => circuitsMap[c] && circuitsMap[c].family).filter(Boolean))
      );
      return fams.length === 1 ? fams[0] : "";
    };
    const defaultCcTradeoff = () => {
      const d79 = ["cc_d7", "cc_d9"].filter((c) => circuitsMap[c]);
      return d79.length > 0 ? d79 : ["cc_d5", "cc_d7", "cc_d9"].filter((c) => circuitsMap[c]);
    };

    let activeCodes = [];
    if (mode === "cc_scaling") {
      if (Array.isArray(p.codes) && p.codes.length > 0) {
        activeCodes = p.codes.filter((c) => circuitsMap[c] && allCcTags.includes(c));
      } else if (Array.isArray(p.distances) && p.distances.length > 0) {
        activeCodes = p.distances.map((d) => `cc_d${d}`).filter((c) => circuitsMap[c]);
      }
      if (activeCodes.length === 0) activeCodes = allCcTags.slice();
    } else if (mode === "bb_psweep") {
      activeCodes = [bbCode];
    } else if (mode === "tradeoff") {
      const grossTradeoff = circuitsMap["bb_d12_gross_p0.004"] ? "bb_d12_gross_p0.004" : "bb_d12_gross";
      const requestedFam = p.family && p.family !== "all" ? p.family : "";
      if (p.preset === "unified" || p.preset === "color_codes" || p.code === "cc") {
        activeCodes = Array.isArray(p.codes) && p.codes.length > 0 && p.preset !== "unified"
          ? p.codes.map(mapTradeoffCode).filter((c) => circuitsMap[c] && circuitsMap[c].family === "cc")
          : defaultCcTradeoff();
        if (activeCodes.length === 0) activeCodes = defaultCcTradeoff();
      } else if (p.preset === "bivariate_bicycle" || p.preset === "gross" || p.code === "bb") {
        activeCodes = Array.isArray(p.codes) && p.codes.length > 0
          ? p.codes.map(mapTradeoffCode).filter((c) => circuitsMap[c] && circuitsMap[c].family === "bb")
          : ["bb_d6", grossTradeoff].filter((c) => circuitsMap[c]);
        if (activeCodes.length === 0) activeCodes = ["bb_d6", grossTradeoff].filter((c) => circuitsMap[c]);
      } else if (p.preset === "mitten" || p.code === "mitten_d10" || p.code === "mitten") {
        activeCodes = ["mitten_d10"].filter((c) => circuitsMap[c]);
      } else if (Array.isArray(p.codes) && p.codes.length > 0) {
        const mapped = p.codes.map(mapTradeoffCode).filter((c) => circuitsMap[c]);
        const targetFam = requestedFam || inferFamilyFromCodes(mapped) || (mapped[0] && circuitsMap[mapped[0]] && circuitsMap[mapped[0]].family) || "cc";
        activeCodes = mapped.filter((c) => circuitsMap[c] && circuitsMap[c].family === targetFam);
        if (activeCodes.length === 0) {
          activeCodes = targetFam === "cc" ? defaultCcTradeoff() : tagsByFamily(targetFam);
        }
      } else if (requestedFam && tagsByFamily(requestedFam).length > 0) {
        activeCodes = requestedFam === "cc" ? defaultCcTradeoff() : tagsByFamily(requestedFam);
      } else if (p.preset && tagsByFamily(p.preset).length > 0) {
        activeCodes = tagsByFamily(p.preset);
      } else if (p.code && tagsByFamily(p.code).length > 0) {
        activeCodes = tagsByFamily(p.code);
      } else if (Array.isArray(p.distances)) {
        activeCodes = p.distances.map((d) => `cc_d${d}`).filter((c) => circuitsMap[c]);
      } else {
        activeCodes = defaultCcTradeoff();
      }
    } else if (mode === "round_sweep") {
      if (Array.isArray(p.codes) && p.codes.length > 0) {
        activeCodes = p.codes.filter((c) => circuitsMap[c] && (rsweepTagList.length === 0 || rsweepTagList.includes(c)));
      }
      if (activeCodes.length === 0) {
        activeCodes = rsweepTagList.slice();
      }
    } else if (mode === "size_scaling") {
      if (Array.isArray(p.codes) && p.codes.length > 0) {
        activeCodes = p.codes.filter((c) => circuitsMap[c] && (scaleTags.length === 0 || scaleTags.includes(c)));
      }
      if (activeCodes.length === 0) {
        activeCodes = scaleTags.slice();
      }
    } else if (mode === "stage_breakdown") {
      const isAllStage = p.preset === "all_families" || p.code === "all_families" || p.family === "all";
      if (Array.isArray(p.codes) && p.codes.length > 0) {
        activeCodes = p.codes.filter((c) => circuitsMap[c]);
      } else if (isAllStage) {
        const extraStageTags = allCircuitTags.filter((t) => circuitsMap[t] && circuitsMap[t].is_public === false);
        activeCodes = ["cc_d5", "cc_d7", "cc_d9", "cc_d11", "bb_d6", "bb_d12_gross", "mitten_d10"]
          .concat(extraStageTags)
          .filter((c) => circuitsMap[c]);
      } else if (Array.isArray(p.distances)) {
        activeCodes = p.distances.map((d) => `cc_d${d}`).filter((c) => circuitsMap[c]);
      } else {
        const d5to23 = allCcTags.filter((c) => c !== "cc_d3");
        activeCodes = d5to23.length > 0 ? d5to23 : ["cc_d5", "cc_d7", "cc_d9", "cc_d11"];
      }
    }

    const formatFamLabel = (fam) =>
      String(fam || "")
        .replace(/_/g, " ")
        .replace(/\b\w/g, (ch) => ch.toUpperCase());

    let family =
      mode === "cc_scaling"
        ? "cc"
        : mode === "bb_psweep"
        ? "bb"
        : mode === "round_sweep"
        ? (p.family || rsCfg.family || inferFamilyFromCodes(activeCodes))
        : mode === "size_scaling"
        ? (p.family || ssCfg.family || inferFamilyFromCodes(activeCodes))
        : mode === "stage_breakdown"
        ? (p.family === "all" || p.preset === "all_families" || p.code === "all_families"
            ? "all"
            : (p.family || inferFamilyFromCodes(activeCodes) || "cc"))
        : ((p.family && p.family !== "all" ? p.family : "") ||
            inferFamilyFromCodes(activeCodes) ||
            (p.preset === "bivariate_bicycle" || p.preset === "gross" ? "bb" : p.preset === "mitten" ? "mitten" : "cc"));

    const ssDecOrder = Array.isArray(ssCfg.decoders) ? ssCfg.decoders : SIZE_SCALING_DEC_ORDER;
    const rsDecOrder = Array.isArray(rsCfg.decoders) ? rsCfg.decoders : ROUND_SWEEP_DEC_ORDER;

    const activeDecoders =
      mode === "size_scaling"
        ? Array.isArray(p.decoders)
          ? Array.from(new Set(p.decoders.filter((d) => ssDecOrder.includes(d))))
          : ssDecOrder.slice()
        : mode === "round_sweep"
        ? Array.isArray(p.decoders)
          ? Array.from(new Set(p.decoders.filter((d) => rsDecOrder.includes(d))))
          : rsDecOrder.slice()
        : mode === "cc_scaling" || mode === "bb_psweep"
        ? Array.isArray(p.decoders)
          ? Array.from(new Set(p.decoders.filter((d) => SCALING_DEC_ORDER.includes(d))))
          : ["B", "G", "M", "R", "O", "E", "E*", "L"]
        : Array.isArray(p.decoders)
        ? Array.from(new Set(p.decoders.filter((d) => DEC_ORDER.includes(d))))
        : ["B", "G", "M", "O", "E", "E*", "R", "T", "L"];

    let stageDecoder = "E";
    if (Array.isArray(p.decoders) && (p.decoders.includes("E*") || p.decoders.includes("E"))) {
      stageDecoder = p.decoders.includes("E*") ? "E*" : "E";
    } else if (activeCodes.some((t) => byKey && byKey[`${t}__E*`] && byKey[`${t}__E*`].telemetry_ok)) {
      stageDecoder = "E*";
    }
    if (stageDecoder === "E*" && !activeCodes.some((t) => byKey && byKey[`${t}__E*`] && byKey[`${t}__E*`].telemetry_ok)) {
      stageDecoder = "E";
    }

    const resolvedPreset = (p.preset === "unified" ? "color_codes" : p.preset) || null;
    const lockSinglePlot = p.showPlotSwitcher !== true;
    let plotTitle = p.title || "";
    if (!plotTitle) {
      if (mode === "cc_scaling") {
        plotTitle = "Superdense Color Codes (d = 3 .. 23, p = 0.001) · [B], [G], [M], [R], [O], [E], [E*], [L] (No Telescopic)";
      } else if (mode === "bb_psweep") {
        plotTitle =
          bbCode === "bb_d12_gross"
            ? "Gross Code [[144, 12, 12]] (d = 12, p = 0.001..0.005) · [B], [G], [M], [R], [O], [E], [E*], [L]"
            : "Bivariate Bicycle [[72, 12, 6]] (d = 6, p = 0.001..0.005) · [B], [G], [M], [R], [O], [E], [E*], [L]";
      } else if (mode === "stage_breakdown") {
        const decLbl = stageDecoder === "E*" ? "[E*] BP-EOSD*" : "[E] BP-EOSD";
        plotTitle =
          family === "all"
            ? `Stage Shot-Flow & CPU Time Breakdown (${decLbl}) · All Code Families`
            : `Stage Shot-Flow & CPU Time Breakdown (${decLbl}) · Color Codes (d = 5 .. 23)`;
      } else if (mode === "round_sweep") {
        plotTitle = rsCfg.title || "Round-Count Sweep ([B], [M], [E], [E*])";
      } else if (mode === "size_scaling") {
        plotTitle = ssCfg.title || "Circuit Size Scaling: (a) LER vs Reference & (b) Decode CPU Time";
      } else if (family === "bb") {
        plotTitle = "Speed-Accuracy Tradeoff · Bivariate Bicycle & Gross [[144,12,12]]";
      } else if (family === "mitten") {
        plotTitle = "Speed-Accuracy Tradeoff · High-Rate Mitten Code [[150, 30, 10]]";
      } else if (family === "cc") {
        plotTitle = "Speed-Accuracy Tradeoff · Superdense Color Codes (p = 0.001)";
      } else {
        plotTitle = `Speed-Accuracy Tradeoff · ${formatFamLabel(family)}`;
      }
    }

    return {
      mode,
      preset: resolvedPreset,
      family,
      bbCode,
      stageDecoder,
      lockSinglePlot,
      plotTitle,
      initialCodes: activeCodes.slice(),
      activeCodes,
      activeDecoders,
      xScale: p.xScale || "log",
      yNorm: p.norm === "per_logical" ? "per_logical" : "block",
      scaleSubView: p.scaleSubView || "dual",
      zoom: 1.0,
      panX: 0,
      panY: 0,
      showProvenance: false,
      hoveredItem: null
    };
  }

  function mountVizPlot(container, props) {
    if (!container) return;
    const pView = String((props && (props.view || props.plotType || props.preset)) || "").toLowerCase();
    if (
      (pView.includes("ablation_") || pView === "bp_comp" || pView === "bp_algo" || pView === "osd_comp" || pView === "osd_algo") &&
      window.TesseractViz &&
      typeof window.TesseractViz["bp_osd_isd_pipeline"] === "function"
    ) {
      return window.TesseractViz["bp_osd_isd_pipeline"](container, props);
    }
    const QEC_PRIMITIVE_VIEWS = [
      "bp_minsum_stepper",
      "bp_4cycle_oscillation",
      "bp_4cycle",
      "gari_transform",
      "multipass_funnel",
      "qec_primitives"
    ];
    if (QEC_PRIMITIVE_VIEWS.includes(pView) && window.TesseractViz && typeof window.TesseractViz[pView] === "function") {
      return window.TesseractViz[pView](container, props);
    }
    if (
      pView &&
      pView !== "viz_plot" &&
      window.TesseractViz &&
      typeof window.TesseractViz[pView] === "function" &&
      window.TesseractViz[pView] !== mountVizPlot
    ) {
      return window.TesseractViz[pView](container, props);
    }
    injectStylesOnce();

    const dataset = window.TESSERACT_VIZ_DATASETS || window.TESSERACT_DATASETS;
    if (!dataset || !Array.isArray(dataset.records)) {
      container.innerHTML = `<div style="padding:18px;color:#b91c1c;font-family:monospace;">Missing window.TESSERACT_VIZ_DATASETS (load datasets.js before plot_widget.js).</div>`;
      return;
    }

    const byKey = {};
    dataset.records.forEach((r) => {
      if (DEC_ORDER.includes(r.decoder_id) || SIZE_SCALING_DEC_ORDER.includes(r.decoder_id)) {
        byKey[`${r.tag}__${r.decoder_id}`] = r;
      }
    });

    const state = resolveInitialState(props, dataset, byKey);

    container.innerHTML = "";
    const root = document.createElement("div");
    root.className = "tviz-root";

    const toolbar = document.createElement("div");
    toolbar.className = "tviz-toolbar";
    root.appendChild(toolbar);

    const canvasWrap = document.createElement("div");
    canvasWrap.className = "tviz-canvas-wrap";
    const canvas = document.createElement("canvas");
    canvas.className = "tviz-canvas";
    canvasWrap.appendChild(canvas);

    const tooltip = document.createElement("div");
    tooltip.className = "tviz-tooltip";
    canvasWrap.appendChild(tooltip);

    const provDrawer = document.createElement("div");
    provDrawer.className = "tviz-prov-drawer";
    canvasWrap.appendChild(provDrawer);

    root.appendChild(canvasWrap);

    const footer = document.createElement("div");
    footer.className = "tviz-footer";
    footer.innerHTML = `
      <span>Hover any point/bar for exact shots, 1σ CI, stage breakdown &amp; CLI · Scroll to zoom, drag to pan</span>
      <span>commit <strong>${dataset.git_commit || "HEAD"}</strong></span>
    `;
    root.appendChild(footer);
    container.appendChild(root);

    let hitTargets = [];

    function notifyStateChange() {
      if (props && typeof props.onStateChange === "function") {
        props.onStateChange({
          view: state.mode,
          preset: state.preset || "",
          family: state.family || "",
          codes: state.activeCodes.slice(),
          decoders: state.activeDecoders.slice(),
          code: state.bbCode,
          norm: state.yNorm,
          x: state.xScale
        });
      }
    }

    function renderToolbar() {
      toolbar.innerHTML = "";

      const row1 = document.createElement("div");
      row1.className = "tviz-toolbar-row";

      if (state.lockSinglePlot) {
        const titleBadge = document.createElement("span");
        titleBadge.style.cssText =
          "font-family:'Space Mono',monospace; font-size:0.70rem; font-weight:700; padding:3px 9px; border-radius:5px; background:#eff6ff; color:#1d4ed8; border:1px solid #bfdbfe; display:inline-flex; align-items:center; gap:5px;";
        titleBadge.textContent = state.plotTitle;
        row1.appendChild(titleBadge);
      } else {
        const circuitsMap = dataset.circuits || {};
        const allCircuitTags = Object.keys(circuitsMap);
        const viewConfigs = getViewConfigs(dataset);
        const rsCfg = viewConfigs.round_sweep || {};
        const rsweepGroups = Array.isArray(rsCfg.groups) ? rsCfg.groups : [];
        const rsweepTags = rsweepGroups.reduce(
          (acc, g) => acc.concat((g.rounds || []).map((r) => r.tag).filter((t) => circuitsMap[t])),
          []
        );
        const ssCfg = getSizeScalingConfig(dataset, state.family, state.preset, state.activeCodes);
        const scaleTags = Array.isArray(ssCfg.tags)
          ? ssCfg.tags.filter((t) => circuitsMap[t])
          : [];
        const ssDecOrder = Array.isArray(ssCfg.decoders) ? ssCfg.decoders : SIZE_SCALING_DEC_ORDER;
        const rsDecOrder = Array.isArray(rsCfg.decoders) ? rsCfg.decoders : ROUND_SWEEP_DEC_ORDER;

        const modeLbl = document.createElement("span");
        modeLbl.className = "tviz-group-label";
        modeLbl.textContent = "Plot:";
        row1.appendChild(modeLbl);

        const modes = [
          { id: "tradeoff", label: "Speed-Accuracy Tradeoff" },
          { id: "cc_scaling", label: "CC Scaling (d=3..23)" },
          { id: "bb_psweep", label: "BB p-Sweep (1e-3..5e-3)" }
        ];
        if (rsweepTags.length > 0) {
          modes.push({ id: "round_sweep", label: rsCfg.tab_label || "Round Sweep" });
        }
        if (scaleTags.length > 0) {
          modes.push({ id: "size_scaling", label: ssCfg.tab_label || "Circuit Size Scaling" });
        }
        modes.push({ id: "stage_breakdown", label: "Stage Shot & CPU Breakdown" });

        modes.forEach((m) => {
          const btn = document.createElement("button");
          btn.className = "tviz-pill" + (state.mode === m.id ? " active" : "");
          btn.textContent = m.label;
          btn.onclick = () => {
            state.mode = m.id;
            state.zoom = 1.0;
            state.panX = 0;
            state.panY = 0;
            const grossTag = circuitsMap["bb_d12_gross_p0.004"] ? "bb_d12_gross_p0.004" : "bb_d12_gross";
            if (m.id === "size_scaling") {
              state.family = ssCfg.family || "";
              state.preset = ssCfg.preset_id || "";
              state.activeCodes = scaleTags.slice();
              state.activeDecoders = ssDecOrder.slice();
            } else if (m.id === "cc_scaling") {
              state.family = "cc";
              state.preset = "cc_scaling";
              state.activeCodes = [
                "cc_d3", "cc_d5", "cc_d7", "cc_d9", "cc_d11", "cc_d13",
                "cc_d15", "cc_d17", "cc_d19", "cc_d21", "cc_d23"
              ].filter((c) => circuitsMap[c]);
              state.activeDecoders = ["B", "G", "M", "R", "O", "E", "E*", "L"];
            } else if (m.id === "bb_psweep") {
              state.family = "bb";
              state.bbCode = state.bbCode || "bb_d6";
              state.activeCodes = [state.bbCode];
              state.activeDecoders = ["B", "G", "M", "R", "O", "E", "E*", "L"];
            } else if (m.id === "round_sweep") {
              state.family = rsCfg.family || "";
              state.preset = rsCfg.preset_id || "";
              state.activeCodes = rsweepTags.slice();
              state.activeDecoders = rsDecOrder.slice();
            } else if (m.id === "stage_breakdown") {
              state.family = "cc";
              state.preset = "cc_d5_7_9_11";
              if (state.activeCodes.every((c) => scaleTags.includes(c)) || !state.activeCodes.some((c) => c.startsWith("cc_d"))) {
                state.activeCodes = ["cc_d5", "cc_d7", "cc_d9", "cc_d11"].filter((c) => circuitsMap[c]);
              }
            } else if (m.id === "tradeoff") {
              state.family = "cc";
              state.preset = "color_codes";
              state.activeCodes = ["cc_d7", "cc_d9"].filter((c) => circuitsMap[c]);
              if (state.activeCodes.length === 0) {
                state.activeCodes = ["cc_d5", "cc_d7", "cc_d9"].filter((c) => circuitsMap[c]);
              }
              state.activeDecoders = ["B", "G", "M", "O", "E", "E*", "R", "T", "L"];
            }
            renderToolbar();
            draw();
            notifyStateChange();
          };
          row1.appendChild(btn);
        });
      }

      // Family-scoped quick-select buttons on Tradeoff and Round Sweep views
      if (state.mode === "tradeoff" || state.mode === "round_sweep") {
        const circuitsMap = dataset.circuits || {};
        const viewConfigs = getViewConfigs(dataset);
        const rsCfg = viewConfigs.round_sweep || {};
        const extraQuickGroups = Array.isArray(viewConfigs.quick_groups) ? viewConfigs.quick_groups : [];
        const hasAnyTradeoffRec = (c) =>
          DEC_ORDER.some((d) => {
            const r = byKey[`${c}__${d}`];
            return r && r.time_per_round > 0 && r.ler > 0;
          });
        const inferRowFamily = () => {
          if (state.mode === "round_sweep") return state.family || rsCfg.family || "";
          if (state.family && state.family !== "all") return state.family;
          const fams = Array.from(
            new Set(state.activeCodes.map((c) => circuitsMap[c] && circuitsMap[c].family).filter(Boolean))
          );
          return fams.length === 1 ? fams[0] : (fams[0] || "cc");
        };
        const activeFamily = inferRowFamily();
        const grossTag = circuitsMap["bb_d12_gross_p0.004"] ? "bb_d12_gross_p0.004" : "bb_d12_gross";

        const rawQuickGroups = [];
        if (state.mode === "round_sweep") {
          const rsQuick = Array.isArray(rsCfg.quick_groups)
            ? rsCfg.quick_groups
            : extraQuickGroups.filter(
                (qg) =>
                  qg &&
                  Array.isArray(qg.codes) &&
                  (qg.family === activeFamily ||
                    qg.codes.every((c) => circuitsMap[c] && circuitsMap[c].family === activeFamily))
              );
          rsQuick.forEach((qg) => {
            if (qg && Array.isArray(qg.codes)) {
              const present = qg.codes.filter((c) => circuitsMap[c]);
              if (present.length > 0) rawQuickGroups.push({ label: qg.label, codes: present });
            }
          });
        } else if (activeFamily === "cc") {
          [
            { label: "d=7, 9", codes: ["cc_d7", "cc_d9"] },
            { label: "d=5..9", codes: ["cc_d5", "cc_d7", "cc_d9"] },
            {
              label: "All CC (d=3..23)",
              codes: [
                "cc_d3", "cc_d5", "cc_d7", "cc_d9", "cc_d11", "cc_d13",
                "cc_d15", "cc_d17", "cc_d19", "cc_d21", "cc_d23"
              ]
            }
          ].forEach((qg) => {
            const present = qg.codes.filter((c) => circuitsMap[c] && hasAnyTradeoffRec(c));
            if (present.length > 0) rawQuickGroups.push({ label: qg.label, codes: present });
          });
        } else if (activeFamily === "bb") {
          const bbCand = [
            { label: "BB d=6 & Gross p=0.004", codes: ["bb_d6", grossTag] },
            { label: "Gross p=0.004", codes: [grossTag] }
          ];
          if (circuitsMap["bb_d12_gross"] && hasAnyTradeoffRec("bb_d12_gross")) {
            bbCand.push({ label: "BB d=6 & Gross p=0.001", codes: ["bb_d6", "bb_d12_gross"] });
          }
          bbCand.forEach((qg) => {
            if (qg.codes.every((c) => circuitsMap[c] && hasAnyTradeoffRec(c))) {
              rawQuickGroups.push({ label: qg.label, codes: qg.codes.slice() });
            }
          });
        } else if (activeFamily && activeFamily !== "mitten") {
          extraQuickGroups.forEach((qg) => {
            if (!qg || !Array.isArray(qg.codes)) return;
            const qFam = qg.family || (qg.codes[0] && circuitsMap[qg.codes[0]] && circuitsMap[qg.codes[0]].family) || "";
            if (qFam !== activeFamily) return;
            const present = qg.codes.filter((c) => circuitsMap[c] && hasAnyTradeoffRec(c));
            if (present.length > 0) rawQuickGroups.push({ label: qg.label, codes: present });
          });
        }

        if (rawQuickGroups.length > 0) {
          const qLbl = document.createElement("span");
          qLbl.className = "tviz-group-label";
          qLbl.style.marginLeft = "6px";
          qLbl.textContent = "Quick Select:";
          row1.appendChild(qLbl);

          rawQuickGroups.forEach((qg) => {
            const qb = document.createElement("button");
            const exactMatch =
              state.activeCodes.length === qg.codes.length &&
              qg.codes.every((c) => state.activeCodes.includes(c));
            qb.className = "tviz-pill quick-pill" + (exactMatch ? " active" : "");
            qb.textContent = qg.label;
            qb.onclick = () => {
              state.activeCodes = qg.codes.filter((c) => dataset.circuits[c]);
              state.zoom = 1.0;
              state.panX = 0;
              state.panY = 0;
              renderToolbar();
              draw();
              notifyStateChange();
            };
            row1.appendChild(qb);
          });
        }
      }

      const rightControls = document.createElement("div");
      rightControls.className = "tviz-toolbar-row";

      if (state.mode === "size_scaling" || state.mode === "tradeoff") {
        const basisGroup = getBasisGroupForFamily(dataset, state.family, state.activeCodes);
        if (basisGroup && Array.isArray(basisGroup.bases) && basisGroup.bases.length >= 2) {
          const bLbl = document.createElement("span");
          bLbl.className = "tviz-group-label";
          bLbl.textContent = "Basis:";
          rightControls.appendChild(bLbl);

          const circuitsMap = dataset.circuits || {};
          const curFam = state.family || (state.activeCodes[0] && circuitsMap[state.activeCodes[0]] && circuitsMap[state.activeCodes[0]].family) || "";
          basisGroup.bases.forEach((bEntry) => {
            const bBtn = document.createElement("button");
            const isActive = bEntry.family === curFam;
            bBtn.className = "tviz-pill" + (isActive ? " active" : "");
            bBtn.textContent = bEntry.label || bEntry.basis;
            bBtn.title = `Switch to ${bEntry.label || bEntry.basis} circuits`;
            bBtn.onclick = () => {
              if (bEntry.family === state.family) return;
              state.family = bEntry.family;
              if (state.mode === "tradeoff") {
                state.preset = bEntry.tradeoff_preset || bEntry.preset;
                state.activeCodes = (bEntry.tradeoff_codes || bEntry.codes || []).filter((c) => circuitsMap[c]);
                state.activeDecoders = (bEntry.tradeoff_decoders || bEntry.decoders || []).slice();
              } else {
                state.preset = bEntry.preset;
                state.activeCodes = (bEntry.codes || []).filter((c) => circuitsMap[c]);
                state.activeDecoders = (bEntry.decoders || []).slice();
              }
              state.zoom = 1.0;
              state.panX = 0;
              state.panY = 0;
              renderToolbar();
              draw();
              notifyStateChange();
            };
            rightControls.appendChild(bBtn);
          });
        }
      }

      if (state.mode === "tradeoff") {
        const xBtn = document.createElement("button");
        xBtn.className = "tviz-pill";
        xBtn.textContent = state.xScale === "log" ? "X: Log" : "X: Linear";
        xBtn.title = "Toggle X-Axis between Log and Linear scale";
        xBtn.onclick = () => {
          state.xScale = state.xScale === "log" ? "linear" : "log";
          state.zoom = 1.0;
          state.panX = 0;
          renderToolbar();
          draw();
          notifyStateChange();
        };
        rightControls.appendChild(xBtn);
      }

      if (
        state.mode === "tradeoff" ||
        state.mode === "size_scaling" ||
        state.mode === "cc_scaling" ||
        state.mode === "bb_psweep" ||
        state.mode === "round_sweep"
      ) {
        const yBtn = document.createElement("button");
        yBtn.className = "tviz-pill" + (state.yNorm === "per_logical" ? " active" : "");
        yBtn.textContent = state.yNorm === "per_logical" ? "Y: Per-Logical LER (÷k)" : "Y: Block LER/Rnd";
        yBtn.title = "Switch Y-axis between Per-Round Block LER and Per-Logical LER (normalized by k)";
        yBtn.onclick = () => {
          state.yNorm = state.yNorm === "per_logical" ? "block" : "per_logical";
          renderToolbar();
          draw();
          notifyStateChange();
        };
        rightControls.appendChild(yBtn);
      }

      if (state.zoom !== 1.0 || state.panX !== 0 || state.panY !== 0) {
        const rstBtn = document.createElement("button");
        rstBtn.className = "tviz-pill";
        rstBtn.textContent = "↺ Reset Zoom";
        rstBtn.onclick = () => {
          state.zoom = 1.0;
          state.panX = 0;
          state.panY = 0;
          renderToolbar();
          draw();
        };
        rightControls.appendChild(rstBtn);
      }

      const provBtn = document.createElement("button");
      provBtn.className = "tviz-pill prov-btn" + (state.showProvenance ? " active" : "");
      provBtn.textContent = "</> Provenance";
      provBtn.onclick = () => {
        state.showProvenance = !state.showProvenance;
        updateProvenanceDrawer();
        renderToolbar();
      };
      rightControls.appendChild(provBtn);

      toolbar.appendChild(row1);
      toolbar.appendChild(rightControls);

      // Row 2: Code Toggles & Decoder Toggles
      const row2 = document.createElement("div");
      row2.className = "tviz-toolbar-row";
      row2.style.width = "100%";
      row2.style.justifyContent = "space-between";
      row2.style.paddingTop = "3px";
      row2.style.borderTop = "1px dashed #e2e8f0";

      const codeGroup = document.createElement("div");
      codeGroup.className = "tviz-toolbar-row";

      const circuitsMap = dataset.circuits || {};
      const allCircuitTags = Object.keys(circuitsMap);
      const viewConfigs = getViewConfigs(dataset);
      const rsCfg = viewConfigs.round_sweep || {};
      const ssCfg = getSizeScalingConfig(dataset, state.family, state.preset, state.activeCodes);
      const extraTradeoffTags = allCircuitTags.filter(
        (t) => circuitsMap[t] && circuitsMap[t].is_public === false && circuitsMap[t].iter === undefined
      );
      const scaleAllTags = Array.isArray(ssCfg.tags)
        ? ssCfg.tags.filter((t) => circuitsMap[t])
        : allCircuitTags.filter((t) => circuitsMap[t] && circuitsMap[t].is_public === false && circuitsMap[t].iter !== undefined);
      const allScaleTagsAnyFamily = getAllSizeScalingTags(dataset);
      const rsweepTagList = Array.isArray(rsCfg.tags)
        ? rsCfg.tags.filter((t) => circuitsMap[t])
        : Array.isArray(rsCfg.groups)
        ? rsCfg.groups.reduce(
            (acc, g) => acc.concat((g.rounds || []).map((r) => r.tag).filter((t) => circuitsMap[t])),
            []
          )
        : [];
      const hasAnyTradeoffRec = (c) =>
        DEC_ORDER.some((d) => {
          const r = byKey[`${c}__${d}`];
          return r && !r.timing_only && !r.projected && r.time_per_round > 0 && r.ler > 0;
        });
      const hasStageTelemetry = (c) =>
        Boolean((byKey[`${c}__E*`] && byKey[`${c}__E*`].telemetry_ok) || (byKey[`${c}__E`] && byKey[`${c}__E`].telemetry_ok));
      const dedupeList = (arr) => Array.from(new Set(arr));
      const activeFamily =
        state.family ||
        (state.activeCodes[0] && circuitsMap[state.activeCodes[0]] && circuitsMap[state.activeCodes[0]].family) ||
        "cc";

      let candidateCodes = [];
      if (state.mode === "tradeoff") {
        if (activeFamily === "cc") {
          candidateCodes = [
            "cc_d3", "cc_d5", "cc_d7", "cc_d9", "cc_d11", "cc_d13",
            "cc_d15", "cc_d17", "cc_d19", "cc_d21", "cc_d23"
          ].filter((c) => circuitsMap[c] && hasAnyTradeoffRec(c));
        } else if (activeFamily === "bb") {
          candidateCodes = dedupeList(
            ["bb_d6", "bb_d12_gross", "bb_d12_gross_p0.004"].concat(
              allCircuitTags.filter((t) => circuitsMap[t] && circuitsMap[t].family === "bb")
            )
          ).filter((c) => circuitsMap[c] && hasAnyTradeoffRec(c));
        } else if (activeFamily === "mitten") {
          candidateCodes = allCircuitTags.filter(
            (t) => circuitsMap[t] && circuitsMap[t].family === "mitten" && hasAnyTradeoffRec(t)
          );
        } else {
          const orderedSrc =
            rsCfg.family === activeFamily && rsweepTagList.length > 0
              ? rsweepTagList
              : ssCfg.family === activeFamily && scaleAllTags.length > 0
              ? scaleAllTags
              : [];
          candidateCodes = dedupeList(orderedSrc.concat(allCircuitTags)).filter(
            (t) => circuitsMap[t] && circuitsMap[t].family === activeFamily && hasAnyTradeoffRec(t)
          );
        }
      } else if (state.mode === "bb_psweep") {
        candidateCodes = ["bb_d6", "bb_d12_gross"].filter((c) => circuitsMap[c]);
      } else if (state.mode === "cc_scaling") {
        candidateCodes = [
          "cc_d3", "cc_d5", "cc_d7", "cc_d9", "cc_d11", "cc_d13",
          "cc_d15", "cc_d17", "cc_d19", "cc_d21", "cc_d23"
        ].filter((c) => circuitsMap[c]);
      } else if (state.mode === "size_scaling") {
        candidateCodes = scaleAllTags;
      } else if (state.mode === "round_sweep") {
        candidateCodes = dedupeList(rsweepTagList);
      } else if (state.mode === "stage_breakdown") {
        if (activeFamily === "cc" || state.preset === "cc_d5_7_9_11") {
          candidateCodes = [
            "cc_d5", "cc_d7", "cc_d9", "cc_d11", "cc_d13",
            "cc_d15", "cc_d17", "cc_d19", "cc_d21", "cc_d23"
          ].filter((c) => circuitsMap[c] && hasStageTelemetry(c));
        } else {
          candidateCodes = dedupeList(
            [
              "cc_d5", "cc_d7", "cc_d9", "cc_d11", "cc_d13", "cc_d15",
              "cc_d17", "cc_d19", "cc_d21", "cc_d23", "bb_d6", "bb_d12_gross",
              "bb_d12_gross_p0.004", "mitten_d10"
            ].concat(allScaleTagsAnyFamily, extraTradeoffTags)
          ).filter((c) => circuitsMap[c] && hasStageTelemetry(c));
        }
      }

      const markerSymbol = (m) => {
        if (m === "^") return "▲";
        if (m === "v") return "▼";
        if (m === "<") return "◀";
        if (m === ">") return "▶";
        if (m === "s") return "■";
        if (m === "h") return "⬢";
        if (m === "D" || m === "d") return "◆";
        if (m === "*") return "★";
        if (m === "p") return "⬟";
        return "●";
      };

      const codeLbl = document.createElement("span");
      codeLbl.className = "tviz-group-label";
      codeLbl.textContent =
        state.mode === "cc_scaling"
          ? "Distances:"
          : state.mode === "bb_psweep"
          ? "BB Code:"
          : state.mode === "size_scaling"
          ? "Sizes:"
          : "Circuits:";
      codeGroup.appendChild(codeLbl);

      candidateCodes.forEach((cTag) => {
        const cm = dataset.circuits[cTag];
        if (!cm) return;
        let shortName =
          cm.short_label ||
          cTag
            .replace("cc_d", "CC d=")
            .replace("bb_d6", "BB d=6")
            .replace("bb_d12_gross_p0.004", "Gross [[144,12,12]], p=0.004")
            .replace("bb_d12_gross", "BB d=12 (Gross)")
            .replace("mitten_d10", "Mitten d=10");
        if (
          cm.is_public === false &&
          cm.r &&
          (state.mode === "round_sweep" ||
            candidateCodes.some((c) => circuitsMap[c] && circuitsMap[c].r && circuitsMap[c].r !== cm.r)) &&
          !/\br=/.test(shortName)
        ) {
          shortName += ` r=${cm.r}`;
        }

        const pill = document.createElement("button");
        const isActive =
          state.mode === "bb_psweep" ? state.bbCode === cTag : state.activeCodes.includes(cTag);
        pill.className = "tviz-pill" + (isActive ? " active" : "");
        const sym = document.createElement("span");
        sym.style.color = isActive
          ? "#ffffff"
          : cm.fill_color === "#f5c242"
          ? "#d99b00"
          : cm.fill_color || "#1967d2";
        sym.textContent = markerSymbol(cm.marker);
        pill.appendChild(sym);
        const lbl = document.createElement("span");
        lbl.textContent = shortName;
        pill.appendChild(lbl);
        pill.onclick = () => {
          if (state.mode === "bb_psweep") {
            state.bbCode = cTag;
            state.activeCodes = [cTag];
          } else if (isActive && state.activeCodes.length > 1) {
            state.activeCodes = state.activeCodes.filter((x) => x !== cTag);
          } else if (!isActive) {
            const nextSet = new Set(state.activeCodes);
            nextSet.add(cTag);
            const ordered = candidateCodes.filter((x) => nextSet.has(x));
            state.activeCodes = ordered.length > 0 ? ordered : Array.from(nextSet);
          }
          renderToolbar();
          draw();
          notifyStateChange();
        };
        codeGroup.appendChild(pill);
      });
      row2.appendChild(codeGroup);

      if (state.mode === "stage_breakdown") {
        const hasOPlusStage = state.activeCodes.some((t) => byKey[`${t}__E*`] && byKey[`${t}__E*`].telemetry_ok);
        if (hasOPlusStage) {
          const decGroup = document.createElement("div");
          decGroup.className = "tviz-toolbar-row";
          const decLbl = document.createElement("span");
          decLbl.className = "tviz-group-label";
          decLbl.textContent = "Decoder:";
          decGroup.appendChild(decLbl);
          [
            { id: "E*", label: "[E*] BP-EOSD*" },
            { id: "E", label: "[E] BP-EOSD" }
          ].forEach((dOpt) => {
            const dm = dataset.decoders[dOpt.id];
            const isAct = (state.stageDecoder || "E") === dOpt.id;
            const pill = document.createElement("button");
            pill.className = "tviz-pill dec-pill" + (isAct ? " active" : "");
            if (dm) {
              const dot = document.createElement("span");
              dot.className = "tviz-dot";
              dot.style.borderColor = dm.ring_color;
              dot.style.background = isAct ? dm.ring_color : "transparent";
              pill.appendChild(dot);
            }
            const txt = document.createElement("span");
            txt.textContent = dOpt.label;
            pill.appendChild(txt);
            pill.onclick = () => {
              state.stageDecoder = dOpt.id;
              renderToolbar();
              draw();
              notifyStateChange();
            };
            decGroup.appendChild(pill);
          });
          row2.appendChild(decGroup);
        }
      } else {
        const decGroup = document.createElement("div");
        decGroup.className = "tviz-toolbar-row";
        const decLbl = document.createElement("span");
        decLbl.className = "tviz-group-label";
        decLbl.textContent = "Decoders:";
        decGroup.appendChild(decLbl);

        const ssDecOrder = Array.isArray(ssCfg.decoders) ? ssCfg.decoders : SIZE_SCALING_DEC_ORDER;
        const rsDecOrder = Array.isArray(rsCfg.decoders) ? rsCfg.decoders : ROUND_SWEEP_DEC_ORDER;
        const decList =
          state.mode === "size_scaling"
            ? ssDecOrder
            : state.mode === "round_sweep"
            ? rsDecOrder
            : state.mode === "cc_scaling" || state.mode === "bb_psweep"
            ? SCALING_DEC_ORDER
            : DEC_ORDER;
        decList.forEach((dId) => {
          const dm = dataset.decoders[dId];
          if (!dm) return;
          const isAct = state.activeDecoders.includes(dId);
          const pill = document.createElement("button");
          pill.className = "tviz-pill dec-pill" + (isAct ? " active" : "");
          const dot = document.createElement("span");
          dot.className = "tviz-dot";
          dot.style.borderColor = dm.ring_color;
          dot.style.background = isAct ? dm.ring_color : "transparent";
          pill.appendChild(dot);
          const dynLbl = ssCfg.decoder_labels && ssCfg.decoder_labels[dId];
          const txt = document.createElement("span");
          txt.textContent =
            (dynLbl && dynLbl.short) ||
            (dId === "B"
              ? "[B] Base"
              : dId === "G"
              ? "[G] Gari Tesseract"
              : dId === "M"
              ? "[M] MP-Tess"
              : dId === "O"
              ? "[O] MP-BP-OSD"
              : dId === "E"
              ? "[E] BP-EOSD"
              : dId === "E*"
              ? "[E*] BP-EOSD*"
              : dId === "R"
              ? "[R] Relay"
              : dId === "T"
              ? "[T] Telescoping"
              : dId === "L"
              ? "[L] LDPC BP-OSD"
              : dId === "H"
              ? dm.short_label || "Ref Decoder"
              : "AQ Baseline");
          pill.appendChild(txt);
          pill.onclick = () => {
            if (isAct && state.activeDecoders.length > 1) {
              state.activeDecoders = state.activeDecoders.filter((x) => x !== dId);
            } else if (!isAct) {
              state.activeDecoders.push(dId);
            }
            renderToolbar();
            draw();
            notifyStateChange();
          };
          decGroup.appendChild(pill);
        });
        row2.appendChild(decGroup);
      }

      toolbar.appendChild(row2);
    }

    function getPsweepRecordsForCode(codeTag) {
      const list = [];
      const seen = new Set();
      const rawPs = Array.isArray(dataset.psweep_records) ? dataset.psweep_records : [];
      rawPs.forEach((r) => {
        const bTag = r.base_tag || (String(r.tag || "").startsWith("bb_d12") || String(r.tag || "").includes("gross") ? "bb_d12_gross" : "bb_d6");
        const pVal = Number(r.p || 0.001);
        if (bTag === codeTag && pVal >= 0.00095) {
          const k = `${bTag}__${pVal}__${r.decoder_id}`;
          if (!seen.has(k)) {
            seen.add(k);
            list.push(r);
          }
        }
      });
      dataset.records.forEach((r) => {
        const bTag = r.base_tag || (String(r.tag || "").startsWith(codeTag) ? codeTag : r.tag);
        const pVal = Number(r.p || 0.001);
        if (bTag === codeTag && pVal >= 0.00095) {
          const k = `${bTag}__${pVal}__${r.decoder_id}`;
          if (!seen.has(k)) {
            seen.add(k);
            list.push(Object.assign({}, r, { p: pVal, base_tag: codeTag }));
          }
        }
      });
      return list;
    }

    function updateProvenanceDrawer() {
      if (!state.showProvenance) {
        provDrawer.classList.remove("open");
        return;
      }
      provDrawer.classList.add("open");
      const activeRecs = [];
      if (state.mode === "bb_psweep") {
        const codeTag = state.bbCode || state.activeCodes[0] || "bb_d6";
        getPsweepRecordsForCode(codeTag).forEach((r) => {
          if (state.activeDecoders.includes(r.decoder_id)) {
            activeRecs.push(r);
          }
        });
      } else {
        state.activeCodes.forEach((cTag) => {
          const decs = state.mode === "stage_breakdown" ? [state.stageDecoder || "E"] : state.activeDecoders;
          decs.forEach((dId) => {
            const r = byKey[`${cTag}__${dId}`];
            if (r) activeRecs.push(r);
          });
        });
      }
      const sources = Array.from(new Set(activeRecs.map((r) => r.json_source)));
      const cmds = activeRecs.slice(0, 6).map((r) => `# ${r.tag} (${r.decoder_short}):\n${r.command_line}`);
      provDrawer.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
          <strong style="color:#4ade80;font-size:0.76rem;">&lt;/&gt; DATA &amp; FIGURE PROVENANCE (commit ${dataset.git_commit})</strong>
          <div style="display:flex;gap:6px;">
            <button id="tvizCopyCliBtn" style="background:#1e293b;color:#38bdf8;border:1px solid #38bdf8;border-radius:4px;padding:2px 8px;cursor:pointer;font-size:0.65rem;">Copy CLI Commands</button>
            <button id="tvizCloseProvBtn" style="background:#334155;color:#ffffff;border:none;border-radius:4px;padding:2px 7px;cursor:pointer;font-size:0.65rem;">✕</button>
          </div>
        </div>
        <div style="color:#94a3b8;margin-bottom:4px;">Source JSON(s): <span style="color:#f8fafc;">${sources.join(", ") || "benchmarking/data/*.json"}</span></div>
        <div style="color:#94a3b8;margin-bottom:6px;">Static Exporter: <span style="color:#fde047;">python3 benchmarking/viz/export_static.py</span></div>
        <pre style="white-space:pre-wrap;word-break:break-all;background:#090d16;padding:8px;border-radius:5px;border:1px solid #1e293b;color:#a7f3d0;margin:0;">${cmds.join("\n\n")}</pre>
      `;
      const closeBtn = provDrawer.querySelector("#tvizCloseProvBtn");
      if (closeBtn) {
        closeBtn.onclick = () => {
          state.showProvenance = false;
          updateProvenanceDrawer();
          renderToolbar();
        };
      }
      const copyBtn = provDrawer.querySelector("#tvizCopyCliBtn");
      if (copyBtn) {
        copyBtn.onclick = () => {
          if (navigator.clipboard) {
            navigator.clipboard.writeText(cmds.join("\n\n"));
            copyBtn.textContent = "✓ Copied!";
            setTimeout(() => {
              copyBtn.textContent = "Copy CLI Commands";
            }, 1500);
          }
        };
      }
    }

    function drawMarkerShape(ctx, shape, x, y, r) {
      ctx.beginPath();
      if (shape === "^") {
        ctx.moveTo(x, y - r * 1.15);
        ctx.lineTo(x + r * 1.08, y + r * 0.9);
        ctx.lineTo(x - r * 1.08, y + r * 0.9);
        ctx.closePath();
      } else if (shape === "v") {
        ctx.moveTo(x, y + r * 1.15);
        ctx.lineTo(x + r * 1.08, y - r * 0.9);
        ctx.lineTo(x - r * 1.08, y - r * 0.9);
        ctx.closePath();
      } else if (shape === "<") {
        ctx.moveTo(x - r * 1.15, y);
        ctx.lineTo(x + r * 0.9, y - r * 1.08);
        ctx.lineTo(x + r * 0.9, y + r * 1.08);
        ctx.closePath();
      } else if (shape === ">") {
        ctx.moveTo(x + r * 1.15, y);
        ctx.lineTo(x - r * 0.9, y - r * 1.08);
        ctx.lineTo(x - r * 0.9, y + r * 1.08);
        ctx.closePath();
      } else if (shape === "s") {
        ctx.rect(x - r * 0.88, y - r * 0.88, r * 1.76, r * 1.76);
      } else if (shape === "D" || shape === "d") {
        const rx = shape === "d" ? r * 0.85 : r * 1.15;
        ctx.moveTo(x, y - r * 1.15);
        ctx.lineTo(x + rx, y);
        ctx.lineTo(x, y + r * 1.15);
        ctx.lineTo(x - rx, y);
        ctx.closePath();
      } else if (shape === "*") {
        const spikes = 5;
        const outer = r * 1.22;
        const inner = r * 0.52;
        for (let i = 0; i < spikes * 2; i++) {
          const rad = i % 2 === 0 ? outer : inner;
          const angle = (i * Math.PI) / spikes - Math.PI / 2;
          const px = x + Math.cos(angle) * rad;
          const py = y + Math.sin(angle) * rad;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.closePath();
      } else if (shape === "P") {
        const arm = r * 1.05;
        const t = r * 0.36;
        ctx.moveTo(x - t, y - arm);
        ctx.lineTo(x + t, y - arm);
        ctx.lineTo(x + t, y - t);
        ctx.lineTo(x + arm, y - t);
        ctx.lineTo(x + arm, y + t);
        ctx.lineTo(x + t, y + t);
        ctx.lineTo(x + t, y + arm);
        ctx.lineTo(x - t, y + arm);
        ctx.lineTo(x - t, y + t);
        ctx.lineTo(x - arm, y + t);
        ctx.lineTo(x - arm, y - t);
        ctx.lineTo(x - t, y - t);
        ctx.closePath();
      } else if (shape === "p" || shape === "h") {
        const sides = shape === "h" ? 6 : 5;
        for (let i = 0; i < sides; i++) {
          const angle = (i * 2 * Math.PI) / sides - Math.PI / 2;
          const px = x + Math.cos(angle) * r * 1.1;
          const py = y + Math.sin(angle) * r * 1.1;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.closePath();
      } else {
        ctx.arc(x, y, r, 0, Math.PI * 2);
      }
    }

    function drawArrowhead(ctx, x0, y0, x1, y1, color, lw, bend) {
      const dx = x1 - x0;
      const dy = y1 - y0;
      const len = Math.hypot(dx, dy);
      if (len < 22) return;
      const ux = dx / len;
      const uy = dy / len;
      const tipX = x1 - ux * 11;
      const tipY = y1 - uy * 11;
      const startX = x0 + ux * 11;
      const startY = y0 + uy * 11;
      const b = bend || 0;
      // Control point offset perpendicular to the segment; b > 0 bends toward (dy, -dx).
      const cx = (startX + tipX) / 2 + b * dy;
      const cy = (startY + tipY) / 2 - b * dx;

      ctx.save();
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = lw;
      ctx.beginPath();
      ctx.moveTo(startX, startY);
      if (b !== 0) {
        ctx.quadraticCurveTo(cx, cy, tipX, tipY);
      } else {
        ctx.lineTo(tipX, tipY);
      }
      ctx.stroke();

      const headLen = 7.5;
      const angle = b !== 0 ? Math.atan2(tipY - cy, tipX - cx) : Math.atan2(dy, dx);
      ctx.beginPath();
      ctx.moveTo(tipX, tipY);
      ctx.lineTo(tipX - headLen * Math.cos(angle - Math.PI / 6), tipY - headLen * Math.sin(angle - Math.PI / 6));
      ctx.lineTo(tipX - headLen * Math.cos(angle + Math.PI / 6), tipY - headLen * Math.sin(angle + Math.PI / 6));
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    function drawTradeoff(ctx, W, H) {
      const padL = 68;
      const padR = 24;
      const padT = 36;
      const padB = 46;
      const plotW = Math.max(100, W - padL - padR);
      const plotH = Math.max(100, H - padT - padB);

      const isLogical = state.yNorm === "per_logical";
      const yKey = isLogical ? "ler_per_logical" : "ler";
      const yLoKey = isLogical ? "ler_per_logical_lo" : "ler_lo";
      const yHiKey = isLogical ? "ler_per_logical_hi" : "ler_hi";
      const circuitsMap = dataset.circuits || {};
      const allowZeroErrUb =
        state.activeCodes.length === 1 ||
        state.activeCodes.every((c) => circuitsMap[c] && circuitsMap[c].allow_zero_err_ub === true);
      const shouldOmitTradeoffPoint = (cTag, r) => {
        if (!r || r.timing_only || r.projected || !(r.time_per_round > 0) || !(r[yKey] > 0)) return true;
        if (!allowZeroErrUb && isZeroErrRec(r)) return true;
        return false;
      };
      const pts = [];
      state.activeCodes.forEach((cTag) => {
        state.activeDecoders.forEach((dId) => {
          const r = byKey[`${cTag}__${dId}`];
          if (!shouldOmitTradeoffPoint(cTag, r)) {
            pts.push(r);
          }
        });
      });

      if (pts.length === 0) return;

      let minX = Math.min(...pts.map((p) => p.time_per_round));
      let maxX = Math.max(...pts.map((p) => p.time_per_round));
      let minY = Math.min(...pts.map((p) => (isZeroErrRec(p) ? p[yKey] : (p[yLoKey] > 0 ? p[yLoKey] : p[yKey] * 0.35))));
      let maxY = Math.max(...pts.map((p) => (isZeroErrRec(p) ? p[yKey] : (p[yHiKey] > 0 ? p[yHiKey] : p[yKey] * 1.8))));

      minX *= 0.45;
      maxX *= 2.4;
      minY *= 0.45;
      maxY *= 2.5;

      function mapX(val) {
        let t;
        if (state.xScale === "log") {
          t = (Math.log10(val) - Math.log10(minX)) / (Math.log10(maxX) - Math.log10(minX));
        } else {
          t = (val - 0) / (maxX - 0);
        }
        const centered = (t - 0.5) * state.zoom + 0.5;
        return padL + centered * plotW + state.panX;
      }

      function mapY(val) {
        const t = (Math.log10(val) - Math.log10(minY)) / (Math.log10(maxY) - Math.log10(minY));
        const centered = (t - 0.5) * state.zoom + 0.5;
        return padT + plotH - centered * plotH + state.panY;
      }

      // Title & Plot Description
      ctx.fillStyle = "#202124";
      ctx.font = "600 12.2px 'Google Sans', 'DM Sans', sans-serif";
      const chainLabel = ["B", "G", "M", "O", "E", "E*"]
        .filter((d) => state.activeDecoders.includes(d))
        .map((d) => `[${d}]`)
        .join(" -> ");
      const extActive = ["R", "T", "L"].filter((d) => state.activeDecoders.includes(d)).map((d) => `[${d}]`);
      const extSuffix = extActive.length > 0 ? ` · Standalone: ${extActive.join(", ")}` : "";
      const titleStr =
        state.yNorm === "per_logical"
          ? `Per-Round Per-Logical LER (÷k) vs. Decode CPU Time per Round (Arrows: ${chainLabel}${extSuffix})`
          : `Logical Error Rate per Round vs. Decode CPU Time per Round (Arrows: ${chainLabel}${extSuffix})`;
      ctx.fillText(titleStr, padL, 22);

      // Clip plot area
      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, padT, plotW, plotH);
      ctx.clip();

      // Grid lines
      ctx.strokeStyle = "#ebecef";
      ctx.lineWidth = 1;
      for (let e = -7; e <= 2; e++) {
        const gx = mapX(Math.pow(10, e));
        if (gx >= padL && gx <= padL + plotW) {
          ctx.beginPath();
          ctx.moveTo(gx, padT);
          ctx.lineTo(gx, padT + plotH);
          ctx.stroke();
        }
        const gy = mapY(Math.pow(10, e));
        if (gy >= padT && gy <= padT + plotH) {
          ctx.beginPath();
          ctx.moveTo(padL, gy);
          ctx.lineTo(padL + plotW, gy);
          ctx.stroke();
        }
      }
      const hasSatTradeoff = pts.some((p) => !isZeroErrRec(p) && Number(p.p_shot || 0) >= 0.5);
      if (hasSatTradeoff) {
        const ySat = mapY(0.5);
        if (ySat >= padT && ySat <= padT + plotH) {
          ctx.save();
          ctx.strokeStyle = "#94a3b8";
          ctx.lineWidth = 1.1;
          ctx.setLineDash([5, 4]);
          ctx.beginPath();
          ctx.moveTo(padL, ySat);
          ctx.lineTo(padL + plotW, ySat);
          ctx.stroke();
          ctx.restore();
        }
      }

      // Pixel positions of every drawn point, used to bend arrows away from markers they would cross.
      const allPtPos = [];
      state.activeCodes.forEach((cTag) => {
        state.activeDecoders.forEach((dId) => {
          const r = byKey[`${cTag}__${dId}`];
          if (shouldOmitTradeoffPoint(cTag, r)) return;
          allPtPos.push({ cTag, dId, x: mapX(r.time_per_round), y: mapY(r[yKey]) });
        });
      });

      // Draw arrows ONLY along our decoders [B] -> [G] -> [M] -> [O] -> [E] -> [E*] (never [R], [T], or [L])
      state.activeCodes.forEach((cTag) => {
        const chainIds = ["B", "G", "M", "O", "E", "E*"].filter((d) => {
          if (!state.activeDecoders.includes(d)) return false;
          const rec = byKey[`${cTag}__${d}`];
          return !shouldOmitTradeoffPoint(cTag, rec);
        });
        const chainColors = { B: "#202124", G: "#1967D2", M: "#0284C7", O: "#008080", E: "#008080", "E*": "#D97706" };
        for (let i = 0; i < chainIds.length - 1; i++) {
          const r0 = byKey[`${cTag}__${chainIds[i]}`];
          const r1 = byKey[`${cTag}__${chainIds[i + 1]}`];
          if (r0 && r1) {
            const x0 = mapX(r0.time_per_round);
            const y0 = mapY(r0[yKey]);
            const x1 = mapX(r1.time_per_round);
            const y1 = mapY(r1[yKey]);
            const sx = x1 - x0;
            const sy = y1 - y0;
            const obstacles = allPtPos.filter(
              (o) => !(o.cTag === cTag && (o.dId === chainIds[i] || o.dId === chainIds[i + 1]))
            );
            // Minimum distance from the (possibly bent) arrow path to any other marker.
            const clearance = (b) => {
              const cxp = (x0 + x1) / 2 + b * sy;
              const cyp = (y0 + y1) / 2 - b * sx;
              let best = Infinity;
              for (let k = 0; k <= 20; k++) {
                const t = 0.12 + (0.76 * k) / 20;
                const px = (1 - t) * (1 - t) * x0 + 2 * (1 - t) * t * cxp + t * t * x1;
                const py = (1 - t) * (1 - t) * y0 + 2 * (1 - t) * t * cyp + t * t * y1;
                obstacles.forEach((o) => {
                  best = Math.min(best, Math.hypot(o.x - px, o.y - py));
                });
              }
              return best;
            };
            let bend = 0;
            if (obstacles.length > 0 && clearance(0) < 22) {
              let bestScore = -1;
              [0, -0.2, 0.2, -0.35, 0.35, -0.5, 0.5].forEach((b) => {
                const c = clearance(b);
                if (c > bestScore + 0.5) {
                  bestScore = c;
                  bend = b;
                }
              });
            }
            drawArrowhead(ctx, x0, y0, x1, y1, chainColors[chainIds[i]] || "#5f6368", 1.9, bend);
          }
        }

        // Draw points (including standalone [R] and [T])
        state.activeDecoders.forEach((dId) => {
          const r = byKey[`${cTag}__${dId}`];
          if (shouldOmitTradeoffPoint(cTag, r)) return;
          const cx = mapX(r.time_per_round);
          const cy = mapY(r[yKey]);
          const ubPoint = isZeroErrRec(r);
          const lowStat = isLowStatRec(r);

          if (ubPoint) {
            // Zero-error upper bound: down-pointing caret/triangle at 95% UB, no bar.
            ctx.strokeStyle = r.ring_color;
            ctx.lineWidth = 2.4;
            drawMarkerShape(ctx, "v", cx, cy, 8.8);
            ctx.stroke();

            ctx.fillStyle = r.fill_color;
            ctx.strokeStyle = "#202124";
            ctx.lineWidth = 1.0;
            drawMarkerShape(ctx, "v", cx, cy, 5.8);
            ctx.fill();
            ctx.stroke();
          } else {
            const rawLo = r[yLoKey] > 0 ? r[yLoKey] : Math.max(0, r[yKey] - r.ler_err_minus);
            const rawHi = r[yHiKey] > 0 ? r[yHiKey] : r[yKey] + r.ler_err_plus;
            const clampBottom =
              (getErrCount(r) <= 6 && r.num_shots >= 5000 && r[yKey] <= minY * 25.0) ||
              rawLo <= minY;
            const yLo = mapY(clampBottom ? minY : Math.max(minY, rawLo));
            const yHi = mapY(rawHi);

            ctx.save();
            ctx.strokeStyle = r.fill_color === "#f5c242" ? "#d99b00" : r.fill_color;
            ctx.lineWidth = 1.4;
            ctx.beginPath();
            ctx.moveTo(cx, yHi);
            ctx.lineTo(cx, yLo);
            ctx.stroke();
            ctx.restore();

            // Outer decoder ring
            ctx.strokeStyle = r.ring_color;
            ctx.lineWidth = 2.6;
            drawMarkerShape(ctx, r.marker, cx, cy, 8.8);
            ctx.stroke();

            // Inner code marker (hollow for 1-4 errors, filled for >=5 errors)
            ctx.fillStyle = lowStat ? "#ffffff" : r.fill_color;
            ctx.strokeStyle = "#202124";
            ctx.lineWidth = lowStat ? 1.5 : 1.0;
            drawMarkerShape(ctx, r.marker, cx, cy, 5.6);
            ctx.fill();
            ctx.stroke();
            if (Number(r.p_shot || 0) >= 0.5) {
              ctx.save();
              ctx.strokeStyle = "#111111";
              ctx.lineWidth = 1.7;
              ctx.beginPath();
              ctx.moveTo(cx - 3.5, cy - 3.5);
              ctx.lineTo(cx + 3.5, cy + 3.5);
              ctx.moveTo(cx + 3.5, cy - 3.5);
              ctx.lineTo(cx - 3.5, cy + 3.5);
              ctx.stroke();
              ctx.restore();
            }
          }

          // Badge letter (offset [O], [R], [T], [L] to the left; [E*] below-right to separate from [E])
          const isExt = dId === "O" || dId === "R" || dId === "T" || dId === "L";
          const bx = cx + (isExt ? -10 : 10);
          const by = cy + (dId === "T" || dId === "L" || dId === "E*" ? 10 : -10);
          const badgeR = dId.length > 1 ? 8.2 : 7.2;
          ctx.fillStyle = r.ring_color;
          ctx.beginPath();
          ctx.arc(bx, by, badgeR, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.1;
          ctx.stroke();
          ctx.fillStyle = "#ffffff";
          ctx.font = `${dId.length > 1 ? "700 7.4px" : "700 8.5px"} 'Google Sans', sans-serif`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(dId, bx, by + 0.5);

          hitTargets.push({
            x: cx,
            y: cy,
            r: 13,
            record: r
          });
        });
      });

      ctx.restore();

      // Axes frame & ticks
      ctx.strokeStyle = "#202124";
      ctx.lineWidth = 1.25;
      ctx.strokeRect(padL, padT, plotW, plotH);

      // Low-statistics (and saturation) legend note
      ctx.save();
      ctx.font = "500 9.0px 'Google Sans', sans-serif";
      const noteText = hasSatTradeoff
        ? `${LOW_STAT_NOTE} · ×: saturated (p_shot ≥ 0.5)`
        : LOW_STAT_NOTE;
      const noteW = ctx.measureText(noteText).width + 18;
      const noteX = padL + plotW - noteW - 8;
      const noteY = padT + 8;
      ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
      ctx.fillRect(noteX, noteY, noteW, 20);
      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1.0;
      ctx.strokeRect(noteX, noteY, noteW, 20);
      ctx.fillStyle = "#334155";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(noteText, noteX + 9, noteY + 10);
      ctx.restore();

      // Decoder badge legend (top-left) so [B], [G], [M], [O], [O+], [R], [T], [L] are self-explanatory
      const legDecs = DEC_ORDER.filter((dId) => state.activeDecoders.includes(dId));
      if (legDecs.length > 0) {
        ctx.save();
        ctx.font = "500 9.0px 'Google Sans', sans-serif";
        const legItems = legDecs.map((dId) => {
          const st = SERIES_STYLE_7.find((s) => s.id === dId);
          const dm = dataset.decoders[dId];
          const text = st ? st.label : (dm ? dm.short_label : `[${dId}]`);
          const color = dm ? dm.ring_color : (st ? st.color : "#334155");
          return { dId, text, color };
        });
        const maxTextW = Math.max(...legItems.map((it) => ctx.measureText(it.text).width));
        const legW = Math.ceil(maxTextW + 34);
        const rowH = 16;
        const legH = legItems.length * rowH + 10;
        const legX = padL + 8;
        const legY = legX + legW + 8 > noteX ? noteY + 26 : padT + 8;

        ctx.fillStyle = "rgba(255, 255, 255, 0.93)";
        ctx.fillRect(legX, legY, legW, legH);
        ctx.strokeStyle = "#cbd5e1";
        ctx.lineWidth = 1.0;
        ctx.strokeRect(legX, legY, legW, legH);

        legItems.forEach((it, idx) => {
          const ry = legY + 5 + rowH * (idx + 0.5);
          const bx = legX + 14;
          const legR = it.dId.length > 1 ? 7.3 : 6.5;
          ctx.fillStyle = it.color;
          ctx.beginPath();
          ctx.arc(bx, ry, legR, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.0;
          ctx.stroke();

          ctx.fillStyle = "#ffffff";
          ctx.font = `${it.dId.length > 1 ? "700 6.8px" : "700 7.8px"} 'Google Sans', sans-serif`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(it.dId, bx, ry + 0.4);

          ctx.fillStyle = "#202124";
          ctx.font = "500 9.0px 'Google Sans', sans-serif";
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(it.text, legX + 26, ry);
        });
        ctx.restore();
      }

      ctx.fillStyle = "#3c4043";
      ctx.font = "500 10px 'Google Sans', 'Space Mono', sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (let e = -6; e <= 1; e++) {
        const v = Math.pow(10, e);
        const gx = mapX(v);
        if (gx >= padL + 15 && gx <= padL + plotW - 15) {
          ctx.beginPath();
          ctx.moveTo(gx, padT + plotH);
          ctx.lineTo(gx, padT + plotH + 4);
          ctx.stroke();
          ctx.fillText(`10^${e}`, gx, padT + plotH + 6);
        }
      }

      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (let e = -7; e <= -1; e++) {
        const v = Math.pow(10, e);
        const gy = mapY(v);
        if (gy >= padT + 10 && gy <= padT + plotH - 10) {
          ctx.beginPath();
          ctx.moveTo(padL - 4, gy);
          ctx.lineTo(padL, gy);
          ctx.stroke();
          ctx.fillText(`10^${e}`, padL - 6, gy);
        }
      }

      ctx.fillStyle = "#202124";
      ctx.font = "500 11.5px 'Google Sans', sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Decode CPU Time per Round (seconds)", padL + plotW / 2, H - 12);

      ctx.save();
      ctx.translate(15, padT + plotH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText(
        state.yNorm === "per_logical" ? "Per-Round Per-Logical LER" : "Logical Error Rate per Round",
        0,
        0
      );
      ctx.restore();
    }

    /**
     * Builds the CPU Time series across available sizes from view_configs.size_scaling.
     * Records flagged `projected` are drawn as projections. Sizes beyond the largest
     * measured size are extrapolated with a power law in detector count, fitted to
     * measured points (requires two or more measured sizes).
     */
    function getSizeScalingTimePtsForDecoder(decId, ssCfgArg) {
      const circuitsMap = dataset.circuits || {};
      const ssCfg = ssCfgArg || getSizeScalingConfig(dataset, state.family, state.preset, state.activeCodes);
      const tags = Array.isArray(ssCfg.tags)
        ? ssCfg.tags.filter((t) => circuitsMap[t])
        : Object.keys(circuitsMap).filter((t) => circuitsMap[t] && circuitsMap[t].is_public === false && circuitsMap[t].iter !== undefined);
      const detCounts = Object.assign({}, ssCfg.det_counts || {});
      tags.forEach((t) => {
        if (!detCounts[t] && circuitsMap[t] && circuitsMap[t].num_detectors) {
          detCounts[t] = circuitsMap[t].num_detectors;
        }
      });

      const out = [];
      const fitPts = [];
      let lastMeasuredIdx = -1;
      tags.forEach((t, tIdx) => {
        const rec = byKey[`${t}__${decId}`];
        if (rec && rec.time_per_round && rec.time_per_round > 0) {
          const isProj = Boolean(rec.projected || rec.is_projected);
          const isProbe = Boolean(rec.timing_only);
          out.push({ tag: t, tIdx, val: rec.time_per_round, isProjected: isProj, isTimingProbe: isProbe, rec });
          if (!isProj && !isProbe && detCounts[t]) fitPts.push([Math.log(detCounts[t]), Math.log(rec.time_per_round)]);
          lastMeasuredIdx = tIdx;
        }
      });

      if (decId !== "E" && decId !== "E*" && fitPts.length >= 2) {
        const n = fitPts.length;
        const mx = fitPts.reduce((a, p) => a + p[0], 0) / n;
        const my = fitPts.reduce((a, p) => a + p[1], 0) / n;
        let sxy = 0;
        let sxx = 0;
        fitPts.forEach((p) => {
          sxy += (p[0] - mx) * (p[1] - my);
          sxx += (p[0] - mx) * (p[0] - mx);
        });
        const slope = sxx > 0 ? sxy / sxx : 1.0;
        const icpt = my - slope * mx;
        const dm = dataset.decoders[decId] || { short_label: `[${decId}]` };
        tags.forEach((t, tIdx) => {
          if (tIdx <= lastMeasuredIdx || !detCounts[t]) return;
          const tVal = Math.exp(icpt + slope * Math.log(detCounts[t]));
          const cm = circuitsMap[t] || { k: 0, title_label: t };
          out.push({
            tag: t,
            tIdx,
            val: tVal,
            isProjected: true,
            rec: {
              tag: t,
              title_label: cm.title_label,
              decoder_id: decId,
              decoder_short: `${dm.short_label} (projected)`,
              p: 0.001,
              d: "n/a",
              r: cm.r || 16,
              k: cm.k,
              num_shots: 0,
              num_errors: 0,
              ler: 0,
              ler_per_logical: 0,
              ler_upper_bound: true,
              time_per_round: tVal,
              time_per_shot: tVal * (cm.r || 16),
              projected: true,
              json_source: ssCfg.fit_note || "power-law fit to measured timings",
              command_line: `# Projected: t_round ~ N_det^${slope.toFixed(2)} fitted to measured sizes (N_det=${detCounts[t]})`
            }
          });
        });
        out.sort((a, b) => a.tIdx - b.tIdx);
      }
      return out;
    }

    function drawSizeScaling(ctx, W, H) {
      const padL = 66;
      const padR = 20;
      const padT = 22;
      const gapMid = 34;
      const padB = 38;
      const plotW = Math.max(160, W - padL - padR);
      const subH = Math.max(92, (H - padT - padB - gapMid) / 2);
      const topY0 = padT;
      const botY0 = padT + subH + gapMid;

      const circuitsMap = dataset.circuits || {};
      const ssCfg = getSizeScalingConfig(dataset, state.family, state.preset, state.activeCodes);
      const allScaleTags = Array.isArray(ssCfg.tags)
        ? ssCfg.tags.filter((c) => circuitsMap[c])
        : Object.keys(circuitsMap).filter((c) => circuitsMap[c] && circuitsMap[c].is_public === false && circuitsMap[c].iter !== undefined);
      const tags = allScaleTags.filter((c) => state.activeCodes.includes(c));
      if (tags.length === 0) return;
      const ssDecOrder = Array.isArray(ssCfg.decoders) ? ssCfg.decoders : SIZE_SCALING_DEC_ORDER;
      const dynLabels = ssCfg.decoder_labels || {};

      const isLogical = state.yNorm === "per_logical";
      const yKey = isLogical ? "ler_per_logical" : "ler";
      const sigKey = isLogical ? "ler_per_logical_1sigma" : "ler_1sigma";

      const topVals = [];
      ssDecOrder.forEach((dId) => {
        if (!state.activeDecoders.includes(dId)) return;
        tags.forEach((t) => {
          const rec = byKey[`${t}__${dId}`];
          if (!rec || rec.projected || rec.timing_only || (!(rec.num_shots > 0) && !rec.reference_only) || !(rec[yKey] > 0)) return;
          if (!isZeroErrRec(rec) && rec.p_shot >= 0.5) return;
          const v = rec[yKey];
          const s = isZeroErrRec(rec) ? 0 : (rec[sigKey] || 0);
          if (v > 0) topVals.push(v, v + s);
        });
      });
      const minYTop = topVals.length > 0 ? Math.min(...topVals) * 0.3 : (isLogical ? 6e-8 : 6e-6);
      const maxYTop = topVals.length > 0 ? Math.max(...topVals) * 2.5 : (isLogical ? 2.0e-3 : 2.0e-2);

      function mapYTop(val) {
        const clamped = Math.max(minYTop, Math.min(maxYTop, val));
        const t = (Math.log10(clamped) - Math.log10(minYTop)) / (Math.log10(maxYTop) - Math.log10(minYTop));
        return topY0 + subH - t * subH;
      }

      const groupW = plotW / tags.length;
      const xPosForIdx = (idx) => padL + groupW * (idx + 0.5);

      ctx.fillStyle = "#202124";
      ctx.font = "600 11.5px 'Google Sans', 'DM Sans', sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "bottom";
      ctx.fillText(
        isLogical
          ? (ssCfg.panel_a_logical || "(a) Per-Logical LER (÷k) vs. Circuit Size (±1σ · AQ vs. [E] / [E*])")
          : (ssCfg.panel_a_block || "(a) Block LER per Round vs. Circuit Size (±1σ · AQ vs. [E] / [E*])"),
        padL,
        topY0 - 4
      );

      for (let e = Math.floor(Math.log10(minYTop)); e <= Math.ceil(Math.log10(maxYTop)); e++) {
        const gy = mapYTop(Math.pow(10, e));
        if (gy >= topY0 - 1 && gy <= topY0 + subH + 1) {
          ctx.strokeStyle = "#ebecef";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(padL, gy);
          ctx.lineTo(padL + plotW, gy);
          ctx.stroke();

          ctx.fillStyle = "#3c4043";
          ctx.font = "500 9.5px 'Google Sans', 'Space Mono', sans-serif";
          ctx.textAlign = "right";
          ctx.textBaseline = "middle";
          ctx.fillText(`10^${e}`, padL - 6, gy);
        }
      }

      tags.forEach((t, tIdx) => {
        const gx = xPosForIdx(tIdx);
        ctx.strokeStyle = "#f1f3f4";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(gx, topY0);
        ctx.lineTo(gx, topY0 + subH);
        ctx.stroke();
      });

      const lerSeries = SERIES_STYLE_7.filter(
        (s) => state.activeDecoders.includes(s.id) && ssDecOrder.includes(s.id)
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, topY0, plotW, subH);
      ctx.clip();

      const drawnLerSeries = [];
      const scaleUbPts = [];
      const tagHasLerPoint = {};
      lerSeries.forEach((s) => {
        const pts = [];
        tags.forEach((t, tIdx) => {
          const rec = byKey[`${t}__${s.id}`];
          if (!rec || rec.projected || rec.timing_only || (!(rec.num_shots > 0) && !rec.reference_only) || !(rec[yKey] > 0)) return;
          const px = xPosForIdx(tIdx);
          const py = mapYTop(rec[yKey]);
          if (isZeroErrRec(rec)) {
            scaleUbPts.push({ x: px, y: py, val: rec[yKey], color: s.color, rec });
            tagHasLerPoint[t] = true;
          } else if (rec.reference_only || rec.p_shot < 0.5) {
            pts.push({ x: px, y: py, rec, t });
            tagHasLerPoint[t] = true;
          }
        });
        if (pts.length === 0) return;
        const seriesLbl = (dynLabels[s.id] && dynLabels[s.id].label) || (pts[0].rec && pts[0].rec.reference_only && pts[0].rec.decoder_legend) || s.label;
        drawnLerSeries.push(Object.assign({}, s, { label: seriesLbl }));

        if (pts.length > 1) {
          ctx.save();
          ctx.strokeStyle = s.color;
          ctx.lineWidth = s.id === "E" || s.id === "E*" ? 2.6 : 2.1;
          ctx.setLineDash(s.dash);
          ctx.beginPath();
          pts.forEach((pt, idx) => {
            if (idx === 0) ctx.moveTo(pt.x, pt.y);
            else ctx.lineTo(pt.x, pt.y);
          });
          ctx.stroke();
          ctx.restore();
        }

        pts.forEach((pt) => {
          const rec = pt.rec;
          const val = rec[yKey];
          const sig = rec[sigKey] || 0;
          const lowStat = isLowStatRec(rec);

          if (sig > 0) {
            const yTop = mapYTop(val + sig);
            const yBot = mapYTop(Math.max(minYTop, val - sig));
            ctx.strokeStyle = s.color;
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.moveTo(pt.x, yTop);
            ctx.lineTo(pt.x, yBot);
            ctx.moveTo(pt.x - 4, yTop);
            ctx.lineTo(pt.x + 4, yTop);
            ctx.moveTo(pt.x - 4, yBot);
            ctx.lineTo(pt.x + 4, yBot);
            ctx.stroke();
          }

          if (lowStat) {
            ctx.fillStyle = "#ffffff";
            ctx.strokeStyle = s.color;
            ctx.lineWidth = 1.9;
            drawMarkerShape(ctx, s.shape, pt.x, pt.y, 5.4);
            ctx.fill();
            ctx.stroke();
          } else {
            ctx.fillStyle = "#ffffff";
            drawMarkerShape(ctx, s.shape, pt.x, pt.y, 6.2);
            ctx.fill();

            ctx.fillStyle = s.color;
            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 1.1;
            drawMarkerShape(ctx, s.shape, pt.x, pt.y, 5.0);
            ctx.fill();
            ctx.stroke();
          }

          hitTargets.push({
            x: pt.x,
            y: pt.y,
            r: 12,
            isRect: false,
            record: rec
          });
        });
      });

      // Mark timing-only columns clearly on Panel (a) instead of showing an empty gap or huge UB.
      tags.forEach((t, tIdx) => {
        if (tagHasLerPoint[t]) return;
        const probeRec = byKey[`${t}__E`] || byKey[`${t}__E*`];
        if (!probeRec || !probeRec.timing_only) return;
        const px = xPosForIdx(tIdx);
        ctx.save();
        ctx.fillStyle = "rgba(148, 163, 184, 0.08)";
        ctx.fillRect(px - groupW * 0.42, topY0, groupW * 0.84, subH);
        ctx.fillStyle = "#64748b";
        ctx.font = "600 9px 'Google Sans', sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const nStr = probeRec.num_shots ? `(${probeRec.num_shots}-shot timing probe)` : "(timing probe only)";
        ctx.fillText("Timing probe only", px, topY0 + subH * 0.46);
        ctx.font = "500 8.2px 'Google Sans', sans-serif";
        ctx.fillText(nStr, px, topY0 + subH * 0.56);
        ctx.restore();
      });

      if (scaleUbPts.length > 0) {
        const uxList = ubXOffsets(scaleUbPts, 10);
        scaleUbPts.forEach((pt, idx) => {
          const ux = uxList[idx];
          ctx.save();
          ctx.fillStyle = pt.color;
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.0;
          drawMarkerShape(ctx, "v", ux, pt.y, 5.8);
          ctx.fill();
          ctx.stroke();
          ctx.restore();
          hitTargets.push({
            x: ux,
            y: pt.y,
            r: 11,
            isRect: false,
            record: pt.rec
          });
        });
      }

      ctx.restore();

      ctx.strokeStyle = "#202124";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(padL, topY0, plotW, subH);

      // Legend for Panel (a)
      if (drawnLerSeries.length > 0) {
        ctx.font = "500 8.5px 'Google Sans', sans-serif";
        const noteW = ctx.measureText(LOW_STAT_NOTE).width + 16;
        ctx.font = "500 9.2px 'Google Sans', sans-serif";
        const maxLblW = Math.max(...drawnLerSeries.map((s) => ctx.measureText(s.label).width + 44));
        const legX = padL + 10;
        const legH = drawnLerSeries.length * 16 + 24;
        const legY = topY0 + subH - legH - 6;
        const legW = Math.max(215, noteW, maxLblW);
        ctx.save();
        ctx.fillStyle = "rgba(255, 255, 255, 0.94)";
        ctx.fillRect(legX, legY, legW, legH);
        ctx.strokeStyle = "#9aa0a6";
        ctx.lineWidth = 1.0;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(legX, legY, legW, legH);
        ctx.setLineDash([]);

        drawnLerSeries.forEach((s, idx) => {
          const ry = legY + 11 + idx * 16;
          ctx.save();
          ctx.strokeStyle = s.color;
          ctx.lineWidth = 2.0;
          ctx.setLineDash(s.dash);
          ctx.beginPath();
          ctx.moveTo(legX + 8, ry);
          ctx.lineTo(legX + 28, ry);
          ctx.stroke();
          ctx.restore();

          ctx.fillStyle = s.color;
          drawMarkerShape(ctx, s.shape, legX + 18, ry, 3.8);
          ctx.fill();

          ctx.fillStyle = "#202124";
          ctx.font = "500 9.2px 'Google Sans', sans-serif";
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(s.label, legX + 34, ry);
        });
        ctx.fillStyle = "#475569";
        ctx.font = "500 8.4px 'Google Sans', sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(LOW_STAT_NOTE, legX + 8, legY + 11 + drawnLerSeries.length * 16);
        ctx.restore();
      }

      ctx.save();
      ctx.fillStyle = "#202124";
      ctx.font = "500 10.5px 'Google Sans', sans-serif";
      ctx.textAlign = "center";
      ctx.translate(14, topY0 + subH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText(isLogical ? "Logical LER / Rnd (÷k)" : "Block LER / Rnd", 0, 0);
      ctx.restore();

      // -----------------------------------------------------------------------
      // PANEL (b) - BOTTOM: Decode CPU Time per Round (Measured + Projected)
      // -----------------------------------------------------------------------
      const timeDecList = ["B", "G", "M", "R", "O", "E", "E*", "L"].filter((d) => state.activeDecoders.includes(d));
      const timeSeriesMap = {};
      const allTimeVals = [];
      let anyTimeProj = false;
      let anyTimeProbe = false;
      timeDecList.forEach((dId) => {
        const pts = getSizeScalingTimePtsForDecoder(dId, ssCfg).filter((pt) => tags.includes(pt.tag));
        timeSeriesMap[dId] = pts;
        pts.forEach((pt) => {
          allTimeVals.push(pt.val);
          if (pt.isProjected) anyTimeProj = true;
          if (pt.isTimingProbe) anyTimeProbe = true;
        });
      });

      ctx.fillStyle = "#202124";
      ctx.font = "600 11.5px 'Google Sans', 'DM Sans', sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "bottom";
      const botSub = anyTimeProbe && !anyTimeProj
        ? "(b) Decode CPU Time per Round (seconds) vs. Circuit Size (Solid = Full Sweep, Dashed/Hollow = Timing Probe)"
        : anyTimeProbe
        ? "(b) Decode CPU Time per Round (seconds) vs. Circuit Size (Solid = Measured, Dashed/Hollow = Projected / Timing Probe)"
        : "(b) Decode CPU Time per Round (seconds) vs. Circuit Size (Solid = Measured, Dashed/Hollow = Projected)";
      ctx.fillText(botSub, padL, botY0 - 4);

      const minTime = allTimeVals.length > 0 ? Math.min(...allTimeVals) * 0.45 : 1e-4;
      const maxTime = allTimeVals.length > 0 ? Math.max(...allTimeVals) * 2.5 : 1e4;

      function mapYBot(v) {
        const clamped = Math.max(minTime, Math.min(maxTime, v));
        const t = (Math.log10(clamped) - Math.log10(minTime)) / (Math.log10(maxTime) - Math.log10(minTime));
        return botY0 + subH - t * subH;
      }

      const minTimeExp = Math.floor(Math.log10(minTime));
      const maxTimeExp = Math.ceil(Math.log10(maxTime));
      for (let e = minTimeExp; e <= maxTimeExp; e++) {
        const gy = mapYBot(Math.pow(10, e));
        if (gy >= botY0 - 1 && gy <= botY0 + subH + 1) {
          ctx.strokeStyle = "#ebecef";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(padL, gy);
          ctx.lineTo(padL + plotW, gy);
          ctx.stroke();

          ctx.fillStyle = "#3c4043";
          ctx.font = "500 9.5px 'Google Sans', 'Space Mono', sans-serif";
          ctx.textAlign = "right";
          ctx.textBaseline = "middle";
          ctx.fillText(`10^${e}`, padL - 6, gy);
        }
      }

      tags.forEach((t, tIdx) => {
        const gx = xPosForIdx(tIdx);
        ctx.strokeStyle = "#f1f3f4";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(gx, botY0);
        ctx.lineTo(gx, botY0 + subH);
        ctx.stroke();
      });

      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, botY0, plotW, subH);
      ctx.clip();

      const timeStyles = SERIES_STYLE_7.filter((s) => timeDecList.includes(s.id));
      timeStyles.forEach((s) => {
        const pts = timeSeriesMap[s.id] || [];
        if (pts.length === 0) return;

        // Draw segments (solid if both endpoints are measured, dashed if either endpoint is projected or timing probe)
        for (let i = 0; i < pts.length - 1; i++) {
          const p0 = pts[i];
          const p1 = pts[i + 1];
          const x0 = xPosForIdx(tags.indexOf(p0.tag));
          const y0 = mapYBot(p0.val);
          const x1 = xPosForIdx(tags.indexOf(p1.tag));
          const y1 = mapYBot(p1.val);

          ctx.save();
          ctx.strokeStyle = s.color;
          ctx.lineWidth = s.id === "E" || s.id === "E*" ? 2.6 : 2.0;
          ctx.setLineDash(p1.isProjected || p0.isProjected || p1.isTimingProbe || p0.isTimingProbe ? [5, 3] : []);
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.stroke();
          ctx.restore();
        }

        // Draw markers (filled if measured, hollow/open if projected or timing probe)
        pts.forEach((pt) => {
          const px = xPosForIdx(tags.indexOf(pt.tag));
          const py = mapYBot(pt.val);
          ctx.save();
          if (pt.isProjected || pt.isTimingProbe) {
            ctx.fillStyle = "#ffffff";
            ctx.strokeStyle = s.color;
            ctx.lineWidth = 2.0;
            drawMarkerShape(ctx, s.shape, px, py, 5.2);
            ctx.fill();
            ctx.stroke();
          } else {
            ctx.fillStyle = "#ffffff";
            drawMarkerShape(ctx, s.shape, px, py, 5.8);
            ctx.fill();
            ctx.fillStyle = s.color;
            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 1.0;
            drawMarkerShape(ctx, s.shape, px, py, 4.6);
            ctx.fill();
            ctx.stroke();
          }
          ctx.restore();

          hitTargets.push({
            x: px,
            y: py,
            r: 11,
            isRect: false,
            record: pt.rec
          });
        });
      });

      ctx.restore();

      ctx.strokeStyle = "#202124";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(padL, botY0, plotW, subH);

      // Legend for Panel (b)
      if (timeStyles.length > 0) {
        const cols = timeStyles.length > 3 ? 2 : 1;
        const rows = Math.ceil(timeStyles.length / cols);
        const colW = 205;
        const rowH = 14.5;
        const legW = cols * colW + 10;
        const legH = rows * rowH + 8;
        const legX = padL + 10;
        const legY = botY0 + 6;

        ctx.save();
        ctx.fillStyle = "rgba(255, 255, 255, 0.93)";
        ctx.fillRect(legX, legY, legW, legH);
        ctx.strokeStyle = "#9aa0a6";
        ctx.lineWidth = 1.0;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(legX, legY, legW, legH);
        ctx.setLineDash([]);

        timeStyles.forEach((s, idx) => {
          const cIdx = Math.floor(idx / rows);
          const rIdx = idx % rows;
          const ix = legX + 6 + cIdx * colW;
          const iy = legY + 10 + rIdx * rowH;
          const hasProj = (timeSeriesMap[s.id] || []).some((p) => p.isProjected);
          const hasProbe = (timeSeriesMap[s.id] || []).some((p) => p.isTimingProbe);

          ctx.save();
          ctx.strokeStyle = s.color;
          ctx.lineWidth = 1.8;
          ctx.setLineDash(hasProj ? [4, 2] : []);
          ctx.beginPath();
          ctx.moveTo(ix, iy);
          ctx.lineTo(ix + 20, iy);
          ctx.stroke();
          ctx.restore();

          ctx.fillStyle = hasProj ? "#ffffff" : s.color;
          ctx.strokeStyle = s.color;
          ctx.lineWidth = 1.5;
          drawMarkerShape(ctx, s.shape, ix + 10, iy, 3.6);
          ctx.fill();
          if (hasProj) ctx.stroke();

          ctx.fillStyle = "#202124";
          ctx.font = "500 8.6px 'Google Sans', sans-serif";
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          const tLegLbl = hasProj
            ? `${s.short} (meas.+proj.)`
            : hasProbe
            ? `${s.short} (hollow: timing probe)`
            : `${s.short} (measured)`;
          ctx.fillText(tLegLbl, ix + 24, iy);
        });
        ctx.restore();
      }

      ctx.save();
      ctx.fillStyle = "#202124";
      ctx.font = "500 10.5px 'Google Sans', sans-serif";
      ctx.textAlign = "center";
      ctx.translate(14, botY0 + subH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText("CPU Time / Round (s)", 0, 0);
      ctx.restore();

      // Shared X-axis tick marks & labels
      tags.forEach((t, tIdx) => {
        const cm = dataset.circuits[t];
        const cx = xPosForIdx(tIdx);
        ctx.strokeStyle = "#202124";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(cx, botY0 + subH);
        ctx.lineTo(cx, botY0 + subH + 4);
        ctx.stroke();

        ctx.fillStyle = "#202124";
        ctx.font = tags.length >= 5 ? "600 9.0px 'Google Sans', sans-serif" : "600 9.8px 'Google Sans', sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        const xTickLbl = cm && cm.iter !== undefined && cm.iter !== null
          ? (cm.d !== undefined && cm.d !== null
              ? `d=${cm.d}, iter=${cm.iter} (q=${cm.q || cm.n}, k=${cm.k})`
              : `iter=${cm.iter} (n=${cm.n}, k=${cm.k})`)
          : ((cm && cm.short_label) || t);
        ctx.fillText(xTickLbl, cx, botY0 + subH + 6);
      });

      ctx.fillStyle = "#202124";
      ctx.font = "500 11px 'Google Sans', sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText(ssCfg.x_axis_label || "Circuit Size", padL + plotW / 2, H - 3);
    }

    function drawStageBreakdown(ctx, W, H) {
      const padL = 50;
      const padR = 16;
      const padT = 36;
      const padB = 56;
      const gapMid = 40;
      const panelW = Math.max(100, (W - padL - padR - gapMid) / 2);
      const plotH = Math.max(100, H - padT - padB);

      let stageDec = state.stageDecoder || "E";
      let tags = state.activeCodes.filter((t) => byKey[`${t}__${stageDec}`]);
      if (tags.length === 0 && stageDec === "E*") {
        stageDec = "E";
        tags = state.activeCodes.filter((t) => byKey[`${t}__E`]);
      }
      if (tags.length === 0) return;
      const allCc = tags.every((t) => t.startsWith("cc_d"));

      const panels = [
        {
          x0: padL,
          title: `(a) % of Shots Resolved per Stage ([${stageDec}])`,
          suffix: "_shots_pct"
        },
        {
          x0: padL + panelW + gapMid,
          title: `(b) % of Total Decode CPU Time per Stage ([${stageDec}])`,
          suffix: "_cpu_pct"
        }
      ];

      const stageKeys = stageDec === "E*" ? ["stage1_bp", "stage1_osd", "stage2", "stage3"] : ["stage1_bp", "stage1_osd"];

      panels.forEach((p) => {
        ctx.fillStyle = "#202124";
        ctx.font = "600 11.5px 'Google Sans', sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(p.title, p.x0, 22);

        [0, 20, 40, 60, 80, 100].forEach((pct) => {
          const gy = padT + plotH - (pct / 100) * plotH;
          ctx.strokeStyle = "#ebecef";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(p.x0, gy);
          ctx.lineTo(p.x0 + panelW, gy);
          ctx.stroke();

          ctx.fillStyle = "#3c4043";
          ctx.font = "500 9.5px 'Google Sans', 'Space Mono', sans-serif";
          ctx.textAlign = "right";
          ctx.textBaseline = "middle";
          ctx.fillText(`${pct}%`, p.x0 - 5, gy);
        });

        const slotW = panelW / tags.length;
        const barW = Math.min(34, slotW * 0.68);

        tags.forEach((t, tIdx) => {
          const rec = byKey[`${t}__${stageDec}`];
          if (!rec || !rec.telemetry_ok) return;
          const cx = p.x0 + slotW * (tIdx + 0.5);
          let curBottom = 0;

          stageKeys.forEach((sKey) => {
            const val = rec[`${sKey}${p.suffix}`] || 0;
            const yTop = padT + plotH - ((curBottom + val) / 100) * plotH;
            const bh = Math.max(1.5, (val / 100) * plotH);

            ctx.fillStyle = STAGE_COLORS[sKey].color;
            ctx.fillRect(cx - barW / 2, yTop, barW, bh);
            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 0.7;
            ctx.strokeRect(cx - barW / 2, yTop, barW, bh);

            if (val >= 12 && barW >= 18) {
              ctx.fillStyle = "#ffffff";
              ctx.font = `700 ${tags.length > 7 ? "7.5px" : "8.5px"} 'Google Sans', sans-serif`;
              ctx.textAlign = "center";
              ctx.textBaseline = "middle";
              ctx.fillText(`${Math.round(val)}%`, cx, yTop + bh / 2);
            }

            curBottom += val;
          });

          hitTargets.push({
            x: cx,
            y: padT + plotH / 2,
            w: barW,
            h: plotH,
            isRect: true,
            record: rec
          });

          const cm = dataset.circuits[t];
          const shortName = allCc
            ? t.replace("cc_d", "d=")
            : (cm && cm.short_label) ||
              t
                .replace("cc_d", "CC d=")
                .replace("bb_d6", "BB d=6")
                .replace("bb_d12_gross", "Gross")
                .replace("mitten_d10", "Mitten");
          ctx.fillStyle = "#202124";
          ctx.font = `600 ${tags.length > 8 ? "8.5px" : "9px"} 'Google Sans', sans-serif`;
          ctx.textAlign = "center";
          ctx.textBaseline = "top";
          ctx.fillText(shortName, cx, padT + plotH + 6);
        });

        ctx.strokeStyle = "#202124";
        ctx.lineWidth = 1.2;
        ctx.strokeRect(p.x0, padT, panelW, plotH);
      });

      let lx = padL;
      const ly = H - 14;
      stageKeys.forEach((sKey) => {
        const st = STAGE_COLORS[sKey];
        ctx.fillStyle = st.color;
        ctx.fillRect(lx, ly - 8, 10, 10);
        ctx.fillStyle = "#202124";
        ctx.font = "500 9.5px 'Google Sans', sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(st.label, lx + 14, ly - 3);
        lx += ctx.measureText(st.label).width + 24;
      });
    }

    /**
     * Renders a publication-grade 2-panel vertically stacked scientific chart
     * (Top = Logical Error Rate per Round, Bottom = Decode CPU Time per Round).
     */
    function drawStackedDualPanel(ctx, W, H, cfg) {
      const padL = 66;
      const padR = 20;
      const padT = 22;
      const gapMid = 32;
      const padB = 38;
      const plotW = Math.max(160, W - padL - padR);
      const subH = Math.max(92, (H - padT - padB - gapMid) / 2);
      const topY0 = padT;
      const botY0 = padT + subH + gapMid;

      const isLogical = state.yNorm === "per_logical";
      const yKey = isLogical ? "ler_per_logical" : "ler";
      const sigKey = isLogical ? "ler_per_logical_1sigma" : "ler_1sigma";
      const loKey = isLogical ? "ler_per_logical_lo" : "ler_lo";
      const hiKey = isLogical ? "ler_per_logical_hi" : "ler_hi";

      const activeSeries = SERIES_STYLE_7.filter(
        (s) => s.id !== "AQ" && s.id !== "H" && state.activeDecoders.includes(s.id)
      );

      const topSeriesPts = {};
      const topUbPts = [];
      const botSeriesPts = {};
      const allLerVals = [];
      const allTimeVals = [];

      activeSeries.forEach((s) => {
        topSeriesPts[s.id] = [];
        botSeriesPts[s.id] = [];
        cfg.getRecordsForDecoder(s.id).forEach((rec) => {
          const xVal = cfg.getX(rec);
          if (xVal === null || xVal === undefined || isNaN(xVal)) return;
          const xPx = cfg.mapX(xVal, padL, plotW);

          const lerVal = rec[yKey];
          if (!rec.projected && rec.num_shots > 0 && lerVal && lerVal > 0) {
            if (isZeroErrRec(rec)) {
              allLerVals.push(lerVal);
              topUbPts.push({ x: xPx, xVal, val: lerVal, color: s.color, rec });
            } else {
              let sig = rec[sigKey] || 0;
              if (!sig && rec[hiKey] > 0 && rec[loKey] >= 0) {
                sig = (rec[hiKey] - rec[loKey]) * 0.5;
              }
              const yHi = lerVal + (sig > 0 ? sig : lerVal * 0.25);
              const rawLo = lerVal - (sig > 0 ? sig : lerVal * 0.22);
              const lowErrCandidate = getErrCount(rec) <= 6 && rec.num_shots >= 5000;
              allLerVals.push(lerVal, yHi);
              if (!lowErrCandidate && rawLo > 0) {
                allLerVals.push(rawLo);
              }
              topSeriesPts[s.id].push({
                x: xPx,
                xVal,
                val: lerVal,
                hi: yHi,
                rawLo: rawLo > 0 ? rawLo : (rec[loKey] > 0 ? rec[loKey] : 0),
                lowErrCandidate,
                lowStat: isLowStatRec(rec),
                rec
              });
            }
          }

          const tVal = rec.time_per_round;
          if (tVal && tVal > 0) {
            const isProj = Boolean(
              rec.projected ||
              rec.is_projected ||
              (state.mode === "cc_scaling" && (s.id === "B" || s.id === "G") && Number(rec.num_shots) <= 64 && Number(rec.d) >= 15)
            );
            const tSig = rec.time_1sigma > 0 ? rec.time_1sigma : tVal * 0.12;
            const tHi = tVal + tSig;
            const tLo = Math.max(tVal * 0.25, tVal - tSig);
            allTimeVals.push(tLo, tHi, tVal);
            botSeriesPts[s.id].push({
              x: xPx,
              xVal,
              val: tVal,
              hi: tHi,
              lo: tLo,
              isProjected: isProj,
              rec
            });
          }
        });
        topSeriesPts[s.id].sort((a, b) => a.xVal - b.xVal);
        botSeriesPts[s.id].sort((a, b) => a.xVal - b.xVal);
      });

      const minLer = allLerVals.length > 0 ? Math.min(...allLerVals) * 0.48 : 1e-7;
      const maxLer = allLerVals.length > 0 ? Math.max(...allLerVals) * 2.3 : 1e-1;
      const minTime = allTimeVals.length > 0 ? Math.min(...allTimeVals) * 0.45 : 1e-6;
      const maxTime = allTimeVals.length > 0 ? Math.max(...allTimeVals) * 2.4 : 1.0;

      activeSeries.forEach((s) => {
        (topSeriesPts[s.id] || []).forEach((pt) => {
          const clampBottom =
            (pt.lowErrCandidate && pt.val <= minLer * 25.0) || pt.rawLo <= minLer;
          pt.lo = clampBottom ? minLer : pt.rawLo;
        });
      });

      function mapYTop(v) {
        const clamped = Math.max(minLer, Math.min(maxLer, v));
        const t = (Math.log10(clamped) - Math.log10(minLer)) / (Math.log10(maxLer) - Math.log10(minLer));
        return topY0 + subH - t * subH;
      }

      function mapYBot(v) {
        const clamped = Math.max(minTime, Math.min(maxTime, v));
        const t = (Math.log10(clamped) - Math.log10(minTime)) / (Math.log10(maxTime) - Math.log10(minTime));
        return botY0 + subH - t * subH;
      }

      // -----------------------------------------------------------------------
      // SUBPLOT (a) - TOP: Logical Error Rate per Round
      // -----------------------------------------------------------------------
      ctx.fillStyle = "#202124";
      ctx.font = "600 11.5px 'Google Sans', 'DM Sans', sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "bottom";
      ctx.fillText(cfg.topTitle(isLogical), padL, topY0 - 4);

      const minLerExp = Math.floor(Math.log10(minLer));
      const maxLerExp = Math.ceil(Math.log10(maxLer));
      for (let e = minLerExp; e <= maxLerExp; e++) {
        const gy = mapYTop(Math.pow(10, e));
        if (gy >= topY0 - 1 && gy <= topY0 + subH + 1) {
          ctx.strokeStyle = "#ebecef";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(padL, gy);
          ctx.lineTo(padL + plotW, gy);
          ctx.stroke();

          ctx.fillStyle = "#3c4043";
          ctx.font = "500 9.5px 'Google Sans', 'Space Mono', sans-serif";
          ctx.textAlign = "right";
          ctx.textBaseline = "middle";
          ctx.fillText(`10^${e}`, padL - 6, gy);
        }
      }

      cfg.xTicks.forEach((tk) => {
        const gx = cfg.mapX(tk.val, padL, plotW);
        if (gx >= padL && gx <= padL + plotW) {
          ctx.strokeStyle = "#f1f3f4";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(gx, topY0);
          ctx.lineTo(gx, topY0 + subH);
          ctx.stroke();
        }
      });

      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, topY0, plotW, subH);
      ctx.clip();

      const hasSatDual = activeSeries.some((s) =>
        (topSeriesPts[s.id] || []).some((pt) => Number(pt.rec.p_shot || 0) >= 0.5)
      );
      if (hasSatDual) {
        const ySat = mapYTop(0.5);
        if (ySat >= topY0 && ySat <= topY0 + subH) {
          ctx.save();
          ctx.strokeStyle = "#94a3b8";
          ctx.lineWidth = 1.1;
          ctx.setLineDash([5, 4]);
          ctx.beginPath();
          ctx.moveTo(padL, ySat);
          ctx.lineTo(padL + plotW, ySat);
          ctx.stroke();
          ctx.restore();
        }
      }

      const splitContiguousRuns = (pts) => {
        if (!pts || pts.length === 0) return [];
        const runs = [[pts[0]]];
        for (let i = 1; i < pts.length; i++) {
          const prev = pts[i - 1];
          const cur = pts[i];
          const isGap = state.mode === "cc_scaling" && (cur.xVal - prev.xVal > 2.5);
          if (isGap) runs.push([cur]);
          else runs[runs.length - 1].push(cur);
        }
        return runs;
      };

      activeSeries.forEach((s) => {
        splitContiguousRuns(topSeriesPts[s.id]).forEach((pts) => {
          if (pts.length < 2) return;
          ctx.save();
          ctx.beginPath();
          pts.forEach((pt, idx) => {
            const py = mapYTop(pt.hi);
            if (idx === 0) ctx.moveTo(pt.x, py);
            else ctx.lineTo(pt.x, py);
          });
          for (let idx = pts.length - 1; idx >= 0; idx--) {
            ctx.lineTo(pts[idx].x, mapYTop(pts[idx].lo));
          }
          ctx.closePath();
          ctx.fillStyle = hexToRgba(s.color, s.id === "E" ? 0.19 : 0.13);
          ctx.fill();
          ctx.restore();
        });
      });

      activeSeries.forEach((s) => {
        splitContiguousRuns(topSeriesPts[s.id]).forEach((pts) => {
          if (pts.length < 2) return;
          ctx.save();
          ctx.strokeStyle = s.color;
          ctx.lineWidth = s.lw;
          ctx.setLineDash(s.dash);
          ctx.beginPath();
          pts.forEach((pt, idx) => {
            const py = mapYTop(pt.val);
            if (idx === 0) ctx.moveTo(pt.x, py);
            else ctx.lineTo(pt.x, py);
          });
          ctx.stroke();
          ctx.restore();
        });
      });

      activeSeries.forEach((s) => {
        const pts = topSeriesPts[s.id];
        if (!pts) return;
        pts.forEach((pt) => {
          const py = mapYTop(pt.val);
          const yTopPx = mapYTop(pt.hi);
          const yBotPx = mapYTop(pt.lo);

          ctx.save();
          ctx.strokeStyle = s.color;
          ctx.lineWidth = 1.35;
          ctx.beginPath();
          ctx.moveTo(pt.x, yTopPx);
          ctx.lineTo(pt.x, yBotPx);
          ctx.moveTo(pt.x - 3.6, yTopPx);
          ctx.lineTo(pt.x + 3.6, yTopPx);
          ctx.moveTo(pt.x - 3.6, yBotPx);
          ctx.lineTo(pt.x + 3.6, yBotPx);
          ctx.stroke();

          if (pt.lowStat) {
            ctx.fillStyle = "#ffffff";
            ctx.strokeStyle = s.color;
            ctx.lineWidth = 1.9;
            drawMarkerShape(ctx, s.shape, pt.x, py, 5.2);
            ctx.fill();
            ctx.stroke();
          } else {
            ctx.fillStyle = "#ffffff";
            drawMarkerShape(ctx, s.shape, pt.x, py, 5.8);
            ctx.fill();

            ctx.fillStyle = s.color;
            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 1.0;
            drawMarkerShape(ctx, s.shape, pt.x, py, 4.6);
            ctx.fill();
            ctx.stroke();
          }
          if (Number(pt.rec.p_shot || 0) >= 0.5) {
            ctx.strokeStyle = "#111111";
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.moveTo(pt.x - 3.0, py - 3.0);
            ctx.lineTo(pt.x + 3.0, py + 3.0);
            ctx.moveTo(pt.x + 3.0, py - 3.0);
            ctx.lineTo(pt.x - 3.0, py + 3.0);
            ctx.stroke();
          }
          ctx.restore();

          hitTargets.push({
            x: pt.x,
            y: py,
            r: 11,
            isRect: false,
            record: pt.rec
          });
        });
      });

      if (topUbPts.length > 0) {
        const uxList = ubXOffsets(topUbPts, 10);
        topUbPts.forEach((pt, idx) => {
          const ux = uxList[idx];
          const py = mapYTop(pt.val);
          ctx.save();
          ctx.fillStyle = pt.color;
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 0.9;
          drawMarkerShape(ctx, "v", ux, py, 5.8);
          ctx.fill();
          ctx.stroke();
          ctx.restore();

          hitTargets.push({
            x: ux,
            y: py,
            r: 11,
            isRect: false,
            record: pt.rec
          });
        });
      }

      ctx.restore();

      ctx.strokeStyle = "#202124";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(padL, topY0, plotW, subH);

      ctx.save();
      ctx.fillStyle = "#202124";
      ctx.font = "500 10.5px 'Google Sans', sans-serif";
      ctx.textAlign = "center";
      ctx.translate(14, topY0 + subH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText(isLogical ? "Logical LER / Rnd (÷k)" : "LER per Round", 0, 0);
      ctx.restore();

      if (activeSeries.length > 0) {
        ctx.font = "500 8.2px 'Google Sans', sans-serif";
        const noteLine = hasSatDual
          ? `${LOW_STAT_NOTE} · ×: saturated (p_shot ≥ 0.5)`
          : LOW_STAT_NOTE;
        const noteW = ctx.measureText(noteLine).width + 14;
        const cols = activeSeries.length > 4 ? 2 : 1;
        const rows = Math.ceil(activeSeries.length / cols);
        const colW = 145;
        const rowH = 14.5;
        const legW = Math.max(cols * colW + 10, noteW);
        const legH = rows * rowH + 22;
        const legX = cfg.legendPos === "top-left" ? padL + 8 : padL + plotW - legW - 8;
        const legY = cfg.legendPos === "bottom-right" ? topY0 + subH - legH - 6 : topY0 + 6;

        ctx.save();
        ctx.fillStyle = "rgba(255, 255, 255, 0.93)";
        ctx.fillRect(legX, legY, legW, legH);
        ctx.strokeStyle = "#9aa0a6";
        ctx.lineWidth = 1.0;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(legX, legY, legW, legH);
        ctx.setLineDash([]);

        activeSeries.forEach((s, idx) => {
          const cIdx = Math.floor(idx / rows);
          const rIdx = idx % rows;
          const ix = legX + 6 + cIdx * colW;
          const iy = legY + 10 + rIdx * rowH;

          ctx.fillStyle = hexToRgba(s.color, 0.22);
          ctx.fillRect(ix, iy - 4.5, 20, 9);

          ctx.save();
          ctx.strokeStyle = s.color;
          ctx.lineWidth = 1.8;
          ctx.setLineDash(s.dash);
          ctx.beginPath();
          ctx.moveTo(ix, iy);
          ctx.lineTo(ix + 20, iy);
          ctx.stroke();
          ctx.restore();

          ctx.fillStyle = s.color;
          drawMarkerShape(ctx, s.shape, ix + 10, iy, 3.6);
          ctx.fill();

          ctx.fillStyle = "#202124";
          ctx.font = "500 8.8px 'Google Sans', sans-serif";
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(s.short, ix + 24, iy);
        });
        ctx.fillStyle = "#475569";
        ctx.font = "500 8.2px 'Google Sans', sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(noteLine, legX + 6, legY + 10 + rows * rowH);
        ctx.restore();
      }

      // -----------------------------------------------------------------------
      // SUBPLOT (b) - BOTTOM: Decode CPU Time per Round (seconds)
      // -----------------------------------------------------------------------
      ctx.fillStyle = "#202124";
      ctx.font = "600 11.5px 'Google Sans', 'DM Sans', sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "bottom";
      ctx.fillText(cfg.botTitle, padL, botY0 - 4);

      const minTimeExp = Math.floor(Math.log10(minTime));
      const maxTimeExp = Math.ceil(Math.log10(maxTime));
      for (let e = minTimeExp; e <= maxTimeExp; e++) {
        const gy = mapYBot(Math.pow(10, e));
        if (gy >= botY0 - 1 && gy <= botY0 + subH + 1) {
          ctx.strokeStyle = "#ebecef";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(padL, gy);
          ctx.lineTo(padL + plotW, gy);
          ctx.stroke();

          ctx.fillStyle = "#3c4043";
          ctx.font = "500 9.5px 'Google Sans', 'Space Mono', sans-serif";
          ctx.textAlign = "right";
          ctx.textBaseline = "middle";
          ctx.fillText(`10^${e}`, padL - 6, gy);
        }
      }

      cfg.xTicks.forEach((tk) => {
        const gx = cfg.mapX(tk.val, padL, plotW);
        if (gx >= padL && gx <= padL + plotW) {
          ctx.strokeStyle = "#f1f3f4";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(gx, botY0);
          ctx.lineTo(gx, botY0 + subH);
          ctx.stroke();
        }
      });

      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, botY0, plotW, subH);
      ctx.clip();

      activeSeries.forEach((s) => {
        const pts = botSeriesPts[s.id];
        if (!pts || pts.length === 0) return;
        ctx.save();
        ctx.beginPath();
        if (pts.length === 1) {
          const p0 = pts[0];
          ctx.rect(p0.x - 8, mapYBot(p0.hi), 16, Math.max(2, mapYBot(p0.lo) - mapYBot(p0.hi)));
        } else {
          pts.forEach((pt, idx) => {
            const py = mapYBot(pt.hi);
            if (idx === 0) ctx.moveTo(pt.x, py);
            else ctx.lineTo(pt.x, py);
          });
          for (let idx = pts.length - 1; idx >= 0; idx--) {
            ctx.lineTo(pts[idx].x, mapYBot(pts[idx].lo));
          }
          ctx.closePath();
        }
        ctx.fillStyle = hexToRgba(s.color, s.id === "E" ? 0.18 : 0.13);
        ctx.fill();
        ctx.restore();
      });

      activeSeries.forEach((s) => {
        const pts = botSeriesPts[s.id];
        if (!pts || pts.length < 2) return;
        for (let i = 0; i < pts.length - 1; i++) {
          const p0 = pts[i];
          const p1 = pts[i + 1];
          ctx.save();
          ctx.strokeStyle = s.color;
          ctx.lineWidth = s.lw;
          ctx.setLineDash(p1.isProjected || p0.isProjected ? [4, 3] : s.dash);
          ctx.beginPath();
          ctx.moveTo(p0.x, mapYBot(p0.val));
          ctx.lineTo(p1.x, mapYBot(p1.val));
          ctx.stroke();
          ctx.restore();
        }
      });

      activeSeries.forEach((s) => {
        const pts = botSeriesPts[s.id];
        if (!pts) return;
        pts.forEach((pt) => {
          const py = mapYBot(pt.val);
          const yTopPx = mapYBot(pt.hi);
          const yBotPx = mapYBot(pt.lo);

          ctx.save();
          ctx.strokeStyle = s.color;
          ctx.lineWidth = 1.3;
          ctx.beginPath();
          ctx.moveTo(pt.x, yTopPx);
          ctx.lineTo(pt.x, yBotPx);
          ctx.moveTo(pt.x - 3.2, yTopPx);
          ctx.lineTo(pt.x + 3.2, yTopPx);
          ctx.moveTo(pt.x - 3.2, yBotPx);
          ctx.lineTo(pt.x + 3.2, yBotPx);
          ctx.stroke();

          if (pt.isProjected) {
            ctx.fillStyle = "#ffffff";
            ctx.strokeStyle = s.color;
            ctx.lineWidth = 1.9;
            drawMarkerShape(ctx, s.shape, pt.x, py, 5.2);
            ctx.fill();
            ctx.stroke();
          } else {
            ctx.fillStyle = "#ffffff";
            drawMarkerShape(ctx, s.shape, pt.x, py, 5.5);
            ctx.fill();

            ctx.fillStyle = s.color;
            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 1.0;
            drawMarkerShape(ctx, s.shape, pt.x, py, 4.4);
            ctx.fill();
            ctx.stroke();
          }
          ctx.restore();

          hitTargets.push({
            x: pt.x,
            y: py,
            r: 11,
            isRect: false,
            record: pt.rec
          });
        });
      });

      ctx.restore();

      ctx.strokeStyle = "#202124";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(padL, botY0, plotW, subH);

      ctx.save();
      ctx.fillStyle = "#202124";
      ctx.font = "500 10.5px 'Google Sans', sans-serif";
      ctx.textAlign = "center";
      ctx.translate(14, botY0 + subH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText("CPU Time / Round (s)", 0, 0);
      ctx.restore();

      cfg.xTicks.forEach((tk) => {
        const gx = cfg.mapX(tk.val, padL, plotW);
        if (gx >= padL - 2 && gx <= padL + plotW + 2) {
          ctx.strokeStyle = "#202124";
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(gx, botY0 + subH);
          ctx.lineTo(gx, botY0 + subH + 4);
          ctx.stroke();

          ctx.fillStyle = "#202124";
          ctx.font = "600 9.5px 'Google Sans', 'Space Mono', sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "top";
          ctx.fillText(tk.label, gx, botY0 + subH + 6);
        }
      });

      ctx.fillStyle = "#202124";
      ctx.font = "500 11px 'Google Sans', sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText(cfg.xLabel, padL + plotW / 2, H - 3);
    }

    function drawCcScaling(ctx, W, H) {
      const allDistances = [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23];
      const selectedDistances = allDistances.filter((d) => state.activeCodes.includes(`cc_d${d}`));
      const distances = selectedDistances.length > 0 ? selectedDistances : allDistances;
      const minD = Math.min(...distances);
      const maxD = Math.max(...distances);
      drawStackedDualPanel(ctx, W, H, {
        legendPos: "top-left",
        topTitle: (isLog) =>
          isLog
            ? "(a) Per-Logical LER per Round vs. Distance d (SI1000 p = 0.001 · [B], [G], [M], [R], [O], [E], [E*], [L])"
            : "(a) Logical Error Rate per Round vs. Distance d (SI1000 p = 0.001 · [B], [G], [M], [R], [O], [E], [E*], [L])",
        botTitle: "(b) Decode CPU Time per Round (seconds) vs. Distance d (Hollow + Dashed = <=64-Shot Timing Estimates at d>=15)",
        xLabel: `Code Distance d (Superdense Color Code Z-Memory, r = d, d=${minD}..${maxD})`,
        xTicks: distances.map((d) => ({ val: d, label: `d=${d}` })),
        getX: (rec) => Number(rec.d),
        mapX: (dVal, padL, plotW) => {
          const inset = 22;
          if (maxD === minD) return padL + plotW / 2;
          const t = (dVal - minD) / (maxD - minD);
          return padL + inset + t * (plotW - 2 * inset);
        },
        getRecordsForDecoder: (decId) => {
          const out = [];
          distances.forEach((d) => {
            const r = byKey[`cc_d${d}__${decId}`];
            if (r) out.push(r);
          });
          return out;
        }
      });
    }

    function drawBbPsweep(ctx, W, H) {
      const codeTag = state.bbCode || state.activeCodes[0] || "bb_d6";
      const codeRecs = getPsweepRecordsForCode(codeTag);
      const presentP = Array.from(new Set(codeRecs.map((r) => Number(r.p || 0.001))))
        .filter((pv) => pv >= 0.00095)
        .sort((a, b) => a - b);
      const defaultP = [0.001, 0.002, 0.003, 0.004, 0.005];
      const tickPVals = Array.from(new Set([...defaultP, ...presentP])).sort((a, b) => a - b);
      const minP = Math.min(...tickPVals) * 0.88;
      const maxP = Math.max(...tickPVals) * 1.12;

      const codeTitle =
        codeTag === "bb_d12_gross"
          ? "Gross [[144, 12, 12]] (d = 12, p = 1e-3..5e-3)"
          : "BB [[72, 12, 6]] (d = 6, p = 1e-3..5e-3)";

      const fmtP = (pVal) => {
        if (Math.abs(pVal - 0.001) < 1e-7) return "10⁻³";
        if (Math.abs(pVal - 0.002) < 1e-7) return "2×10⁻³";
        if (Math.abs(pVal - 0.003) < 1e-7) return "3×10⁻³";
        if (Math.abs(pVal - 0.004) < 1e-7) return "4×10⁻³";
        if (Math.abs(pVal - 0.005) < 1e-7) return "5×10⁻³";
        return String(pVal);
      };

      drawStackedDualPanel(ctx, W, H, {
        legendPos: "top-left",
        topTitle: (isLog) =>
          isLog
            ? `(a) Per-Logical LER per Round vs. Physical Error Rate p: ${codeTitle}`
            : `(a) Logical Error Rate per Round vs. Physical Error Rate p: ${codeTitle}`,
        botTitle: `(b) Decode CPU Time per Round (seconds) vs. Physical Error Rate p: ${codeTitle}`,
        xLabel: "Physical Error Rate p (SI1000 Circuit-Level Noise, 1e-3 to 5e-3, Log Scale)",
        xTicks: tickPVals.map((pv) => ({ val: pv, label: fmtP(pv) })),
        getX: (rec) => Number(rec.p || 0.001),
        mapX: (pVal, padL, plotW) => {
          const inset = 22;
          const clamped = Math.max(minP, Math.min(maxP, pVal));
          const t = (Math.log10(clamped) - Math.log10(minP)) / (Math.log10(maxP) - Math.log10(minP));
          return padL + inset + t * (plotW - 2 * inset);
        },
        getRecordsForDecoder: (decId) =>
          codeRecs.filter((r) => r.decoder_id === decId && Number(r.p || 0.001) >= 0.00095)
      });
    }

    function drawRoundSweep(ctx, W, H) {
      const decColors = { B: "#202124", M: "#1967D2", O: "#0284C7", E: "#008080", "E*": "#D97706" };
      const viewConfigs = getViewConfigs(dataset);
      const rsCfg = viewConfigs.round_sweep || {};
      const rsDecOrder = Array.isArray(rsCfg.decoders) ? rsCfg.decoders : ROUND_SWEEP_DEC_ORDER;
      const decList = rsDecOrder.filter((d) => state.activeDecoders.includes(d));
      if (decList.length === 0) return;
      const isLogical = state.yNorm === "per_logical";

      const rawGroups = Array.isArray(rsCfg.groups) ? rsCfg.groups : [];
      const groups = rawGroups
        .map((g) => ({
          label: g.label,
          rounds: Array.isArray(g.rounds)
            ? g.rounds.filter((r) => state.activeCodes.length === 0 || state.activeCodes.includes(r.tag))
            : []
        }))
        .filter((g) => g.rounds.length > 0);
      if (groups.length === 0) return;

      const maxLabelLines = Math.max(2, ...groups.map((g) => String(g.label || "").split("\n").length));
      const padL = 68;
      const padR = 24;
      const padT = 38;
      const padB = maxLabelLines >= 3 ? 64 : 56;
      const gapMid = 64;
      const panelW = Math.max(120, (W - padL - padR - gapMid) / 2);
      const plotH = Math.max(120, H - padT - padB);

      function shotLerInfo(rec) {
        if (!rec || !(rec.num_shots > 0)) return null;
        const n = Number(rec.num_shots);
        const k = Math.max(1, Number(rec.k || 1));
        const e = getErrCount(rec);
        const toPerLogical = (pBlk) => (isLogical ? 1 - Math.pow(Math.max(0, 1 - pBlk), 1 / k) : pBlk);
        if (e <= 0) {
          const ub = toPerLogical(1 - Math.pow(0.05, 1 / n));
          const ubPct = ub * 100;
          const ubLbl = ubPct >= 0.01 ? `<${ubPct.toFixed(3)}%` : `<${ub.toExponential(1)}`;
          return { val: ub, ub: true, sig: 0, label: ubLbl };
        }
        const pBlk = e / n;
        const p = toPerLogical(pBlk);
        const sigBlk = Math.sqrt((pBlk * (1 - pBlk)) / n);
        const sig = isLogical ? sigBlk / k : sigBlk;
        const pct = p * 100;
        const lbl =
          pct >= 10
            ? `${pct.toFixed(1)}%`
            : pct >= 0.1
            ? `${pct.toFixed(2)}%`
            : pct >= 0.01
            ? `${pct.toFixed(3)}%`
            : p.toExponential(1);
        return { val: p, ub: false, sig, label: lbl };
      }

      const lerVals = [];
      const timeVals = [];
      groups.forEach((g) => {
        g.bars = [];
        const multiRoundInGroup = g.rounds.length > 1 || new Set(g.rounds.map((x) => x.rLabel)).size > 1;
        g.rounds.forEach((rnd) => {
          const availDecs = decList.filter((dId) => byKey[`${rnd.tag}__${dId}`]);
          availDecs.forEach((dId) => {
            const rec = byKey[`${rnd.tag}__${dId}`];
            const lerInfo = shotLerInfo(rec);
            if (lerInfo) lerVals.push(lerInfo.val);
            if (rec && rec.time_per_shot > 0) timeVals.push(rec.time_per_shot);
            const barLabel = multiRoundInGroup
              ? (decList.length > 1 ? `${rnd.rLabel}[${dId}]` : rnd.rLabel)
              : `[${dId}]`;
            g.bars.push({
              tag: rnd.tag,
              rLabel: barLabel,
              dId,
              color: decColors[dId] || "#008080",
              rec,
              lerInfo
            });
          });
        });
      });

      const minLer = lerVals.length > 0 ? Math.min(...lerVals) * 0.35 : 1e-4;
      const maxLer = 1.0;
      const mapLerY = (v) => {
        const c = Math.max(minLer, Math.min(maxLer, v));
        return padT + plotH - ((Math.log10(c) - Math.log10(minLer)) / (Math.log10(maxLer) - Math.log10(minLer))) * plotH;
      };

      const minTime = timeVals.length > 0 ? Math.min(...timeVals) * 0.35 : 1e-4;
      const maxTime = timeVals.length > 0 ? Math.max(...timeVals) * 2.8 : 10.0;
      const mapTimeY = (v) => {
        const c = Math.max(minTime, Math.min(maxTime, v));
        return padT + plotH - ((Math.log10(c) - Math.log10(minTime)) / (Math.log10(maxTime) - Math.log10(minTime))) * plotH;
      };

      const decTitle = decList.map((d) => `[${d}]`).join(", ");
      const panels = [
        {
          x0: padL,
          title: isLogical
            ? `(a) Per-Logical LER per Shot (÷k · ${decTitle})`
            : `(a) Block LER per Shot (p_shot · ${decTitle})`,
          yLabel: isLogical ? "Per-Logical LER per Shot (÷k)" : "Block LER per Shot",
          minY: minLer,
          maxY: maxLer,
          mapY: mapLerY,
          isTime: false
        },
        {
          x0: padL + panelW + gapMid,
          title: `(b) Decode CPU Time per Shot (${decTitle})`,
          yLabel: "Decode CPU Time per Shot",
          minY: minTime,
          maxY: maxTime,
          mapY: mapTimeY,
          isTime: true
        }
      ];

      const groupW = panelW / groups.length;

      panels.forEach((pan) => {
        ctx.fillStyle = "#202124";
        ctx.font = "600 11.2px 'Google Sans', sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "bottom";
        ctx.fillText(pan.title, pan.x0, padT - 6);

        // Y grid & labels
        for (let e = Math.floor(Math.log10(pan.minY)); e <= Math.ceil(Math.log10(pan.maxY)); e++) {
          const val = Math.pow(10, e);
          const gy = pan.mapY(val);
          if (gy >= padT + 2 && gy <= padT + plotH - 2) {
            ctx.strokeStyle = "#ebecef";
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(pan.x0, gy);
            ctx.lineTo(pan.x0 + panelW, gy);
            ctx.stroke();

            ctx.fillStyle = "#3c4043";
            ctx.font = "500 9.5px 'Google Sans', 'Space Mono', sans-serif";
            ctx.textAlign = "right";
            ctx.textBaseline = "middle";
            ctx.fillText(pan.isTime ? formatTime(val) : `${(val * 100 >= 1 ? (val * 100).toFixed(0) : `10^${e}`)}${val * 100 >= 1 ? "%" : ""}`, pan.x0 - 6, gy);
          }
        }

        // Grouped bars
        groups.forEach((g, gIdx) => {
          const gcx = pan.x0 + groupW * (gIdx + 0.5);
          const nb = Math.max(1, g.bars.length);
          const barW = Math.min(32, (groupW * 0.82) / nb);
          const barGap = Math.max(3, Math.min(7, barW * 0.22));
          const totalW = g.bars.length * barW + Math.max(0, g.bars.length - 1) * barGap;
          const startX = gcx - totalW / 2;

          g.bars.forEach((b, bIdx) => {
            const rec = b.rec;
            if (!rec) return;
            const bx = startX + bIdx * (barW + barGap);
            const val = pan.isTime ? rec.time_per_shot : b.lerInfo ? b.lerInfo.val : 0;
            if (!(val > 0)) return;
            const yTop = pan.mapY(val);
            const yBot = padT + plotH;
            const bh = Math.max(2, yBot - yTop);
            const isUb = !pan.isTime && b.lerInfo && b.lerInfo.ub;

            ctx.save();
            if (isUb) {
              ctx.fillStyle = hexToRgba(b.color, 0.16);
              ctx.fillRect(bx, yTop, barW, bh);
              ctx.strokeStyle = b.color;
              ctx.lineWidth = 1.6;
              ctx.setLineDash([4, 3]);
              ctx.strokeRect(bx, yTop, barW, bh);
            } else {
              ctx.fillStyle = b.color;
              ctx.fillRect(bx, yTop, barW, bh);
              ctx.strokeStyle = "#ffffff";
              ctx.lineWidth = 1.0;
              ctx.strokeRect(bx, yTop, barW, bh);
            }
            ctx.restore();

            if (!pan.isTime && b.lerInfo && !b.lerInfo.ub && b.lerInfo.sig > 0) {
              const yLo = pan.mapY(Math.max(pan.minY, val - b.lerInfo.sig));
              const yHi = pan.mapY(Math.min(pan.maxY, val + b.lerInfo.sig));
              ctx.strokeStyle = "#111827";
              ctx.lineWidth = 1.2;
              ctx.beginPath();
              ctx.moveTo(bx + barW / 2, yLo);
              ctx.lineTo(bx + barW / 2, yHi);
              ctx.moveTo(bx + barW / 2 - 3, yLo);
              ctx.lineTo(bx + barW / 2 + 3, yLo);
              ctx.moveTo(bx + barW / 2 - 3, yHi);
              ctx.lineTo(bx + barW / 2 + 3, yHi);
              ctx.stroke();
            }

            ctx.fillStyle = "#334155";
            ctx.font = groups.length * decList.length > 18 ? "600 6.8px 'Google Sans', sans-serif" : "600 7.6px 'Google Sans', sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "top";
            ctx.fillText(b.rLabel, bx + barW / 2, yBot + 4);

            const valLabel = pan.isTime ? formatTime(val) : b.lerInfo.label;
            ctx.fillStyle = b.color;
            ctx.font = groups.length * decList.length > 18 ? "600 6.6px 'Google Sans', 'Space Mono', sans-serif" : "600 7.8px 'Google Sans', 'Space Mono', sans-serif";
            ctx.textBaseline = "bottom";
            ctx.fillText(valLabel, bx + barW / 2, Math.max(padT + 12, yTop - 3));

            hitTargets.push({
              isRect: true,
              x: bx + barW / 2,
              y: yTop + bh / 2,
              w: barW,
              h: bh,
              record: rec
            });
          });

          const lines = g.label.split("\n");
          ctx.fillStyle = "#202124";
          ctx.font = groups.length > 5 ? "600 8.2px 'Google Sans', sans-serif" : "600 9.2px 'Google Sans', sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "top";
          lines.forEach((ln, lIdx) => {
            ctx.fillText(ln, gcx, padT + plotH + 17 + lIdx * 10);
          });
        });

        ctx.strokeStyle = "#202124";
        ctx.lineWidth = 1.25;
        ctx.strokeRect(pan.x0, padT, panelW, plotH);

        ctx.save();
        ctx.fillStyle = "#202124";
        ctx.font = "500 10.5px 'Google Sans', sans-serif";
        ctx.textAlign = "center";
        ctx.translate(pan.x0 - 48, padT + plotH / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.textBaseline = "middle";
        ctx.fillText(pan.yLabel, 0, 0);
        ctx.restore();
      });
    }

    function draw() {
      const rect = canvasWrap.getBoundingClientRect();
      const W = Math.max(320, Math.floor(rect.width || 640));
      const H = Math.max(220, Math.floor(rect.height || 400));
      const dpr = window.devicePixelRatio || 1;
      canvas.width = W * dpr;
      canvas.height = H * dpr;

      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);

      hitTargets = [];
      if (state.mode === "cc_scaling") {
        drawCcScaling(ctx, W, H);
      } else if (state.mode === "bb_psweep") {
        drawBbPsweep(ctx, W, H);
      } else if (state.mode === "tradeoff") {
        drawTradeoff(ctx, W, H);
      } else if (state.mode === "round_sweep") {
        drawRoundSweep(ctx, W, H);
      } else if (state.mode === "size_scaling") {
        drawSizeScaling(ctx, W, H);
      } else {
        drawStageBreakdown(ctx, W, H);
      }
    }

    let isDragging = false;
    let dragStartX = 0;
    let dragStartY = 0;

    function onMouseDown(e) {
      isDragging = true;
      dragStartX = e.clientX - state.panX;
      dragStartY = e.clientY - state.panY;
    }

    function onMouseUp() {
      isDragging = false;
    }

    canvas.addEventListener("mousedown", onMouseDown);
    window.addEventListener("mouseup", onMouseUp);

    canvas.addEventListener("mousemove", (e) => {
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;

      if (isDragging && state.mode === "tradeoff") {
        state.panX = e.clientX - dragStartX;
        state.panY = e.clientY - dragStartY;
        renderToolbar();
        draw();
        return;
      }

      let found = null;
      for (let i = hitTargets.length - 1; i >= 0; i--) {
        const t = hitTargets[i];
        if (t.isRect) {
          if (Math.abs(mx - t.x) <= t.w / 2 + 3 && Math.abs(my - t.y) <= t.h / 2) {
            found = t.record;
            break;
          }
        } else {
          if (Math.hypot(mx - t.x, my - t.y) <= t.r) {
            found = t.record;
            break;
          }
        }
      }

      if (!found) {
        tooltip.style.display = "none";
        return;
      }

      const r = found;
      const pf = (v, nd) => (v === null || v === undefined ? "n/a" : `${v.toFixed(nd)}%`);
      const speedupStr = r.speedup_vs_B
        ? `${r.speedup_vs_B}x vs [B]` + (r.speedup_vs_G ? ` (${r.speedup_vs_G}x vs [G])` : "")
        : "n/a";
      const lerStr = r.projected
        ? "projected (timing only)"
        : r.timing_only
        ? `timing probe only (0/${r.num_shots} err)`
        : r.reference_only
        ? `${formatSci(r.ler)} (reference)`
        : r.ler_upper_bound
        ? `< ${formatSci(r.ler)} (95% upper bound)`
        : `${formatSci(r.ler)} ± ${formatSci(r.ler_1sigma, 1)}`;
      const shotsStr = r.projected
        ? "Projected"
        : r.reference_only
        ? "n/a (reference)"
        : Number(r.num_shots || 0).toLocaleString();
      const perLogStr = r.projected || r.timing_only
        ? "n/a"
        : (r.ler_upper_bound ? "< " : "") + formatSci(r.ler_per_logical) + ` (k=${r.k})`;
      const timeStr = r.time_per_shot
        ? `${formatTime(r.time_per_shot)} (${formatTime(r.time_per_round)}/rnd)`
        : r.gpu_serial_mean_us
        ? `Serial: ${r.gpu_serial_mean_us.toFixed(1)} µs · Batched: ${(r.gpu_batched_total_us_per_shot || r.gpu_batched_us_per_shot).toFixed(1)} µs (${r.gpu || "GPU"})`
        : "n/a";
      const timeLabel = r.gpu_serial_mean_us ? "GPU Time / Shot:" : "CPU Time / Shot:";
      const hasStages = r.stage1_bp_shots_pct !== null && r.stage1_bp_shots_pct !== undefined;
      const hasStage23 = r.stage2_shots_pct !== null && r.stage2_shots_pct !== undefined;
      const stageRows = hasStages
        ? (hasStage23
            ? `
          <span class="tviz-tooltip-key">Shots S1BP/OSD/S2/S3:</span>
          <span class="tviz-tooltip-val">${pf(r.stage1_bp_shots_pct, 1)} / ${pf(r.stage1_osd_shots_pct, 1)} / ${pf(r.stage2_shots_pct, 2)} / ${pf(r.stage3_shots_pct || 0, 2)}</span>
          <span class="tviz-tooltip-key">CPU S1BP/OSD/S2/S3:</span>
          <span class="tviz-tooltip-val">${pf(r.stage1_bp_cpu_pct, 1)} / ${pf(r.stage1_osd_cpu_pct, 1)} / ${pf(r.stage2_cpu_pct, 1)} / ${pf(r.stage3_cpu_pct || 0, 1)}</span>`
            : `
          <span class="tviz-tooltip-key">Shots BP / OSD:</span>
          <span class="tviz-tooltip-val">${pf(r.stage1_bp_shots_pct, 1)} / ${pf(r.stage1_osd_shots_pct, 1)}</span>
          <span class="tviz-tooltip-key">CPU BP / OSD:</span>
          <span class="tviz-tooltip-val">${pf(r.stage1_bp_cpu_pct, 1)} / ${pf(r.stage1_osd_cpu_pct, 1)}</span>`)
        : "";

      tooltip.innerHTML = `
        <div class="tviz-tooltip-title">${r.title_label || r.label} · ${r.decoder_short || r.decoder_label}</div>
        <div class="tviz-tooltip-grid">
          <span class="tviz-tooltip-key">Physical Noise p:</span>
          <span class="tviz-tooltip-val">${r.p || 0.001} (d=${r.d || "n/a"}, r=${r.r || "n/a"})</span>
          <span class="tviz-tooltip-key">Sampled Shots:</span>
          <span class="tviz-tooltip-val">${shotsStr}</span>
          <span class="tviz-tooltip-key">Block LER / Rnd:</span>
          <span class="tviz-tooltip-val">${lerStr}</span>
          <span class="tviz-tooltip-key">Per-Logical LER:</span>
          <span class="tviz-tooltip-val">${perLogStr}</span>
          <span class="tviz-tooltip-key">${timeLabel}</span>
          <span class="tviz-tooltip-val">${timeStr}</span>
          ${speedupStr !== "n/a" ? `<span class="tviz-tooltip-key">Speedup:</span><span class="tviz-tooltip-val" style="color:#4ade80;font-weight:700;">${speedupStr}</span>` : ""}${stageRows}
          <span class="tviz-tooltip-key">Source:</span>
          <span class="tviz-tooltip-val">${r.json_source || r.source}</span>
        </div>
        <div class="tviz-tooltip-cli">$ ${r.command_line || r.preset || "n/a"}</div>
      `;
      tooltip.style.display = "block";
      const tx = Math.min(rect.width - 345, Math.max(8, mx + 14));
      const ty = Math.min(rect.height - 195, Math.max(8, my - 14));
      tooltip.style.left = `${tx}px`;
      tooltip.style.top = `${ty}px`;
    });

    canvas.addEventListener("mouseleave", () => {
      tooltip.style.display = "none";
    });

    canvas.addEventListener(
      "wheel",
      (e) => {
        if (state.mode !== "tradeoff") return;
        e.preventDefault();
        const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
        state.zoom = Math.max(0.6, Math.min(6.0, state.zoom * factor));
        renderToolbar();
        draw();
      },
      { passive: false }
    );

    const onResize = () => draw();
    window.addEventListener("resize", onResize);
    let resizeObs = null;
    if (typeof ResizeObserver === "function") {
      resizeObs = new ResizeObserver(() => draw());
      resizeObs.observe(canvasWrap);
    }

    renderToolbar();
    notifyStateChange();
    const initTimer = setTimeout(draw, 10);

    return {
      cleanup: function () {
        clearTimeout(initTimer);
        window.removeEventListener("mouseup", onMouseUp);
        window.removeEventListener("resize", onResize);
        if (resizeObs) resizeObs.disconnect();
      }
    };
  }

  window.TesseractPlotWidget = {
    mount: mountVizPlot
  };
  window.TesseractViz = window.TesseractViz || {};
  window.TesseractViz["viz_plot"] = mountVizPlot;

  if (window.SlideEngine && typeof window.SlideEngine.registerAnimation === "function") {
    window.SlideEngine.registerAnimation("viz_plot", mountVizPlot);
  }
  document.addEventListener("DOMContentLoaded", () => {
    if (window.SlideEngine && typeof window.SlideEngine.registerAnimation === "function") {
      window.SlideEngine.registerAnimation("viz_plot", mountVizPlot);
    }
  });
})();
