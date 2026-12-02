/* ==========================================================================
   Module: oplus_funnel_widget
   Interactive [E*] BP-EOSD* Three-Stage Shot Funnel & Stage Share Explorer
   for benchmarking/viz/explorer.html.

   Reads telemetry records dynamically from window.TESSERACT_VIZ_DATASETS so
   the tab adapts automatically across public-only and full datasets.
   ========================================================================== */

(function () {
  const MAX_MONO_RREF_BYTES = 4 * 1024 * 1024;
  const COLORS = {
    s1bp: "#10b981",
    s1osd: "#3b82f6",
    s2: "#f59e0b",
    s3: "#ef4444",
    slate: "#64748b",
  };

  function ensureStyles() {
    if (document.getElementById("tesseract-oplus-funnel-styles")) return;
    const style = document.createElement("style");
    style.id = "tesseract-oplus-funnel-styles";
    style.textContent = `
      .ofun-root {
        width: 100%;
        height: 100%;
        overflow-y: auto;
        display: flex;
        flex-direction: column;
        gap: 10px;
        padding: 10px 14px;
        color: #1e293b;
        background: #ffffff;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        box-sizing: border-box;
      }
      .ofun-toolbar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        padding-bottom: 8px;
        border-bottom: 1px solid #e2e8f0;
      }
      .ofun-filter-group {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 5px;
      }
      .ofun-label {
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748b;
        margin-right: 2px;
      }
      .ofun-pill {
        padding: 4px 9px;
        border-radius: 6px;
        border: 1px solid #cbd5e1;
        background: #f8fafc;
        color: #475569;
        font-size: 12px;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.12s ease;
      }
      .ofun-pill:hover {
        border-color: #2563eb;
        color: #0f172a;
      }
      .ofun-pill.active {
        background: #1d4ed8;
        border-color: #1d4ed8;
        color: #ffffff;
      }
      .ofun-pill.mono-dot::before {
        content: "";
        display: inline-block;
        width: 6px;
        height: 6px;
        border-radius: 50%;
        margin-right: 5px;
        vertical-align: middle;
        background: #10b981;
      }
      .ofun-pill.split-dot::before {
        content: "";
        display: inline-block;
        width: 6px;
        height: 6px;
        border-radius: 50%;
        margin-right: 5px;
        vertical-align: middle;
        background: #3b82f6;
      }
      .ofun-pill.active.mono-dot::before,
      .ofun-pill.active.split-dot::before {
        background: #fde047;
      }
      .ofun-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 5px;
      }
      .ofun-stats-strip {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        padding: 8px 12px;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        font-size: 12px;
      }
      .ofun-title {
        font-size: 14px;
        font-weight: 700;
        color: #0f172a;
      }
      .ofun-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        font-weight: 600;
        padding: 2px 7px;
        border-radius: 5px;
        border: 1px solid #cbd5e1;
        background: #ffffff;
        color: #334155;
      }
      .ofun-badge.mono {
        border-color: #a7f3d0;
        background: #ecfdf5;
        color: #065f46;
      }
      .ofun-badge.split {
        border-color: #bfdbfe;
        background: #eff6ff;
        color: #1e40af;
      }
      .ofun-metrics {
        display: flex;
        flex-wrap: wrap;
        gap: 14px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        color: #475569;
      }
      .ofun-metrics strong {
        color: #0f172a;
      }
      .ofun-metrics strong.gain {
        color: #047857;
      }
      .ofun-funnel-card {
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        background: #ffffff;
        padding: 10px 12px;
      }
      .ofun-funnel-card svg {
        width: 100%;
        height: auto;
        max-height: 225px;
        display: block;
      }
      .ofun-bars-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 12px;
      }
      @media (max-width: 760px) {
        .ofun-bars-grid {
          grid-template-columns: 1fr;
        }
      }
      .ofun-bar-card {
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 8px 11px;
        background: #f8fafc;
        font-size: 12px;
      }
      .ofun-bar-head {
        display: flex;
        justify-content: space-between;
        margin-bottom: 5px;
        font-weight: 600;
        color: #1e293b;
      }
      .ofun-bar-track {
        height: 15px;
        width: 100%;
        border-radius: 4px;
        overflow: hidden;
        display: flex;
        border: 1px solid #cbd5e1;
        background: #e2e8f0;
      }
      .ofun-legend {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        font-size: 12px;
        color: #475569;
      }
      .ofun-legend-items {
        display: flex;
        flex-wrap: wrap;
        gap: 12px;
      }
      .ofun-swatch {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 2px;
        margin-right: 4px;
        vertical-align: middle;
      }
      .ofun-table-wrap {
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        overflow: hidden;
      }
      .ofun-row {
        width: 100%;
        border: none;
        border-bottom: 1px solid #f1f5f9;
        background: #ffffff;
        padding: 6px 10px;
        display: grid;
        grid-template-columns: 185px 100px minmax(140px, 1fr) 68px 68px 72px 72px 74px;
        align-items: center;
        gap: 8px;
        font-size: 12px;
        text-align: left;
        cursor: pointer;
        color: #1e293b;
      }
      .ofun-row:last-child {
        border-bottom: none;
      }
      .ofun-row.head {
        background: #f8fafc;
        font-size: 11px;
        font-weight: 700;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        cursor: default;
        border-bottom: 1px solid #e2e8f0;
      }
      .ofun-row:not(.head):hover {
        background: #f1f5f9;
      }
      .ofun-row.active {
        background: #eff6ff;
        outline: 1.5px solid #2563eb;
        outline-offset: -1.5px;
      }
      .ofun-mono-num {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        text-align: right;
      }
      .ofun-mini-track {
        height: 11px;
        width: 100%;
        border-radius: 3px;
        overflow: hidden;
        display: flex;
        border: 1px solid #cbd5e1;
      }
      .ofun-rule-note {
        padding: 7px 11px;
        border-radius: 7px;
        border: 1px solid #e2e8f0;
        background: #f8fafc;
        font-size: 12px;
        color: #334155;
        line-height: 1.4;
      }
    `;
    document.head.appendChild(style);
  }

  function computeRrefMb(numDetectors) {
    if (!numDetectors || numDetectors <= 0) return null;
    const words = Math.ceil(numDetectors / 64);
    return (numDetectors * words * 8) / (1024 * 1024);
  }

  function formatRref(mb) {
    if (mb === null || mb === undefined) return "--";
    if (mb < 0.01) return "<0.01 MiB";
    if (mb < 10) return mb.toFixed(2) + " MiB";
    return mb.toFixed(1) + " MiB";
  }

  function fmtNum(n) {
    return typeof n === "number" && isFinite(n) ? Math.round(n).toLocaleString() : "--";
  }

  function fmtGain(oRec, opRec) {
    if (!oRec || !opRec) return "--";
    if (oRec.ler_upper_bound || opRec.ler_upper_bound) {
      return `${oRec.num_errors}/${opRec.num_errors} err`;
    }
    if (opRec.ler > 0 && oRec.ler > 0) {
      return (oRec.ler / opRec.ler).toFixed(2) + "x";
    }
    return "--";
  }

  function fmtCost(oRec, opRec) {
    if (!oRec || !opRec || !(oRec.time_per_round > 0) || !(opRec.time_per_round > 0)) {
      return "--";
    }
    return (opRec.time_per_round / oRec.time_per_round).toFixed(2) + "x";
  }

  function buildTelemetryRows(dataset) {
    const records = Array.isArray(dataset.records) ? dataset.records : [];
    const circuits = dataset.circuits || {};
    const oMap = {};
    records.forEach((r) => {
      if (r && r.decoder_id === "E") {
        oMap[`${r.tag}__${r.p}`] = r;
      }
    });

    const seen = {};
    const rows = [];
    records.forEach((r) => {
      if (!r || r.decoder_id !== "E*") return;
      if (r.stage1_bp_shots_pct === null || r.stage1_bp_shots_pct === undefined) return;
      const key = `${r.tag}__${r.p}`;
      if (seen[key]) return;
      seen[key] = true;

      const oRec = oMap[key] || null;
      const meta = circuits[r.tag] || {};
      const dets = r.num_detectors || meta.num_detectors || 0;
      const rrefBytes = dets > 0 ? dets * Math.ceil(dets / 64) * 8 : 0;
      const rrefMb = computeRrefMb(dets);
      const allowMono = rrefBytes > 0 ? rrefBytes <= MAX_MONO_RREF_BYTES : true;
      const fam = String(r.family || meta.family || "other").toLowerCase();
      const shortBase = meta.short_label || (r.base_tag && circuits[r.base_tag] && circuits[r.base_tag].short_label) || r.label || r.tag;
      const fullLbl = r.title_label || meta.title_label || shortBase;
      const isPsweep = r.p !== 0.001 || (r.base_tag && r.base_tag !== r.tag);
      const chipLabel = (isPsweep && String(shortBase).indexOf("p=") === -1)
        ? `${shortBase} (p=${r.p})`
        : shortBase;

      rows.push({
        id: key,
        tag: r.tag,
        baseTag: r.base_tag || r.tag,
        p: r.p,
        isPsweep,
        family: fam,
        label: chipLabel,
        fullLabel: dets > 0 ? `${fullLbl} (M=${dets.toLocaleString()})` : fullLbl,
        dets,
        rrefMb,
        allowMono,
        shots: r.num_shots || r.telemetry_num_shots || 0,
        telemShots: r.telemetry_num_shots || r.num_shots || 0,
        errO: oRec ? oRec.num_errors : null,
        errOp: r.num_errors,
        shotsO: oRec ? oRec.num_shots : null,
        s1bp: Number(r.stage1_bp_shots_pct || 0),
        s1osd: Number(r.stage1_osd_shots_pct || 0),
        s2: Number(r.stage2_shots_pct || 0),
        s3: Number(r.stage3_shots_pct || 0),
        cpu: [
          Number(r.stage1_bp_cpu_pct || 0),
          Number(r.stage1_osd_cpu_pct || 0),
          Number(r.stage2_cpu_pct || 0),
          Number(r.stage3_cpu_pct || 0),
        ],
        gain: fmtGain(oRec, r),
        cost: fmtCost(oRec, r),
        d: r.d || meta.d || 0,
        r: r.r || meta.r || 0,
        iter: r.iter || meta.iter || 0,
      });
    });

    const familyOrder = { cc: 1, bb: 2, mitten: 3 };
    rows.sort((a, b) => {
      const fa = familyOrder[a.family] || 99;
      const fb = familyOrder[b.family] || 99;
      if (fa !== fb) return fa - fb;
      if (a.family !== b.family) return a.family.localeCompare(b.family);
      if (a.isPsweep !== b.isPsweep) return a.isPsweep ? 1 : -1;
      if (a.r !== b.r) return a.r - b.r;
      if (a.d !== b.d) return a.d - b.d;
      if (a.iter !== b.iter) return a.iter - b.iter;
      if (a.p !== b.p) return a.p - b.p;
      return a.tag.localeCompare(b.tag);
    });
    return rows;
  }

  function ribbon(x0, y0t, y0b, x1, y1t, y1b, color, opacity) {
    const mx = (x0 + x1) * 0.5;
    return `<path d="M ${x0} ${y0t} C ${mx} ${y0t}, ${mx} ${y1t}, ${x1} ${y1t} L ${x1} ${y1b} C ${mx} ${y1b}, ${mx} ${y0b}, ${x0} ${y0b} Z" fill="${color}" fill-opacity="${opacity}" />`;
  }

  function renderFunnelSvg(svgEl, row) {
    const maxH = 88;
    const topY = 44;
    const s2In = Math.max(0, row.s2 + row.s3);

    const hS1BP = row.s1bp > 0 ? Math.max(4, (row.s1bp / 100) * maxH) : 0;
    const hS1OSD = row.s1osd > 0 ? Math.max(4, (row.s1osd / 100) * maxH) : 0;
    const hS2In = s2In > 0 ? Math.max(6, (s2In / 100) * maxH) : 0;

    const rawSum1 = hS1BP + hS1OSD + hS2In;
    const scale1 = rawSum1 > 0 ? maxH / rawSum1 : 1;
    const aBP = hS1BP * scale1;
    const aOSD = hS1OSD * scale1;
    const aS2 = hS2In * scale1;

    const y0 = topY;
    const y1 = y0 + aBP;
    const y2 = y1 + aOSD;
    const y3 = y2 + aS2;

    const x0 = 14, w0 = 14;
    const x1 = 136, w1 = 22;
    const x2 = 450, w2 = 22;
    const x3 = 684, w3 = 20;

    const s2H = s2In > 0 ? Math.max(20, aS2 * 0.85) : 14;
    const s2Y = 152 - s2H;
    const s3Frac = s2In > 0 ? row.s3 / s2In : 0;
    const s3H = row.s3 > 0 ? Math.max(4.5, s2H * s3Frac) : 2.5;
    const s2ExitH = Math.max(4, s2H - s3H);

    const s1Title = row.allowMono ? "Gate: lc != 0 -> S2" : "Gate: lc == 1 -> S2";
    const s2Title = row.allowMono ? "Stage 2: Mono O16" : "Stage 2: 2-Pass O30";
    const s3Title = row.allowMono ? "S3: Mono A* -> 2P A*/O60" : "S3: 2P A* -> O60";

    const shotCount = (pct) => fmtNum((pct / 100) * row.telemShots);
    const parts = [];

    parts.push(`<rect x="${x0}" y="${y0}" width="${w0}" height="${maxH}" rx="2" fill="#94a3b8" stroke="#64748b" />`);
    parts.push(`<text x="${x0}" y="${y0 - 18}" font-size="12" font-weight="700" fill="#0f172a">All Shots</text>`);
    parts.push(`<text x="${x0}" y="${y0 - 5}" font-size="11" fill="#475569">100% (${fmtNum(row.telemShots)})</text>`);
    parts.push(ribbon(x0 + w0, y0, y3, x1, y0, y3, "#94a3b8", 0.28));

    parts.push(`<text x="${x1}" y="${y0 - 18}" font-size="12" font-weight="700" fill="#0f172a">Stage 1: Base [E]</text>`);
    parts.push(`<text x="${x1}" y="${y0 - 5}" font-size="11" fill="#475569">${s1Title}</text>`);
    if (aBP > 0) parts.push(`<rect x="${x1}" y="${y0}" width="${w1}" height="${aBP}" fill="${COLORS.s1bp}" />`);
    if (aOSD > 0) parts.push(`<rect x="${x1}" y="${y1}" width="${w1}" height="${aOSD}" fill="${COLORS.s1osd}" />`);
    if (aS2 > 0) parts.push(`<rect x="${x1}" y="${y2}" width="${w1}" height="${aS2}" fill="${COLORS.s2}" />`);
    parts.push(`<rect x="${x1}" y="${y0}" width="${w1}" height="${maxH}" rx="2" fill="none" stroke="#475569" />`);

    if (row.s1bp > 0) {
      const bpH = Math.min(22, Math.max(8, aBP * 0.45));
      parts.push(ribbon(x1 + w1, y0, y1, 256, 18, 18 + bpH, COLORS.s1bp, 0.42));
      parts.push(`<text x="262" y="${18 + bpH * 0.5 + 4}" font-size="12" font-weight="700" fill="#065f46">S1 BP Exit: ${row.s1bp.toFixed(2)}% (${shotCount(row.s1bp)})</text>`);
    } else {
      parts.push(`<text x="262" y="29" font-size="11.5" fill="#64748b">S1 BP Exit: 0.00%</text>`);
    }

    if (row.s1osd > 0) {
      const osdH = Math.min(22, Math.max(8, aOSD * 0.45));
      parts.push(ribbon(x1 + w1, y1, y2, 256, 48, 48 + osdH, COLORS.s1osd, 0.42));
      parts.push(`<text x="262" y="${48 + osdH * 0.5 + 4}" font-size="12" font-weight="700" fill="#1e40af">S1 OSD Exit: ${row.s1osd.toFixed(2)}% (${shotCount(row.s1osd)})</text>`);
    } else {
      parts.push(`<text x="262" y="58" font-size="11.5" fill="#64748b">S1 OSD Exit: 0.00% (${row.allowMono ? "escalated to S2" : "none"})</text>`);
    }

    if (s2In > 0) {
      parts.push(ribbon(x1 + w1, y2, y3, x2, s2Y, s2Y + s2H, COLORS.s2, 0.45));
      parts.push(`<text x="304" y="166" text-anchor="middle" font-size="11" font-weight="600" fill="#92400e">to Stage 2: ${s2In.toFixed(2)}% (${shotCount(s2In)} shots)</text>`);
    } else {
      parts.push(`<text x="304" y="166" text-anchor="middle" font-size="11" fill="#64748b">to Stage 2: 0.00% (0 suspects)</text>`);
    }

    parts.push(`<text x="${x2}" y="${s2Y - 18}" font-size="12" font-weight="700" fill="#0f172a">${s2Title}</text>`);
    parts.push(`<text x="${x2}" y="${s2Y - 5}" font-size="11" fill="#475569">${row.allowMono ? "dis12 || (lc==1 && m_lc==1)" : "Checks dis12"}</text>`);
    parts.push(`<rect x="${x2}" y="${s2Y}" width="${w2}" height="${s2ExitH}" fill="${COLORS.s2}" />`);
    parts.push(`<rect x="${x2}" y="${s2Y + s2ExitH}" width="${w2}" height="${s3H}" fill="${COLORS.s3}" />`);
    parts.push(`<rect x="${x2}" y="${s2Y}" width="${w2}" height="${s2H}" rx="2" fill="none" stroke="#475569" />`);

    const s2ExH = Math.min(20, Math.max(8, s2ExitH * 0.55));
    parts.push(ribbon(x2 + w2, s2Y, s2Y + s2ExitH, 540, 68, 68 + s2ExH, COLORS.s2, 0.42));
    parts.push(`<text x="546" y="${68 + s2ExH * 0.5 + 4}" font-size="12" font-weight="700" fill="#92400e">S2 Agree: ${row.s2.toFixed(3)}%</text>`);

    const s3BoxY = 122;
    const s3BoxH = 20;
    const s3Col = row.s3 > 0 ? COLORS.s3 : "#94a3b8";
    parts.push(ribbon(x2 + w2, s2Y + s2ExitH, s2Y + s2H, x3, s3BoxY, s3BoxY + Math.max(5, s3H), s3Col, row.s3 > 0 ? 0.72 : 0.35));
    parts.push(`<rect x="${x3}" y="${s3BoxY}" width="${w3}" height="${s3BoxH}" rx="2" fill="${s3Col}" stroke="#475569" />`);
    parts.push(`<text x="${x3 + w3 + 8}" y="${s3BoxY - 10}" font-size="12" font-weight="700" fill="#0f172a">${s3Title}</text>`);
    parts.push(`<text x="${x3 + w3 + 8}" y="${s3BoxY + 6}" font-size="12" font-weight="700" fill="${row.s3 > 0 ? "#b91c1c" : "#64748b"}">S3: ${row.s3.toFixed(3)}% (${shotCount(row.s3)})</text>`);
    parts.push(`<text x="${x3 + w3 + 8}" y="${s3BoxY + 21}" font-size="11" fill="#475569">CPU Share: ${row.cpu[3].toFixed(1)}%</text>`);

    svgEl.innerHTML = parts.join("");
  }

  function renderStackedBar(container, values) {
    const orderColors = [COLORS.s1bp, COLORS.s1osd, COLORS.s2, COLORS.s3];
    container.innerHTML = values
      .map((v, i) => {
        if (!(v > 0)) return "";
        const w = Math.max(v, 0.8);
        return `<div style="width:${w}%;background:${orderColors[i]}" title="${v.toFixed(3)}%"></div>`;
      })
      .join("");
  }

  function mountOplusFunnelWidget(container, props) {
    ensureStyles();
    const dataset = window.TESSERACT_VIZ_DATASETS || window.TESSERACT_DATASETS || {};
    const allRows = buildTelemetryRows(dataset);
    if (allRows.length === 0) {
      container.innerHTML = `<div style="padding:24px;color:#b91c1c;font-family:monospace;">No [E*] BP-EOSD* stage telemetry found in TESSERACT_VIZ_DATASETS.</div>`;
      return { cleanup() {} };
    }

    const families = ["all"].concat(Array.from(new Set(allRows.map((r) => r.family))));
    let scope = (props && props.scope === "all") ? "all" : "p001";
    let familyFilter = (props && props.family) ? String(props.family).toLowerCase() : "all";
    if (!families.includes(familyFilter)) familyFilter = "all";

    let selectedKey = null;
    if (props && props.code) {
      const targetP = props.p ? parseFloat(props.p) : null;
      const found = allRows.find((r) => r.tag === props.code && (targetP === null || r.p === targetP));
      if (found) {
        selectedKey = found.id;
        if (found.isPsweep) scope = "all";
      }
    }
    if (!selectedKey) {
      const pref = allRows.find((r) => r.tag === "mitten_d10" && !r.isPsweep) || allRows[0];
      selectedKey = pref.id;
    }

    container.innerHTML = `
      <div class="ofun-root">
        <div class="ofun-toolbar">
          <div class="ofun-filter-group" id="ofun-family-filters"></div>
          <div class="ofun-filter-group" id="ofun-scope-filters"></div>
        </div>
        <div class="ofun-chips" id="ofun-chips"></div>
        <div class="ofun-stats-strip">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span class="ofun-title" id="ofun-title"></span>
            <span class="ofun-badge" id="ofun-regime"></span>
          </div>
          <div class="ofun-metrics">
            <span>Telem. Shots: <strong id="ofun-shots"></strong></span>
            <span>Errors ([E] -> [E*]): <strong id="ofun-errs"></strong></span>
            <span>LER Gain: <strong class="gain" id="ofun-gain"></strong></span>
            <span>CPU Cost vs [E]: <strong id="ofun-cost"></strong></span>
          </div>
        </div>
        <div class="ofun-funnel-card">
          <svg id="ofun-svg" viewBox="0 0 860 172" role="img" aria-label="[E*] BP-EOSD* Three-Stage Shot Funnel"></svg>
        </div>
        <div class="ofun-bars-grid">
          <div class="ofun-bar-card">
            <div class="ofun-bar-head"><span>Shot Resolution Partition (100%)</span><span id="ofun-s3-callout" class="ofun-mono-num"></span></div>
            <div class="ofun-bar-track" id="ofun-shot-bar"></div>
          </div>
          <div class="ofun-bar-card">
            <div class="ofun-bar-head"><span>Decoder CPU Time Share (100%)</span><span id="ofun-cpu-callout" class="ofun-mono-num"></span></div>
            <div class="ofun-bar-track" id="ofun-cpu-bar"></div>
          </div>
        </div>
        <div class="ofun-rule-note" id="ofun-rule-note"></div>
        <div class="ofun-legend">
          <span style="font-weight:700;">All Telemetry Circuits (click any row to inspect funnel)</span>
          <div class="ofun-legend-items">
            <span><span class="ofun-swatch" style="background:${COLORS.s1bp}"></span>S1 BP</span>
            <span><span class="ofun-swatch" style="background:${COLORS.s1osd}"></span>S1 Ensemble OSD</span>
            <span><span class="ofun-swatch" style="background:${COLORS.s2}"></span>Stage 2 BP-EOSD</span>
            <span><span class="ofun-swatch" style="background:${COLORS.s3}"></span>Stage 3 (A* + O60)</span>
          </div>
        </div>
        <div class="ofun-table-wrap" id="ofun-table"></div>
      </div>
    `;

    const publicFamilyLabels = {
      all: "All Families",
      cc: "Color Codes",
      bb: "BB / Gross",
      mitten: "Mitten",
    };

    function formatFamilyLabel(f) {
      if (publicFamilyLabels[f]) return publicFamilyLabels[f];
      return String(f).split("_").map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(" ");
    }

    function notify(row) {
      if (props && typeof props.onStateChange === "function") {
        props.onStateChange({
          view: "oplus_funnel",
          code: row.tag,
          p: String(row.p),
          family: familyFilter !== "all" ? familyFilter : null,
          scope: scope !== "p001" ? scope : null,
          norm: "block",
        });
      }
    }

    function render() {
      const visible = allRows.filter((r) => {
        if (scope === "p001" && r.isPsweep) return false;
        if (familyFilter !== "all" && r.family !== familyFilter) return false;
        return true;
      });
      const list = visible.length > 0 ? visible : allRows;
      let active = list.find((r) => r.id === selectedKey) || list[0];
      selectedKey = active.id;

      // Family filter buttons
      const famEl = container.querySelector("#ofun-family-filters");
      famEl.innerHTML = `<span class="ofun-label">Family:</span>` + families.map((f) => {
        const lbl = formatFamilyLabel(f);
        return `<button class="ofun-pill${f === familyFilter ? " active" : ""}" data-fam="${f}">${lbl}</button>`;
      }).join("");
      famEl.querySelectorAll("button").forEach((b) => {
        b.onclick = () => { familyFilter = b.dataset.fam; render(); };
      });

      // Scope filter buttons
      const scopeEl = container.querySelector("#ofun-scope-filters");
      scopeEl.innerHTML = `<span class="ofun-label">Scope:</span>` +
        `<button class="ofun-pill${scope === "p001" ? " active" : ""}" data-scope="p001">Operating Noise (p=0.001)</button>` +
        `<button class="ofun-pill${scope === "all" ? " active" : ""}" data-scope="all">All Runs (incl. p-sweeps)</button>`;
      scopeEl.querySelectorAll("button").forEach((b) => {
        b.onclick = () => { scope = b.dataset.scope; render(); };
      });

      // Circuit selector chips
      const chipsEl = container.querySelector("#ofun-chips");
      chipsEl.innerHTML = list.map((r) => {
        const dotCls = r.allowMono ? "mono-dot" : "split-dot";
        return `<button class="ofun-pill ${dotCls}${r.id === active.id ? " active" : ""}" data-id="${r.id}">${r.label}</button>`;
      }).join("");
      chipsEl.querySelectorAll("button").forEach((b) => {
        b.onclick = () => { selectedKey = b.dataset.id; render(); };
      });

      // Stats header
      container.querySelector("#ofun-title").textContent = active.fullLabel;
      const badge = container.querySelector("#ofun-regime");
      badge.className = `ofun-badge ${active.allowMono ? "mono" : "split"}`;
      badge.textContent = `${formatRref(active.rrefMb)} dense RREF (${active.allowMono ? "allow_mono=true" : "allow_mono=false"})`;
      container.querySelector("#ofun-shots").textContent = fmtNum(active.telemShots);
      container.querySelector("#ofun-errs").textContent =
        active.errO !== null ? `${active.errO} -> ${active.errOp}` : String(active.errOp);
      container.querySelector("#ofun-gain").textContent = active.gain;
      container.querySelector("#ofun-cost").textContent = active.cost;

      // SVG & Dual Bars
      renderFunnelSvg(container.querySelector("#ofun-svg"), active);
      renderStackedBar(container.querySelector("#ofun-shot-bar"), [active.s1bp, active.s1osd, active.s2, active.s3]);
      renderStackedBar(container.querySelector("#ofun-cpu-bar"), active.cpu);
      container.querySelector("#ofun-s3-callout").textContent =
        `S1: ${(active.s1bp + active.s1osd).toFixed(2)}% | S2: ${active.s2.toFixed(2)}% | S3: ${active.s3.toFixed(3)}%`;
      container.querySelector("#ofun-cpu-callout").textContent =
        `S1: ${(active.cpu[0] + active.cpu[1]).toFixed(1)}% | S2: ${active.cpu[2].toFixed(1)}% | S3: ${active.cpu[3].toFixed(1)}%`;

      container.querySelector("#ofun-rule-note").innerHTML = active.allowMono
        ? `<strong>Monolithic-Enabled Path (&le; 4 MiB dense RREF):</strong> Stage 1 (BP-EOSD) flags every non-BP-converged shot (<code>lc != 0</code>). Stage 2 checks single-pass monolithic BP-EOSD (<code>max_iter&ge;20, O16/W2</code>), resolving ${(active.s2 / Math.max(1e-9, active.s2 + active.s3) * 100).toFixed(1)}% of suspects before Stage 3 cascades remaining disagreements/<code>lc==1</code> ambiguity to monolithic <code>TesseractDecoder</code> A* (<code>pqlimit=25k</code>) &rarr; two-pass A* (<code>50k</code>) &rarr; deep BP-EOSD (<code>O60</code>).`
        : `<strong>Large-DEM Two-Pass Path (&gt; 4 MiB dense RREF):</strong> Stage 1 (BP-EOSD) fast-exits confident ensemble OSD shots (<code>S1 OSD = ${active.s1osd.toFixed(2)}%</code>) and escalates only <code>lc == 1</code> near-ties. Stage 2 checks alternate-seed two-pass BP-EOSD (<code>max_iter&ge;40, O30/W2</code>), escalating only <code>dis12</code> disagreements to two-pass A* (<code>pqlimit=50k</code>) &rarr; deep BP-EOSD (<code>O60</code>).`;

      // Comparison rows table
      const tableEl = container.querySelector("#ofun-table");
      const headHtml = `<div class="ofun-row head">
        <span>Circuit</span><span>RREF / Path</span><span>Shot Funnel Partition</span>
        <span class="ofun-mono-num">S1 BP</span><span class="ofun-mono-num">S1 OSD</span>
        <span class="ofun-mono-num">Stage 2</span><span class="ofun-mono-num">Stage 3</span>
        <span class="ofun-mono-num">S3 CPU / Gain</span>
      </div>`;
      const bodyHtml = list.map((r) => {
        const segs = [r.s1bp, r.s1osd, r.s2, r.s3].map((v, idx) => {
          if (!(v > 0)) return "";
          const c = [COLORS.s1bp, COLORS.s1osd, COLORS.s2, COLORS.s3][idx];
          return `<div style="width:${Math.max(v, idx === 3 ? 1.5 : 0)}%;background:${c}"></div>`;
        }).join("");
        return `<button class="ofun-row${r.id === active.id ? " active" : ""}" data-id="${r.id}">
          <span style="font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${r.label}</span>
          <span style="font-family:monospace;font-size:11px;color:${r.allowMono ? "#065f46" : "#1e40af"};">${formatRref(r.rrefMb)}</span>
          <span class="ofun-mini-track">${segs}</span>
          <span class="ofun-mono-num">${r.s1bp.toFixed(1)}%</span>
          <span class="ofun-mono-num">${r.s1osd.toFixed(1)}%</span>
          <span class="ofun-mono-num">${r.s2.toFixed(2)}%</span>
          <span class="ofun-mono-num" style="font-weight:700;color:${r.s3 > 0 ? "#b91c1c" : "#64748b"};">${r.s3.toFixed(3)}%</span>
          <span class="ofun-mono-num">${r.cpu[3].toFixed(1)}% / ${r.gain}</span>
        </button>`;
      }).join("");
      tableEl.innerHTML = headHtml + bodyHtml;
      tableEl.querySelectorAll("button.ofun-row").forEach((b) => {
        b.onclick = () => { selectedKey = b.dataset.id; render(); };
      });

      notify(active);
    }

    render();
    return { cleanup() {} };
  }

  window.TesseractViz = window.TesseractViz || {};
  window.TesseractViz["oplus_funnel_widget"] = mountOplusFunnelWidget;
})();
