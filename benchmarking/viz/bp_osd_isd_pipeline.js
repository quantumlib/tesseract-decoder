/* ==========================================================================
   Animation Module: bp_osd_isd_pipeline
   Clean, Spacious Static 2D Mechanism Diagrams (with CLI Flags) +
   Multi-Circuit Public Ablation SVG Charts Separated into Four Visuals:
     - "bp_comp"  / "ablation_bp_comp"  (Slide 8):  BP Computational Optimizations (3 Steps A1..A3, 1 Plot: Speedup & ms/shot)
     - "bp_algo"  / "ablation_bp_algo"  (Slide 9):  BP Algorithmic Optimizations (3 Steps B1..B3, Dual Plot: BP Conv % & LER/round)
     - "osd_comp" / "ablation_osd_comp" (Slide 11): OSD Computational Optimizations (3 Steps C1..C3, 1 Plot: Log Speedup, 0.0% LER Loss)
     - "osd_algo" / "ablation_osd_algo" (Slide 12): OSD Algorithmic Optimizations (4 Steps D0..D3, LER/round & Error Reduction)
   Zero continuous animation, zero toggle buttons, zero alpha-ISD references.
   ========================================================================== */

(function () {
  /* ------------------------------------------------------------------------
     Public Flag-Verified Ablation Dataset (Synchronized with ablation_4circuits_results.json)
     Circuits:
       - cc_d11:     Superdense Color Code d=11, r=11, p=0.001
       - bb_d6:      Bivariate Bicycle [[72, 12, 6]], r=6, p=0.001
       - bb_d12:     Gross Code [[144, 12, 12]], r=12, p=0.002
       - mitten_d10: Mitten Code [[150, 30, 10]], r=10, p=0.001
     ------------------------------------------------------------------------ */
  /* BEGIN_ABLATION_DATA */
  const ABLATION_DATA = {
    "circuits": [
        {
            "id": "cc_d11",
            "label": "Color Code d=11",
            "shortLabel": "CC d=11",
            "sub": "d=11, r=11, p=0.001"
        },
        {
            "id": "bb_d6",
            "label": "BB ⟦72, 12, 6⟧",
            "shortLabel": "BB d=6",
            "sub": "r=6, p=0.001"
        },
        {
            "id": "bb_d12",
            "label": "Gross ⟦144, 12, 12⟧",
            "shortLabel": "Gross d=12",
            "sub": "r=12, p=0.002"
        },
        {
            "id": "mitten_d10",
            "label": "Mitten ⟦150, 30, 10⟧",
            "shortLabel": "Mitten d=10",
            "sub": "r=10, p=0.001"
        }
    ],
    "bp_comp": {
        "steps": [
            {
                "key": "A1",
                "name": "A1: Scalar Monolithic BP",
                "flag": "--no-multipass --no-bp-simd-batch",
                "color": "#64748B"
            },
            {
                "key": "A2",
                "name": "A2: +16-Lane AVX2 SIMD Batching",
                "flag": "--bp-simd-batch",
                "color": "#1967D2"
            },
            {
                "key": "A3",
                "name": "A3: +Multi-Pass DEM/Tanner Compression",
                "flag": "--multipass",
                "color": "#1E8E3E"
            }
        ],
        "byCircuit": {
            "cc_d11": [
                {
                    "speedup": 1.0,
                    "ms": 159.75
                },
                {
                    "speedup": 13.26,
                    "ms": 12.04
                },
                {
                    "speedup": 95.51,
                    "ms": 1.67
                }
            ],
            "bb_d6": [
                {
                    "speedup": 1.0,
                    "ms": 57.76
                },
                {
                    "speedup": 11.33,
                    "ms": 5.1
                },
                {
                    "speedup": 86.26,
                    "ms": 0.67
                }
            ],
            "bb_d12": [
                {
                    "speedup": 1.0,
                    "ms": 388.06
                },
                {
                    "speedup": 13.95,
                    "ms": 27.82
                },
                {
                    "speedup": 118.04,
                    "ms": 3.29
                }
            ],
            "mitten_d10": [
                {
                    "speedup": 1.0,
                    "ms": 658.49
                },
                {
                    "speedup": 13.71,
                    "ms": 48.04
                },
                {
                    "speedup": 126.45,
                    "ms": 5.21
                }
            ]
        }
    },
    "bp_algo": {
        "steps": [
            {
                "key": "B1",
                "name": "B1: Flooding + Unweighted",
                "flag": "--no-bp-serial --bp-reweight=none",
                "color": "#64748B"
            },
            {
                "key": "B2",
                "name": "B2: +Serial Check Schedule",
                "flag": "--bp-serial --bp-reweight=none",
                "color": "#1967D2"
            },
            {
                "key": "B3",
                "name": "B3: +Soft-Power Edge Reweighting",
                "flag": "--bp-serial --bp-reweight=soft",
                "color": "#1E8E3E"
            }
        ],
        "byCircuit": {
            "cc_d11": [
                {
                    "conv": 36.35,
                    "ler_gain": 1.0,
                    "ler_top": "1.00×",
                    "ler_str": "1.66e-5"
                },
                {
                    "conv": 41.24,
                    "ler_gain": 2.0,
                    "ler_top": "2.00×",
                    "ler_str": "8.32e-6"
                },
                {
                    "conv": 44.11,
                    "ler_gain": 6.0,
                    "ler_top": "6.00×",
                    "ler_str": "2.77e-6"
                }
            ],
            "bb_d6": [
                {
                    "conv": 73.23,
                    "ler_gain": 1.0,
                    "ler_top": "1.00×",
                    "ler_str": "2.34e-4"
                },
                {
                    "conv": 83.33,
                    "ler_gain": 0.88,
                    "ler_top": "0.88×",
                    "ler_str": "2.65e-4"
                },
                {
                    "conv": 83.37,
                    "ler_gain": 1.39,
                    "ler_top": "1.39×",
                    "ler_str": "1.68e-4"
                }
            ],
            "bb_d12": [
                {
                    "conv": 5.64,
                    "ler_gain": 1.0,
                    "ler_top": "1.00×",
                    "ler_str": "5.84e-5"
                },
                {
                    "conv": 24.64,
                    "ler_gain": 1.27,
                    "ler_top": "1.27×",
                    "ler_str": "4.59e-5"
                },
                {
                    "conv": 25.48,
                    "ler_gain": 14.01,
                    "ler_top": "14.01×",
                    "ler_str": "4.17e-6"
                }
            ],
            "mitten_d10": [
                {
                    "conv": 13.05,
                    "ler_gain": 1.0,
                    "ler_top": "1.00×",
                    "ler_str": "6.72e-5"
                },
                {
                    "conv": 90.55,
                    "ler_gain": 11.01,
                    "ler_top": "11.01×",
                    "ler_str": "6.10e-6"
                },
                {
                    "conv": 91.94,
                    "ler_gain": 11.01,
                    "ler_top": "≥11.01×",
                    "ler_str": "0/32768"
                }
            ]
        }
    },
    "osd_comp": {
        "steps": [
            {
                "key": "C1",
                "name": "C1: Full Dense RREF + Full Sort",
                "flag": "--no-osd-early-exit --no-osd-col-truncation --no-osd-partial-sort",
                "color": "#64748B"
            },
            {
                "key": "C2",
                "name": "C2: +Zero-Remainder Early Exit & Sparse-Pivot RREF",
                "flag": "--osd-early-exit",
                "color": "#1967D2"
            },
            {
                "key": "C3",
                "name": "C3: +Shot-Adaptive K* Partial Sort & Seed Pruning",
                "flag": "--osd-col-truncation --osd-partial-sort",
                "color": "#1E8E3E"
            }
        ],
        "byCircuit": {
            "cc_d11": [
                {
                    "speedup": 1.0,
                    "ms": 73.36
                },
                {
                    "speedup": 14.9,
                    "ms": 4.92
                },
                {
                    "speedup": 39.21,
                    "ms": 1.87
                }
            ],
            "bb_d6": [
                {
                    "speedup": 1.0,
                    "ms": 9.41
                },
                {
                    "speedup": 6.5,
                    "ms": 1.45
                },
                {
                    "speedup": 13.34,
                    "ms": 0.71
                }
            ],
            "bb_d12": [
                {
                    "speedup": 1.0,
                    "ms": 162.16
                },
                {
                    "speedup": 20.34,
                    "ms": 7.97
                },
                {
                    "speedup": 43.49,
                    "ms": 3.73
                }
            ],
            "mitten_d10": [
                {
                    "speedup": 1.0,
                    "ms": 119.66
                },
                {
                    "speedup": 16.41,
                    "ms": 7.29
                },
                {
                    "speedup": 44.13,
                    "ms": 2.71
                }
            ]
        }
    },
    "osd_algo": {
        "steps": [
            {
                "key": "D0",
                "name": "D0: Pure BP (No OSD)",
                "flag": "--osd-order -1",
                "color": "#64748B"
            },
            {
                "key": "D1",
                "name": "D1: +Naive OSD-0 (Final Iter L^(T))",
                "flag": "--no-osd-min-syndrome --osd-order 0",
                "color": "#1967D2"
            },
            {
                "key": "D2",
                "name": "D2: +Trajectory Min-LLR (L_min, L^(t*)) & Relay Seeding",
                "flag": "--osd-min-syndrome --osd-relay",
                "color": "#00796B"
            },
            {
                "key": "D3",
                "name": "D3: +Higher-Order OSD-CS (O10/W2, Adaptive Free Cap)",
                "flag": "--osd-order 10 --osd-weight 2",
                "color": "#1E8E3E"
            }
        ],
        "byCircuit": {
            "cc_d11": [
                {
                    "ler_gain": 1.0,
                    "d1_gain": 0.0,
                    "ler_str": "1.18e-2",
                    "ms": 1.62
                },
                {
                    "ler_gain": 705.95,
                    "d1_gain": 1.0,
                    "ler_str": "1.66e-5",
                    "ms": 1.71
                },
                {
                    "ler_gain": 847.16,
                    "d1_gain": 1.2,
                    "ler_str": "1.39e-5",
                    "ms": 3.19
                },
                {
                    "ler_gain": 4236.28,
                    "d1_gain": 6.0,
                    "ler_str": "2.77e-6",
                    "ms": 3.78
                }
            ],
            "bb_d6": [
                {
                    "ler_gain": 1.0,
                    "d1_gain": 0.31,
                    "ler_str": "5.66e-4",
                    "ms": 0.64
                },
                {
                    "ler_gain": 3.27,
                    "d1_gain": 1.0,
                    "ler_str": "1.73e-4",
                    "ms": 0.65
                },
                {
                    "ler_gain": 3.37,
                    "d1_gain": 1.03,
                    "ler_str": "1.68e-4",
                    "ms": 0.81
                },
                {
                    "ler_gain": 3.37,
                    "d1_gain": 1.03,
                    "ler_str": "1.68e-4",
                    "ms": 0.88
                }
            ],
            "bb_d12": [
                {
                    "ler_gain": 1.0,
                    "d1_gain": 0.0,
                    "ler_str": "8.64e-3",
                    "ms": 3.38
                },
                {
                    "ler_gain": 230.38,
                    "d1_gain": 1.0,
                    "ler_str": "3.75e-5",
                    "ms": 3.49
                },
                {
                    "ler_gain": 691.33,
                    "d1_gain": 3.0,
                    "ler_str": "1.25e-5",
                    "ms": 7.97
                },
                {
                    "ler_gain": 2074.17,
                    "d1_gain": 9.0,
                    "ler_str": "4.17e-6",
                    "ms": 8.93
                }
            ],
            "mitten_d10": [
                {
                    "ler_gain": 1.0,
                    "d1_gain": 0.52,
                    "ler_str": "2.42e-4",
                    "ms": 5.18
                },
                {
                    "ler_gain": 1.93,
                    "d1_gain": 1.0,
                    "ler_str": "1.25e-4",
                    "ms": 5.34
                },
                {
                    "ler_gain": 26.39,
                    "d1_gain": 13.68,
                    "ler_str": "9.16e-6",
                    "ms": 6.33
                },
                {
                    "ler_gain": 26.39,
                    "d1_gain": 10.69,
                    "ler_str": "0/32768",
                    "ms": 6.3
                }
            ]
        }
    }
};
  /* END_ABLATION_DATA */

  function getActiveAblationData() {
    if (window.TESSERACT_VIZ_DATASETS && window.TESSERACT_VIZ_DATASETS.ablation_data) {
      return window.TESSERACT_VIZ_DATASETS.ablation_data;
    }
    return ABLATION_DATA;
  }

  function ensureSharedStyles() {
    if (document.getElementById("tesseract-comp-algo-styles")) return;
    const style = document.createElement("style");
    style.id = "tesseract-comp-algo-styles";
    style.textContent = `
      :root {
        --qai-cream: #FBF9F5;
        --qai-cream-card: #F4F1EA;
        --qai-hairline: #DFDCD4;
        --qai-charcoal: #1E2022;
        --qai-dark-grey: #2D3134;
        --qai-muted: #5F6368;
        --qai-blue: #4285F4;
        --qai-deep-blue: #1967D2;
        --qai-gari-blue: #0018F0;
        --qai-gold: #FBBC04;
        --qai-orange: #D97706;
        --qai-green: #1E8E3E;
        --qai-red: #D93025;
        --qai-teal: #00796B;
        --qai-white: #FFFFFF;
        --qai-badge-blue: #E8F0FE;
        --qai-badge-gold: #FEF7E0;
        --qai-badge-green: #E6F4EA;
        --qai-badge-red: #FCE8E6;
      }
      .ca-root {
        width: 100%;
        height: 100%;
        display: flex;
        flex-direction: column;
        gap: 9px;
        font-family: "DM Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        color: var(--qai-charcoal);
        box-sizing: border-box;
      }
      .ca-card {
        flex: 1;
        background: #FFFFFF;
        border: 1px solid var(--qai-hairline);
        border-radius: 10px;
        padding: 11px 15px;
        display: flex;
        flex-direction: column;
        gap: 7px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
      }
      .ca-card-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 6px;
        padding-bottom: 5px;
        border-bottom: 1px solid var(--qai-hairline);
      }
      .ca-card-title {
        font-family: "Space Mono", monospace;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.03em;
      }
      .ca-badge {
        font-family: "Space Mono", monospace;
        font-size: 0.66rem;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 4px;
      }
      .ca-svg-wrap {
        flex: 1;
        display: flex;
        align-items: center;
        justify-content: center;
        width: 100%;
      }
      .ca-svg-wrap svg {
        width: 100%;
        height: auto;
        overflow: visible;
      }
      .ca-legend-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 12px;
        align-items: center;
        justify-content: center;
        font-size: 0.70rem;
        color: var(--qai-charcoal);
        padding-top: 2px;
      }
      .ca-legend-item {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        font-weight: 600;
      }
      .ca-legend-swatch {
        width: 11px;
        height: 11px;
        border-radius: 2px;
        border: 1px solid rgba(0,0,0,0.2);
      }
      .ca-flag-pill {
        font-family: "Space Mono", monospace;
        font-size: 0.63rem;
        background: #F1F5F9;
        color: #334155;
        padding: 1px 5px;
        border-radius: 3px;
        border: 1px solid #CBD5E1;
      }
    `;
    document.head.appendChild(style);
  }

  function renderMath(container) {
    if (window.renderMathInElement) {
      try {
        window.renderMathInElement(container, {
          delimiters: [
            { left: "$$", right: "$$", display: true },
            { left: "$", right: "$", display: false }
          ],
          throwOnError: false
        });
      } catch (e) {}
    }
  }

  function fmtMs(ms) {
    if (ms >= 100) return `${ms.toFixed(0)}ms`;
    if (ms >= 10) return `${ms.toFixed(1)}ms`;
    return `${ms.toFixed(2)}ms`;
  }

  /* ------------------------------------------------------------------------
     Helper: Render Single-Panel Multi-Circuit SVG Grouped Bar Chart (5 Circuits)
     ------------------------------------------------------------------------ */
  function buildSingleGroupedChartSvg(opts) {
    const abData = getActiveAblationData();
    const circuits = abData.circuits;
    const steps = opts.steps;
    const byCircuit = opts.byCircuit;
    const logScale = Boolean(opts.logScale);
    const yLabel = opts.yLabel || "Speedup (×)";
    const maxVal = opts.maxVal || 10.0;
    const minVal = opts.minVal || 0.7;

    const W = 860, H = 172;
    const padL = 56, padR = 16, padT = 24, padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    function yPos(val) {
      if (logScale) {
        const minLog = Math.log10(minVal);
        const maxLog = Math.log10(maxVal * 1.55);
        const vLog = Math.log10(Math.max(minVal, val));
        return padT + plotH * (1 - (vLog - minLog) / (maxLog - minLog));
      }
      return padT + plotH * (1 - Math.min(val, maxVal * 1.18) / (maxVal * 1.18));
    }

    const yBase = padT + plotH;
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="max-height:178px;" xmlns="http://www.w3.org/2000/svg">`;

    // Horizontal gridlines
    const ticks = opts.ticks || (logScale ? [1, 10, 100] : [0, 2, 4, 6, 8, 10]);
    for (const t of ticks) {
      const y = yPos(t);
      if (y < padT - 4 || y > yBase + 2) continue;
      svg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="3,3" />`;
      svg += `<text x="${padL - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-family="'Space Mono',monospace" font-size="9" fill="#64748B">${t}×</text>`;
    }

    // Y-axis title
    svg += `<text x="14" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" transform="rotate(-90 14 ${(padT + plotH / 2).toFixed(1)})" font-family="'Space Mono',monospace" font-size="9.0" font-weight="700" fill="#334155">${yLabel}</text>`;

    // Baseline axis line
    svg += `<line x1="${padL}" y1="${yBase}" x2="${W - padR}" y2="${yBase}" stroke="#94A3B8" stroke-width="1.3" />`;

    const groupW = plotW / circuits.length;
    const barW = Math.min(30, (groupW - 26) / steps.length);

    circuits.forEach((c, cIdx) => {
      const gCenter = padL + groupW * (cIdx + 0.5);
      const rows = byCircuit[c.id] || [];

      rows.forEach((row, sIdx) => {
        const val = opts.getValue(row);
        const topLabel = opts.getTopLabel(row);
        const subLabel = opts.getSubLabel ? opts.getSubLabel(row) : "";
        const x = gCenter + (sIdx - (steps.length - 1) / 2) * (barW + 3.5) - barW / 2;
        const y = yPos(val);
        const h = Math.max(2, yBase - y);
        const color = steps[sIdx].color;
        const isFinal = sIdx === steps.length - 1;

        svg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="2.5" fill="${color}" stroke="#1E2022" stroke-width="${isFinal ? 1.1 : 0.6}" />`;
        svg += `<text x="${(x + barW / 2).toFixed(1)}" y="${(y - (subLabel ? 10.5 : 4)).toFixed(1)}" text-anchor="middle" font-family="'Space Mono',monospace" font-size="7.2" font-weight="${isFinal ? 700 : 600}" fill="${isFinal ? '#14532D' : '#1E2022'}">${topLabel}</text>`;
        if (subLabel) {
          svg += `<text x="${(x + barW / 2).toFixed(1)}" y="${(y - 2.5).toFixed(1)}" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="6.7" font-weight="600" fill="#5F6368">${subLabel}</text>`;
        }
      });

      // X-axis group label
      svg += `<text x="${gCenter.toFixed(1)}" y="${yBase + 14}" text-anchor="middle" font-family="'Space Mono',monospace" font-size="9.0" font-weight="700" fill="#1E2022">${c.label}</text>`;
      svg += `<text x="${gCenter.toFixed(1)}" y="${yBase + 26}" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="7.8" fill="#64748B">${c.sub}</text>`;
    });

    svg += `</svg>`;
    return svg;
  }

  function buildLegendHtml(steps) {
    return `<div class="ca-legend-bar">` +
      steps.map(s => `
        <span class="ca-legend-item">
          <span class="ca-legend-swatch" style="background:${s.color};"></span>
          <span>${s.name}</span>
          <code class="ca-flag-pill">${s.flag}</code>
        </span>
      `).join("") +
      `</div>`;
  }

  /* ==========================================================================
     1. BP COMPUTATIONAL OPTIMIZATIONS ("bp_comp" / "ablation_bp_comp")
     ========================================================================== */
  function renderBpComp(container) {
    const abData = getActiveAblationData();
    const d = abData.bp_comp;
    const allSpeedups = Object.values(d.byCircuit).flat().map(r => r.speedup);
    const maxSp = Math.max(...allSpeedups, 150.0);

    const chartSvg = buildSingleGroupedChartSvg({
      steps: d.steps,
      byCircuit: d.byCircuit,
      logScale: true,
      minVal: 0.7,
      yLabel: "BP Speedup (×, log)",
      maxVal: maxSp,
      ticks: [1, 10, 50, 100],
      getValue: r => r.speedup,
      getTopLabel: r => `${r.speedup >= 10 ? r.speedup.toFixed(1) : r.speedup.toFixed(2)}×`,
      getSubLabel: r => fmtMs(r.ms)
    });

    container.innerHTML = `
      <div class="ca-root">
        <!-- Top Card: 3-Step BP Computational Pipeline (A1 -> A2 -> A3) -->
        <div class="ca-card" style="flex:0.95;">
          <div class="ca-card-header">
            <span class="ca-card-title" style="color:var(--qai-deep-blue);">
              1. BP Computational Pipeline: Scalar Monolithic &rarr; 16-Lane AVX2 SIMD Batching &rarr; Multi-Pass DEM/Tanner Compression
            </span>
            <span class="ca-badge" style="background:var(--qai-badge-green); color:var(--qai-green);">
              SIMD Batching + Multi-Pass Tanner Graph Decomposition
            </span>
          </div>
          <div class="ca-svg-wrap">
            <svg viewBox="0 0 860 154" style="max-height:158px;" xmlns="http://www.w3.org/2000/svg">
              <!-- Box 1: A1 Scalar Monolithic BP -->
              <rect x="8" y="4" width="262" height="145" rx="8" fill="#FAF8F5" stroke="#CBD5E1" stroke-width="1.4" />
              <text x="139" y="24" text-anchor="middle" font-family="'Space Mono',monospace" font-size="10.2" font-weight="700" fill="#475569">
                A1: Scalar Monolithic BP
              </text>
              <rect x="20" y="33" width="238" height="24" rx="4" fill="#F1F5F9" stroke="#64748B" stroke-width="1.3" />
              <text x="139" y="49" text-anchor="middle" font-family="'Space Mono',monospace" font-size="9.0" font-weight="700" fill="#334155">
                --no-multipass --no-bp-simd-batch
              </text>
              <text x="139" y="79" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="10.5" font-weight="700" fill="#1E2022">
                1 shot per core &bull; Full raw DEM graph
              </text>
              <text x="139" y="101" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="10" fill="#5F6368">
                Sequential scalar min-sum message passing
              </text>
              <text x="139" y="121" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="10" fill="#5F6368">
                Uncompressed cross-basis Tanner graph
              </text>

              <!-- Arrow 1 -> 2 -->
              <line x1="273" y1="76" x2="293" y2="76" stroke="#1967D2" stroke-width="2.2" />
              <polygon points="296,76 288,71 288,81" fill="#1967D2" />

              <!-- Box 2: A2 16-Lane AVX2 SIMD Batching -->
              <rect x="299" y="4" width="262" height="145" rx="8" fill="#FAF8F5" stroke="#CBD5E1" stroke-width="1.4" />
              <text x="430" y="24" text-anchor="middle" font-family="'Space Mono',monospace" font-size="10.0" font-weight="700" fill="#1967D2">
                A2: +16-Lane AVX2 SIMD Batching
              </text>
              <rect x="317" y="33" width="226" height="24" rx="4" fill="#E8F0FE" stroke="#1967D2" stroke-width="1.3" />
              <text x="430" y="49" text-anchor="middle" font-family="'Space Mono',monospace" font-size="9.5" font-weight="700" fill="#1967D2">
                --bp-simd-batch
              </text>
              <text x="430" y="79" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="10.5" font-weight="700" fill="#1E2022">
                256-bit __m256i &bull; 16 shots/instruction
              </text>
              <text x="430" y="101" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="10" fill="#5F6368">
                Flat cache-aligned bidirectional CSR arrays
              </text>
              <text x="430" y="121" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="10" fill="#5F6368">
                On-the-fly Q8 fixed-point min-sum updates
              </text>

              <!-- Arrow 2 -> 3 -->
              <line x1="564" y1="76" x2="584" y2="76" stroke="#1967D2" stroke-width="2.2" />
              <polygon points="587,76 579,71 579,81" fill="#1967D2" />

              <!-- Box 3: A3 Multi-Pass DEM/Tanner Compression -->
              <rect x="590" y="4" width="262" height="145" rx="8" fill="#FAF8F5" stroke="#CBD5E1" stroke-width="1.4" />
              <text x="721" y="24" text-anchor="middle" font-family="'Space Mono',monospace" font-size="9.6" font-weight="700" fill="#1E8E3E">
                A3: +Multi-Pass DEM/Tanner Compression
              </text>
              <rect x="604" y="33" width="234" height="24" rx="4" fill="#E6F4EA" stroke="#1E8E3E" stroke-width="1.3" />
              <text x="721" y="49" text-anchor="middle" font-family="'Space Mono',monospace" font-size="9.3" font-weight="700" fill="#14532D">
                --multipass --bp-merge-duplicates
              </text>
              <text x="721" y="79" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="10.5" font-weight="700" fill="#1E2022">
                Duplicate-symptom merge + X/Z sector split
              </text>
              <text x="721" y="101" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="10" fill="#5F6368">
                Coalesces parallel faults into merged columns
              </text>
              <text x="721" y="121" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="10" fill="#5F6368">
                Shatters coupled DEM into smaller subgraphs
              </text>
            </svg>
          </div>
        </div>

        <!-- Bottom Card: 1 Plot Only (Multi-Circuit BP Speedup & ms/shot) -->
        <div class="ca-card" style="flex:1.05;">
          <div class="ca-card-header">
            <span class="ca-card-title" style="color:var(--qai-green);">
              2. Multi-Circuit BP Computational Speedup Across 5 Quantum Circuits (Log Scale, with BP ms/shot)
            </span>
            <span class="ca-badge" style="background:var(--qai-badge-blue); color:var(--qai-deep-blue);">
              Cumulative BP Speedup &nbsp;&middot;&nbsp; A2 (SIMD): 0.0% LER Change
            </span>
          </div>
          <div class="ca-svg-wrap">
            ${chartSvg}
          </div>
          ${buildLegendHtml(d.steps)}
        </div>
      </div>
    `;
    renderMath(container);
  }

  /* ==========================================================================
     2. BP ALGORITHMIC OPTIMIZATIONS ("bp_algo" / "ablation_bp_algo")
     ========================================================================== */
  function renderBpAlgo(container) {
    const abData = getActiveAblationData();
    const d = abData.bp_algo;
    const circuits = abData.circuits;
    const steps = d.steps;

    // Build dual-panel SVG: Left = Primary Pure-BP Convergence Rate (%), Right = LER Reduction Factor (x, log)
    const W = 860, H = 172;
    const padT = 24, padB = 34;
    const plotH = H - padT - padB;
    const yBase = padT + plotH;

    // Left panel geometry (x: 44 .. 414)
    const L1 = 44, R1 = 414, W1 = R1 - L1;
    // Right panel geometry (x: 468 .. 848)
    const L2 = 468, R2 = 848, W2 = R2 - L2;

    const allGains = Object.values(d.byCircuit).flat().map(r => r.ler_gain || 1.0);
    const maxGain2 = Math.max(...allGains, 18.0) * 1.45;
    const minLog2 = Math.log10(0.6);
    const maxLog2 = Math.log10(maxGain2);
    function yPos2(val) {
      const vLog = Math.log10(Math.max(0.6, val));
      return padT + plotH * (1 - (vLog - minLog2) / (maxLog2 - minLog2));
    }

    let dualSvg = `<svg viewBox="0 0 ${W} ${H}" style="max-height:178px;" xmlns="http://www.w3.org/2000/svg">`;

    // Left Panel: Pure-BP Convergence (%)
    dualSvg += `<text x="${(L1 + R1) / 2}" y="12" text-anchor="middle" font-family="'Space Mono',monospace" font-size="9.1" font-weight="700" fill="#1967D2">(A) PRIMARY PURE-BP CONVERGENCE RATE (%) &rarr; CUTS OSD LOAD</text>`;
    for (const t of [0, 25, 50, 75, 100]) {
      const y = padT + plotH * (1 - t / 112);
      dualSvg += `<line x1="${L1}" y1="${y.toFixed(1)}" x2="${R1}" y2="${y.toFixed(1)}" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="3,3" />`;
      dualSvg += `<text x="${L1 - 5}" y="${(y + 3).toFixed(1)}" text-anchor="end" font-family="'Space Mono',monospace" font-size="8.2" fill="#64748B">${t}%</text>`;
    }
    dualSvg += `<line x1="${L1}" y1="${yBase}" x2="${R1}" y2="${yBase}" stroke="#94A3B8" stroke-width="1.3" />`;

    const gW1 = W1 / circuits.length;
    const bW1 = Math.min(18, (gW1 - 12) / steps.length);
    circuits.forEach((c, cIdx) => {
      const gCenter = L1 + gW1 * (cIdx + 0.5);
      const rows = d.byCircuit[c.id] || [];
      rows.forEach((row, sIdx) => {
        const x = gCenter + (sIdx - (steps.length - 1) / 2) * (bW1 + 2.2) - bW1 / 2;
        const y = padT + plotH * (1 - row.conv / 112);
        const h = Math.max(2, yBase - y);
        const isFinal = sIdx === steps.length - 1;
        dualSvg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bW1.toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${steps[sIdx].color}" stroke="#1E2022" stroke-width="${isFinal ? 1.0 : 0.5}" />`;
        dualSvg += `<text x="${(x + bW1 / 2).toFixed(1)}" y="${(y - 3).toFixed(1)}" text-anchor="middle" font-family="'Space Mono',monospace" font-size="6.4" font-weight="${isFinal ? 700 : 600}" fill="${isFinal ? '#14532D' : '#1E2022'}">${row.conv.toFixed(1)}%</text>`;
      });
      dualSvg += `<text x="${gCenter.toFixed(1)}" y="${yBase + 14}" text-anchor="middle" font-family="'Space Mono',monospace" font-size="7.6" font-weight="700" fill="#1E2022">${c.shortLabel || c.label}</text>`;
      dualSvg += `<text x="${gCenter.toFixed(1)}" y="${yBase + 25}" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="6.8" fill="#64748B">${c.sub}</text>`;
    });

    // Right Panel: End-to-End LER Reduction Factor (x, log) & LER/round
    dualSvg += `<text x="${(L2 + R2) / 2}" y="12" text-anchor="middle" font-family="'Space Mono',monospace" font-size="9.1" font-weight="700" fill="#1E8E3E">(B) LER REDUCTION FACTOR vs. B1 (&times;, LOG) &amp; LER/ROUND</text>`;
    for (const t of [1, 2, 5, 10, 20]) {
      const y = yPos2(t);
      if (y < padT - 4 || y > yBase + 2) continue;
      dualSvg += `<line x1="${L2}" y1="${y.toFixed(1)}" x2="${R2}" y2="${y.toFixed(1)}" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="3,3" />`;
      dualSvg += `<text x="${L2 - 5}" y="${(y + 3).toFixed(1)}" text-anchor="end" font-family="'Space Mono',monospace" font-size="8.2" fill="#64748B">${t}×</text>`;
    }
    dualSvg += `<line x1="${L2}" y1="${yBase}" x2="${R2}" y2="${yBase}" stroke="#94A3B8" stroke-width="1.3" />`;

    const gW2 = W2 / circuits.length;
    const bW2 = Math.min(18, (gW2 - 12) / steps.length);
    circuits.forEach((c, cIdx) => {
      const gCenter = L2 + gW2 * (cIdx + 0.5);
      const rows = d.byCircuit[c.id] || [];
      rows.forEach((row, sIdx) => {
        const x = gCenter + (sIdx - (steps.length - 1) / 2) * (bW2 + 2.2) - bW2 / 2;
        const y = yPos2(row.ler_gain);
        const h = Math.max(2, yBase - y);
        const isFinal = sIdx === steps.length - 1;
        dualSvg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bW2.toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${steps[sIdx].color}" stroke="#1E2022" stroke-width="${isFinal ? 1.0 : 0.5}" />`;
        dualSvg += `<text x="${(x + bW2 / 2).toFixed(1)}" y="${(y - 9.5).toFixed(1)}" text-anchor="middle" font-family="'Space Mono',monospace" font-size="6.4" font-weight="${isFinal ? 700 : 600}" fill="${isFinal ? '#14532D' : '#1E2022'}">${row.ler_top}</text>`;
        dualSvg += `<text x="${(x + bW2 / 2).toFixed(1)}" y="${(y - 2).toFixed(1)}" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="6.2" fill="#5F6368">${row.ler_str}</text>`;
      });
      dualSvg += `<text x="${gCenter.toFixed(1)}" y="${yBase + 14}" text-anchor="middle" font-family="'Space Mono',monospace" font-size="7.6" font-weight="700" fill="#1E2022">${c.shortLabel || c.label}</text>`;
      dualSvg += `<text x="${gCenter.toFixed(1)}" y="${yBase + 25}" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="6.8" fill="#64748B">${c.sub}</text>`;
    });

    dualSvg += `</svg>`;

    container.innerHTML = `
      <div class="ca-root">
        <!-- Top Card: Parallel Flooding vs. Layered Serial Schedule + Soft-Power Edge Reweighting -->
        <div class="ca-card" style="flex:0.95;">
          <div class="ca-card-header">
            <span class="ca-card-title" style="color:var(--qai-green);">
              1. Breaking 4-Cycle Symmetry: Layered Serial Check Schedule &amp; Soft-Power Edge Reweighting
            </span>
            <span class="ca-badge" style="background:var(--qai-badge-green); color:var(--qai-green);">
              Affects Both Pure-BP Convergence &amp; Logical Accuracy across All 5 Circuits
            </span>
          </div>
          <div class="ca-svg-wrap">
            <svg viewBox="0 0 860 156" style="max-height:160px;" xmlns="http://www.w3.org/2000/svg">
              <!-- Panel 1: B1 Parallel Flooding + Unweighted (Oscillates) -->
              <rect x="8" y="4" width="268" height="148" rx="8" fill="#FEF2F2" stroke="#FCA5A5" stroke-width="1.4" />
              <text x="142" y="22" text-anchor="middle" font-family="'Space Mono',monospace" font-size="9.6" font-weight="700" fill="#D93025">
                B1. FLOODING + UNWEIGHTED
              </text>
              <text x="142" y="36" text-anchor="middle" font-family="'Space Mono',monospace" font-size="8.6" font-weight="700" fill="#991B1B">
                --no-bp-serial --bp-reweight=none
              </text>
              <line x1="92" y1="68" x2="142" y2="112" stroke="#D93025" stroke-width="2.4" />
              <line x1="192" y1="68" x2="142" y2="112" stroke="#D93025" stroke-width="2.4" />
              <circle cx="92" cy="56" r="14" fill="#FEE2E2" stroke="#D93025" stroke-width="2" />
              <text x="92" y="61" text-anchor="middle" font-family="Georgia,serif" font-style="italic" font-weight="700" font-size="13" fill="#991B1B">e₁=1</text>
              <circle cx="192" cy="56" r="14" fill="#FEE2E2" stroke="#D93025" stroke-width="2" />
              <text x="192" y="61" text-anchor="middle" font-family="Georgia,serif" font-style="italic" font-weight="700" font-size="13" fill="#991B1B">e₂=1</text>
              <rect x="128" y="104" width="28" height="24" fill="#D93025" stroke="#1E2022" stroke-width="1.6" />
              <text x="142" y="120" text-anchor="middle" font-family="'Space Mono',monospace" font-size="9.5" font-weight="700" fill="#FFFFFF">c=1</text>
              <text x="142" y="143" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="10" font-weight="600" fill="#991B1B">
                Frozen iteration scores oscillate (0,0)&harr;(1,1)
              </text>

              <!-- Panel 2: B2 +Serial Check Schedule (Converges) -->
              <rect x="292" y="4" width="276" height="148" rx="8" fill="#F0FDF4" stroke="#86EFAC" stroke-width="1.5" />
              <text x="430" y="22" text-anchor="middle" font-family="'Space Mono',monospace" font-size="9.6" font-weight="700" fill="#14532D">
                B2. +SERIAL CHECK SCHEDULE
              </text>
              <text x="430" y="36" text-anchor="middle" font-family="'Space Mono',monospace" font-size="8.6" font-weight="700" fill="#1E8E3E">
                --bp-serial --bp-reweight=none
              </text>
              <line x1="378" y1="68" x2="430" y2="112" stroke="#1E8E3E" stroke-width="2.6" />
              <line x1="482" y1="68" x2="430" y2="112" stroke="#94A3B8" stroke-width="1.8" stroke-dasharray="4,3" />
              <circle cx="378" cy="56" r="14" fill="#1E8E3E" stroke="#1E2022" stroke-width="2" />
              <text x="378" y="61" text-anchor="middle" font-family="Georgia,serif" font-style="italic" font-weight="700" font-size="13" fill="#FFFFFF">e₁=1</text>
              <circle cx="482" cy="56" r="14" fill="#FFFFFF" stroke="#1E2022" stroke-width="2" />
              <text x="482" y="61" text-anchor="middle" font-family="Georgia,serif" font-style="italic" font-size="13" fill="#1E2022">e₂=0</text>
              <rect x="416" y="104" width="28" height="24" fill="#E6F4EA" stroke="#1E8E3E" stroke-width="2" />
              <text x="430" y="120" text-anchor="middle" font-family="'Space Mono',monospace" font-size="9.5" font-weight="700" fill="#14532D">c&check;</text>
              <text x="430" y="143" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="10" font-weight="600" fill="#14532D">
                Immediate in-place posterior update breaks symmetry
              </text>

              <!-- Panel 3: B3 +Soft-Power Edge Reweighting -->
              <rect x="584" y="4" width="268" height="148" rx="8" fill="#FAF8F5" stroke="#CBD5E1" stroke-width="1.4" />
              <text x="718" y="22" text-anchor="middle" font-family="'Space Mono',monospace" font-size="9.6" font-weight="700" fill="#1967D2">
                B3. +SOFT-POWER EDGE REWEIGHTING
              </text>
              <text x="718" y="36" text-anchor="middle" font-family="'Space Mono',monospace" font-size="8.6" font-weight="700" fill="#1967D2">
                --bp-serial --bp-reweight=soft
              </text>
              <rect x="600" y="44" width="236" height="40" rx="5" fill="#E8F0FE" stroke="#1967D2" stroke-width="1.3" />
              <text x="718" y="60" text-anchor="middle" font-family="'Space Mono',monospace" font-size="9.5" font-weight="700" fill="#1967D2">
                Pass 0 Active Fault (e&#770;₀ = 1)
              </text>
              <text x="718" y="75" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="9.6" fill="#1E2022">
                Propagates X-Z Y-correlations to Pass 1
              </text>
              <rect x="600" y="92" width="236" height="48" rx="5" fill="#E6F4EA" stroke="#1E8E3E" stroke-width="1.4" />
              <text x="718" y="109" text-anchor="middle" font-family="'Space Mono',monospace" font-size="9.5" font-weight="700" fill="#14532D">
                75% Conditional + 25% Channel Prior
              </text>
              <text x="718" y="126" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="9.6" font-weight="600" fill="#14532D">
                Substantial LER reduction across all 5 circuits!
              </text>
            </svg>
          </div>
        </div>

        <!-- Bottom Card: Dual Multi-Circuit Chart (Convergence % & LER Reduction) -->
        <div class="ca-card" style="flex:1.05;">
          <div class="ca-card-header">
            <span class="ca-card-title" style="color:var(--qai-deep-blue);">
              2. Multi-Circuit BP Algorithmic Ablation Across 5 Quantum Circuits
            </span>
            <span class="ca-badge" style="background:var(--qai-badge-blue); color:var(--qai-deep-blue);">
              Dual Effect: Higher Pure-BP Convergence + Lower End-to-End LER
            </span>
          </div>
          <div class="ca-svg-wrap">
            ${dualSvg}
          </div>
          ${buildLegendHtml(d.steps)}
        </div>
      </div>
    `;
    renderMath(container);
  }

  /* ==========================================================================
     3. OSD COMPUTATIONAL OPTIMIZATIONS ("osd_comp" / "ablation_osd_comp")
     ========================================================================== */
  function renderOsdComp(container) {
    const abData = getActiveAblationData();
    const d = abData.osd_comp;
    const allSpeedups = Object.values(d.byCircuit).flat().map(r => r.speedup);
    const maxSp = Math.max(...allSpeedups, 30.0);

    const chartSvg = buildSingleGroupedChartSvg({
      steps: d.steps,
      byCircuit: d.byCircuit,
      logScale: true,
      minVal: 0.7,
      yLabel: "OSD Speedup (×, log)",
      maxVal: maxSp,
      ticks: [1, 2, 5, 10, 25, 50],
      getValue: r => r.speedup,
      getTopLabel: r => `${r.speedup >= 10 ? r.speedup.toFixed(1) : r.speedup.toFixed(2)}×`,
      getSubLabel: r => fmtMs(r.ms)
    });

    container.innerHTML = `
      <div class="ca-root">
        <!-- Top Card: Sparse-Pivot RREF + Early Exit + Shot-Adaptive K* Partial Sort & Seed Pruning -->
        <div class="ca-card" style="flex:0.95;">
          <div class="ca-card-header">
            <span class="ca-card-title" style="color:var(--qai-deep-blue);">
              1. Exact Gauss-Jordan RREF Acceleration: Sparse-Pivot Early Exit + Shot-Adaptive K* Partial Sort &amp; Seed Pruning
            </span>
            <span class="ca-badge" style="background:var(--qai-badge-green); color:var(--qai-green);">
              0.0% LER Change Across All 5 Circuits (Bit-for-Bit Identical Codewords)
            </span>
          </div>
          <div class="ca-svg-wrap">
            <svg viewBox="0 0 860 156" style="max-height:160px;" xmlns="http://www.w3.org/2000/svg">
              <!-- Left Visual: Matrix Truncation, Sparse-Pivot Lookup & Early Exit -->
              <rect x="8" y="4" width="440" height="148" rx="8" fill="#FAF8F5" stroke="#CBD5E1" stroke-width="1.4" />
              <text x="228" y="22" text-anchor="middle" font-family="'Space Mono',monospace" font-size="9.5" font-weight="700" fill="#1967D2">
                SPARSE-PIVOT O(deg(c)) RREF &amp; SHOT-ADAPTIVE K* WINDOW
              </text>

              <!-- Full Column Bar -->
              <rect x="22" y="30" width="412" height="22" rx="4" fill="#F1F5F9" stroke="#94A3B8" stroke-width="1.2" />
              <rect x="22" y="30" width="166" height="22" rx="4" fill="#DBEAFE" stroke="#1967D2" stroke-width="1.5" />
              <text x="105" y="45" text-anchor="middle" font-family="'Space Mono',monospace" font-size="8.6" font-weight="700" fill="#1967D2">
                Adaptive K* = max(128, 4 i_sat)
              </text>
              <text x="310" y="45" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="9.2" font-weight="600" fill="#64748B">
                Remaining N &minus; K* columns skipped (exact fallback)
              </text>

              <!-- Truncated Submatrix -->
              <rect x="22" y="58" width="166" height="84" rx="5" fill="#FFFFFF" stroke="#1967D2" stroke-width="1.5" />
              <rect x="22" y="58" width="76" height="84" rx="4" fill="#E6F4EA" stroke="#1E8E3E" stroke-width="2" />
              <line x1="28" y1="64" x2="90" y2="136" stroke="#1E8E3E" stroke-width="2.4" />
              <text x="60" y="92" text-anchor="middle" font-family="'Space Mono',monospace" font-size="8.5" font-weight="700" fill="#14532D">
                O(deg(c))
              </text>
              <text x="60" y="106" text-anchor="middle" font-family="'Space Mono',monospace" font-size="8.5" font-weight="700" fill="#14532D">
                Pivots!
              </text>

              <!-- Early Exit Cutoff Line -->
              <line x1="98" y1="54" x2="98" y2="146" stroke="#D93025" stroke-width="2.4" stroke-dasharray="4,3" />
              <text x="143" y="96" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="9.3" font-weight="700" fill="#D93025">
                HALT RREF!
              </text>
              <text x="143" y="111" text-anchor="middle" font-family="'DM Sans',sans-serif" font-size="8.8" fill="#64748B">
                s_res = 0 at i_sat
              </text>

              <!-- Explanation Callout inside Left Box -->
              <rect x="200" y="58" width="234" height="84" rx="5" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.2" />
              <text x="210" y="75" font-family="'Space Mono',monospace" font-size="8.9" font-weight="700" fill="#14532D">
                Why C2 &amp; C3 Have 0.0% LER Loss:
              </text>
              <text x="210" y="91" font-family="'DM Sans',sans-serif" font-size="9.3" fill="#334155">
                &bull; Sparse-Pivot Lookup: det_to_piv_row[d] scans
              </text>
              <text x="210" y="105" font-family="'DM Sans',sans-serif" font-size="9.3" fill="#334155">
                only the 2..6 nonzeros of column c via ctzll.
              </text>
              <text x="210" y="119" font-family="'DM Sans',sans-serif" font-size="9.3" fill="#334155">
                &bull; Adaptive K*: sizes Relay partial sort from
              </text>
              <text x="210" y="133" font-family="'DM Sans',sans-serif" font-size="9.3" fill="#334155">
                t* saturation index i_sat + seed pruning!
              </text>

              <!-- Right Box: 3 Progression C Steps with CLI Flags -->
              <rect x="462" y="4" width="390" height="148" rx="8" fill="#FAF8F5" stroke="#CBD5E1" stroke-width="1.4" />
              <text x="657" y="22" text-anchor="middle" font-family="'Space Mono',monospace" font-size="9.8" font-weight="700" fill="#1E8E3E">
                PROGRESSION C: OSD COMPUTATIONAL STEPS
              </text>

              <rect x="476" y="30" width="362" height="35" rx="5" fill="#F1F5F9" stroke="#64748B" stroke-width="1.2" />
              <text x="486" y="44" font-family="'Space Mono',monospace" font-size="8.6" font-weight="700" fill="#334155">
                C1: Full Dense RREF + Full Sort (--no-osd-early-exit --no-osd-partial-sort)
              </text>
              <text x="486" y="58" font-family="'DM Sans',sans-serif" font-size="9.3" font-weight="600" fill="#1E2022">
                O(num_solved) pivot scan + O(N log N) full sort across all N columns
              </text>

              <rect x="476" y="71" width="362" height="35" rx="5" fill="#E8F0FE" stroke="#1967D2" stroke-width="1.2" />
              <text x="486" y="85" font-family="'Space Mono',monospace" font-size="8.6" font-weight="700" fill="#1967D2">
                C2: +Zero-Remainder Early Exit &amp; Sparse-Pivot RREF (--osd-early-exit)
              </text>
              <text x="486" y="99" font-family="'DM Sans',sans-serif" font-size="9.3" font-weight="600" fill="#1E2022">
                O(deg(c)) det_to_piv_row[d] lookup + halt pivot scan once s_res == 0
              </text>

              <rect x="476" y="112" width="362" height="34" rx="5" fill="#E6F4EA" stroke="#1E8E3E" stroke-width="1.4" />
              <text x="486" y="126" font-family="'Space Mono',monospace" font-size="8.5" font-weight="700" fill="#14532D">
                C3: +Shot-Adaptive K* Partial Sort &amp; Seed Pruning (--osd-partial-sort)
              </text>
              <text x="486" y="140" font-family="'DM Sans',sans-serif" font-size="9.3" font-weight="600" fill="#14532D">
                K* = max(128, 4 i_sat) nth_element + skip Relay RREF on w &le; 2 agreement
              </text>
            </svg>
          </div>
        </div>

        <!-- Bottom Card: 1 Plot Only (Throughput-Only, Log-Scale Isolated OSD Speedup & ms/OSD-shot) -->
        <div class="ca-card" style="flex:1.05;">
          <div class="ca-card-header">
            <span class="ca-card-title" style="color:var(--qai-green);">
              2. Multi-Circuit Isolated OSD Speedup Across 5 Quantum Circuits (Log Scale, with ms/OSD-shot)
            </span>
            <span class="ca-badge" style="background:var(--qai-badge-green); color:var(--qai-green);">
              Throughput Only &nbsp;&middot;&nbsp; 0.0% LER Change Across All Steps (C1 = C2 = C3 Errors)
            </span>
          </div>
          <div class="ca-svg-wrap">
            ${chartSvg}
          </div>
          ${buildLegendHtml(d.steps)}
        </div>
      </div>
    `;
    renderMath(container);
  }

  /* ==========================================================================
     4. OSD ALGORITHMIC OPTIMIZATIONS ("osd_algo" / "ablation_osd_algo")
     ========================================================================== */
  function renderOsdAlgo(container) {
    const abData = getActiveAblationData();
    const d = abData.osd_algo;
    const allGains = Object.values(d.byCircuit).flat().map(r => r.ler_gain);
    const maxGain = Math.max(...allGains, 1400.0);

    const chartSvg = buildSingleGroupedChartSvg({
      steps: d.steps,
      byCircuit: d.byCircuit,
      logScale: true,
      minVal: 0.7,
      yLabel: "LER Reduction vs D0 (×, log)",
      maxVal: maxGain,
      ticks: [1, 10, 100, 1000],
      getValue: r => r.ler_gain,
      getTopLabel: r => {
        // Zero-error steps carry a Wilson upper-bound gain, so mark them as lower bounds.
        const lb = String(r.ler_str || "").startsWith("0/") ? "≥" : "";
        return lb + (r.ler_gain >= 100 ? `${r.ler_gain.toFixed(0)}×` : (r.ler_gain >= 10 ? `${r.ler_gain.toFixed(1)}×` : `${r.ler_gain.toFixed(2)}×`));
      },
      getSubLabel: r => `${r.ler_str} [${fmtMs(r.ms)}]`
    });

    container.innerHTML = `
      <div class="ca-root">
        <!-- Top Card: Trajectory Min-LLR Seeding + Higher-Order OSD-CS (Adaptive Free Cap) -->
        <div class="ca-card" style="flex:0.95;">
          <div class="ca-card-header">
            <span class="ca-card-title" style="color:var(--qai-green);">
              1. Trajectory Min-LLR (L_min, L^(t*)) &amp; Relay Seeding + Higher-Order OSD-CS (O10/W2, Adaptive Free Cap)
            </span>
            <span class="ca-badge" style="background:var(--qai-badge-blue); color:var(--qai-deep-blue);">
              Deterministic Trajectory Envelope Seeding (Zero Random Hash Perturbations)
            </span>
          </div>
          <div class="ca-svg-wrap">
            <svg viewBox="0 0 860 156" style="max-height:160px;" xmlns="http://www.w3.org/2000/svg">
              <!-- Panel 1: Progression D Algorithmic Steps -->
              <rect x="8" y="4" width="395" height="148" rx="8" fill="#FAF8F5" stroke="#CBD5E1" stroke-width="1.4" />
              <text x="205" y="22" text-anchor="middle" font-family="'Space Mono',monospace" font-size="9.6" font-weight="700" fill="#1967D2">
                A. PROGRESSION D: OSD ALGORITHMIC STEPS
              </text>

              <rect x="22" y="30" width="367" height="35" rx="5" fill="#E8F0FE" stroke="#1967D2" stroke-width="1.3" />
              <text x="32" y="45" font-family="'Space Mono',monospace" font-size="8.8" font-weight="700" fill="#1967D2">
                D0 &rarr; D1: +Naive OSD-0 (Final Iteration L^(T)):
              </text>
              <text x="32" y="58" font-family="'DM Sans',sans-serif" font-size="9.2" fill="#1E2022">
                Single-seed Gauss-Jordan RREF on final BP posterior L^(T)
              </text>

              <rect x="22" y="71" width="367" height="35" rx="5" fill="#E0F2F1" stroke="#00796B" stroke-width="1.3" />
              <text x="32" y="86" font-family="'Space Mono',monospace" font-size="8.4" font-weight="700" fill="#00796B">
                D2a &rarr; D2b: +Trajectory (L_min, L^(t*)) &amp; +Damped Relay (R1, R2):
              </text>
              <text x="32" y="99" font-family="'DM Sans',sans-serif" font-size="9.0" fill="#1E2022">
                D2a isolates trajectory snapshots; D2b adds 2 damped restarts (pure BP exit + seeds)
              </text>

              <rect x="22" y="112" width="367" height="34" rx="5" fill="#E6F4EA" stroke="#1E8E3E" stroke-width="1.3" />
              <text x="32" y="127" font-family="'Space Mono',monospace" font-size="8.7" font-weight="700" fill="#14532D">
                D3: +Higher-Order OSD-CS (O10/W2, Adaptive Free Cap):
              </text>
              <text x="32" y="140" font-family="'DM Sans',sans-serif" font-size="9.2" fill="#1E2022">
                2-pass coordinate descent + active_free_cap = 80 on hard shots (w &ge; 3)
              </text>

              <!-- Arrow A -> B -->
              <line x1="406" y1="78" x2="424" y2="78" stroke="#1967D2" stroke-width="2.2" />
              <polygon points="427,78 419,73 419,83" fill="#1967D2" />

              <!-- Panel 2: How Trajectory Min-LLR & Adaptive Free Cap Rescue Trapped Faults -->
              <rect x="430" y="4" width="422" height="148" rx="8" fill="#FAF8F5" stroke="#CBD5E1" stroke-width="1.4" />
              <text x="641" y="22" text-anchor="middle" font-family="'Space Mono',monospace" font-size="9.2" font-weight="700" fill="#14532D">
                B. HOW TRAJECTORY MIN-LLR (L_min) RESCUES OSCILLATING FAULTS
              </text>

              <!-- Problem Box -->
              <rect x="444" y="30" width="394" height="54" rx="5" fill="#FEF2F2" stroke="#FCA5A5" stroke-width="1.3" />
              <text x="456" y="47" font-family="'Space Mono',monospace" font-size="9.0" font-weight="700" fill="#D93025">
                Single-Iteration Snapshot Trap (4-Cycle Oscillation):
              </text>
              <text x="456" y="63" font-family="'DM Sans',sans-serif" font-size="9.3" fill="#1E2022">
                True fault v dips to L_v^(t) = &minus;3.5 at iter t, then snaps back to +12 at t*
              </text>
              <text x="456" y="77" font-family="'DM Sans',sans-serif" font-size="9.2" font-weight="600" fill="#991B1B">
                &rArr; Snapshot |L_v^(t*)| = 12 ranks v as "reliable" and excludes it from pivots!
              </text>

              <!-- Solution Box -->
              <rect x="444" y="92" width="394" height="54" rx="5" fill="#E6F4EA" stroke="#1E8E3E" stroke-width="1.5" />
              <text x="456" y="109" font-family="'Space Mono',monospace" font-size="9.0" font-weight="700" fill="#14532D">
                Per-Variable Trajectory Envelope (L_v^min = min_{t&ge;1} L_v^(t)):
              </text>
              <text x="456" y="125" font-family="'DM Sans',sans-serif" font-size="9.3" fill="#1E2022">
                Records L_v^min = &minus;3.5 &lt; 0 for every variable that crossed zero during BP
              </text>
              <text x="456" y="139" font-family="'DM Sans',sans-serif" font-size="9.2" font-weight="700" fill="#14532D">
                &rArr; Places all zero-crossing candidates first in OSD + 80-col basis expansion!
              </text>
            </svg>
          </div>
        </div>

        <!-- Bottom Card: Multi-Circuit OSD Algorithmic LER Reduction (D0..D3) & Total ms/shot -->
        <div class="ca-card" style="flex:1.05;">
          <div class="ca-card-header">
            <span class="ca-card-title" style="color:var(--qai-deep-blue);">
              2. Multi-Circuit OSD Algorithmic LER Reduction vs. D0 Pure BP Across 5 Quantum Circuits (D0..D3, Log Scale)
            </span>
            <span class="ca-badge" style="background:var(--qai-badge-green); color:var(--qai-green);">
              D0 &rarr; D1 &rarr; D2a &rarr; D2b &rarr; D3 Cumulative LER Reduction &amp; Total Decode ms/shot
            </span>
          </div>
          <div class="ca-svg-wrap">
            ${chartSvg}
          </div>
          ${buildLegendHtml(d.steps)}
        </div>
      </div>
    `;
    renderMath(container);
  }

  function mountBpComp(container) {
    ensureSharedStyles();
    renderBpComp(container);
    return { cleanup() {} };
  }

  function mountBpAlgo(container) {
    ensureSharedStyles();
    renderBpAlgo(container);
    return { cleanup() {} };
  }

  function mountOsdComp(container) {
    ensureSharedStyles();
    renderOsdComp(container);
    return { cleanup() {} };
  }

  function mountOsdAlgo(container) {
    ensureSharedStyles();
    renderOsdAlgo(container);
    return { cleanup() {} };
  }

  function mountBpOsdIsdPipeline(container, props) {
    props = props || {};
    const raw = String(props.preset || props.mode || props.view || props.plotType || props.id || "").toLowerCase();
    if (raw.includes("osd_algo")) return mountOsdAlgo(container, props);
    if (raw.includes("osd")) return mountOsdComp(container, props);
    if (raw.includes("bp_algo")) return mountBpAlgo(container, props);
    return mountBpComp(container, props);
  }

  window.TesseractViz = window.TesseractViz || {};
  window.TesseractViz["bp_comp"] = mountBpComp;
  window.TesseractViz["bp_algo"] = mountBpAlgo;
  window.TesseractViz["osd_comp"] = mountOsdComp;
  window.TesseractViz["osd_algo"] = mountOsdAlgo;
  window.TesseractViz["ablation_bp_comp"] = mountBpComp;
  window.TesseractViz["ablation_bp_algo"] = mountBpAlgo;
  window.TesseractViz["ablation_osd_comp"] = mountOsdComp;
  window.TesseractViz["ablation_osd_algo"] = mountOsdAlgo;
  window.TesseractViz["bp_comp_algo"] = mountBpComp;
  window.TesseractViz["osd_comp_algo"] = mountOsdComp;
  window.TesseractViz["bp_osd_isd_pipeline"] = mountBpOsdIsdPipeline;

  function registerAll() {
    if (window.SlideEngine && typeof window.SlideEngine.registerAnimation === "function") {
      window.SlideEngine.registerAnimation("bp_comp", mountBpComp);
      window.SlideEngine.registerAnimation("bp_algo", mountBpAlgo);
      window.SlideEngine.registerAnimation("osd_comp", mountOsdComp);
      window.SlideEngine.registerAnimation("osd_algo", mountOsdAlgo);
      window.SlideEngine.registerAnimation("ablation_bp_comp", mountBpComp);
      window.SlideEngine.registerAnimation("ablation_bp_algo", mountBpAlgo);
      window.SlideEngine.registerAnimation("ablation_osd_comp", mountOsdComp);
      window.SlideEngine.registerAnimation("ablation_osd_algo", mountOsdAlgo);
      window.SlideEngine.registerAnimation("bp_comp_algo", mountBpComp);
      window.SlideEngine.registerAnimation("osd_comp_algo", mountOsdComp);
      window.SlideEngine.registerAnimation("bp_osd_isd_pipeline", mountBpOsdIsdPipeline);
    }
  }
  registerAll();
  document.addEventListener("DOMContentLoaded", registerAll);
})();
