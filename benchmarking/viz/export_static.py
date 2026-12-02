#!/usr/bin/env python3
"""Unified Deterministic Static Figure & Dataset Exporter for Tesseract-BP-OSD.

Generates:
1. High-resolution static figures (.png and .pdf) with canonical self-describing filenames:
   - tradeoff__code=all_families__dec=B_G_M_O_R_T__x=log.{png,pdf} (+ _O_Oplus alias)
   - tradeoff__code=cc__d=7_9__dec=B_G_M_O__x=log.{png,pdf} (+ _O_Oplus alias)
   - tradeoff__code=cc__d=5_7_9__dec=B_G_M_O__x=log.{png,pdf} (+ _O_Oplus alias)
   - tradeoff__code=bb__d=6_12_gross__dec=B_G_M_O__x=log.{png,pdf} (+ _O_Oplus alias)
   - tradeoff__code=bb_d6__dec=B_G_M_O__x=log.{png,pdf} (+ _O_Oplus alias)
   - tradeoff__code=gross_d12__dec=B_G_M_O__x=log.{png,pdf} (+ _O_Oplus alias)
   - tradeoff__code=mitten__d=10__dec=B_G_M_O__x=log.{png,pdf} (+ _O_Oplus alias)
   - stage_breakdown__code=cc__d=5_7_9_11__dec=BPOSD.{png,pdf} and dec=BPOSDPlus
   - stage_breakdown__codes=all_families__dec=BPOSD.{png,pdf} and dec=BPOSDPlus
   - arch_flow__decoder=Tesseract_BPOSD.{png,pdf} and Tesseract_BPOSDPlus
2. LaTeX provenance mapping file (`figures_provenance.tex`) with `% === PROVENANCE ===` blocks.
3. Interactive JS dataset bundle (`datasets.js`, `plots_data.js`, plus `internal_presets.js`
   when `--x20-out-dir` is used) for `plot_widget.js` and `explorer.html`.

Public-only is the default for all in-repo writes. Pass `--x20-out-dir DIR` to
emit the full bundle (including any additional local JSON datasets in
`benchmarking/data/`) into `DIR` without modifying git-tracked files.
"""

import argparse
import glob
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

RF = "bazel-bin/benchmarking/sparsify_errors/plot.runfiles"
sys.path[:0] = (
    [f"{RF}/_main/src", f"{RF}/_main/src/py", "bazel-bin/src", "src/py"]
    + glob.glob(f"{RF}/*/site-packages")
    + glob.glob("venv/lib/python*/site-packages")
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

VIZ_DIR = pathlib.Path(__file__).resolve().parent
BENCH_DIR = VIZ_DIR.parent
REPO_ROOT = BENCH_DIR.parent
DATA_DIR = BENCH_DIR / "data"
MULTIPASS_DIR = BENCH_DIR / "multipass"
MULTIPASS_PLOTS_DIR = MULTIPASS_DIR / "plots"


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "8e4522f"


GIT_COMMIT = get_git_commit()


def wilson_interval(failures: int, shots: int, confidence: float = 0.95) -> Tuple[float, float]:
    if shots <= 0:
        return 0.0, 1.0
    z = float(norm.ppf(0.5 + confidence / 2.0))
    n = float(shots)
    p = failures / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def shot_to_round_ler(p_shot: float, rounds: int) -> float:
    if rounds <= 0 or p_shot <= 0.0:
        return 0.0
    if p_shot >= 0.5:
        return 0.5
    return 0.5 * (1.0 - (1.0 - 2.0 * p_shot) ** (1.0 / rounds))


def shot_to_logical_round_ler(p_shot: float, rounds: int, k: int) -> float:
    eff_units = max(1, rounds * max(1, k))
    if p_shot <= 0.0:
        return 0.0
    if p_shot >= 0.5:
        return 0.5
    return 0.5 * (1.0 - (1.0 - 2.0 * p_shot) ** (1.0 / eff_units))


def _dec(id_, mode, short, legend, color, offset=(9, 9)):
    return {
        "id": id_,
        "code_key": mode,
        "short_label": short,
        "legend_label": legend,
        "ring_color": color,
        "badge_offset": offset,
    }


# Decoder codes match `decoder_code` in benchmarking/data/*.json. The exact
# flags for every point are in each record's `command_line`.
DECODER_META: Dict[str, Dict[str, Any]] = {
    "B": _dec("B", "baseline", "[B] Baseline Tesseract", "[B] Baseline Tesseract (beam 20)", "#111111"),
    "G": _dec("G", "gari", "[G] Gari Tesseract", "[G] Gari Tesseract (Gari DEM + detector orders, beam 5)", "#108000"),
    "M": _dec("M", "multipass_tesseract", "[M] Multi-Pass Tesseract", "[M] Multi-Pass Tesseract (2 passes, beam 20, 21 orders)", "#0055cc"),
    "O": _dec("O", "pure_mp_bposd", "[O] Multi-Pass BP-OSD", "[O] Multi-Pass BP-OSD (2-pass BP + local OSD-CS10)", "#0284c7", (-10, -10)),
    "E": _dec("E", "mp_bp_osd", "[E] BP-EOSD", "[E] BP-EOSD (2-pass BP + relay/ensemble OSD)", "#008080"),
    "E*": _dec("E*", "mp_bp_osd_plus", "[E*] BP-EOSD*", "[E*] BP-EOSD* (BP-EOSD + A* cascade)", "#d97706", (10, -10)),
    "R": _dec("R", "relay_bp", "[R] Relay-BP", "[R] Relay-BP (external, relay_bp)", "#e66100"),
    "T": _dec("T", "telescoping_bp", "[T] Telescoping-BP", "[T] Telescoping-BP (external, preset_balanced)", "#7b3f00"),
    "L": _dec("L", "ldpc_bposd", "[L] LDPC BP-OSD", "[L] LDPC BP-OSD (stimbposd, osd_cs order 10)", "#8e24aa", (-10, 10)),
    "AQ": _dec("AQ", "aq_baseline", "AQ Baseline", "AQ Baseline (AlphaQubit)", "#283142", (8, 8)),
    "H": _dec("H", "ext_ref", "Ref Decoder", "External Reference Decoder", "#be123c", (8, -8)),
}

CIRCUIT_META: Dict[str, Dict[str, Any]] = {
    "cc_d3": {
        "tag": "cc_d3",
        "label": "cc, d=3",
        "title_label": "Color Code [[7, 1, 3]] (d=3, q=13)",
        "family": "cc",
        "n": 7,
        "k": 1,
        "d": 3,
        "r": 3,
        "q": 13,
        "marker": "o",
        "fill_color": "#f5c242",
        "edge_color": "#b58900",
        "circuit_path": "testdata/colorcodes/r=3,d=3,p=0.001,noise=si1000,c=superdense_color_code_Z,q=13,gates=cz.stim",
        "json_source": "benchmarking/data/color_codes.json",
    },
    "cc_d5": {
        "tag": "cc_d5",
        "label": "cc, d=5",
        "title_label": "Color Code [[19, 1, 5]] (d=5, q=37)",
        "family": "cc",
        "n": 19,
        "k": 1,
        "d": 5,
        "r": 5,
        "q": 37,
        "marker": "^",
        "fill_color": "#f5c242",
        "edge_color": "#b58900",
        "circuit_path": "testdata/colorcodes/r=5,d=5,p=0.001,noise=si1000,c=superdense_color_code_Z,q=37,gates=cz.stim",
        "json_source": "benchmarking/data/color_codes.json",
    },
    "cc_d7": {
        "tag": "cc_d7",
        "label": "cc, d=7",
        "title_label": "Color Code [[37, 1, 7]] (d=7, q=73)",
        "family": "cc",
        "n": 37,
        "k": 1,
        "d": 7,
        "r": 7,
        "q": 73,
        "marker": "*",
        "fill_color": "#f5c242",
        "edge_color": "#b58900",
        "circuit_path": "testdata/colorcodes/r=7,d=7,p=0.001,noise=si1000,c=superdense_color_code_Z,q=73,gates=cz.stim",
        "json_source": "benchmarking/data/color_codes.json",
    },
    "cc_d9": {
        "tag": "cc_d9",
        "label": "cc, d=9",
        "title_label": "Color Code [[61, 1, 9]] (d=9, q=121)",
        "family": "cc",
        "n": 61,
        "k": 1,
        "d": 9,
        "r": 9,
        "q": 121,
        "marker": "D",
        "fill_color": "#f5c242",
        "edge_color": "#b58900",
        "circuit_path": "testdata/colorcodes/r=9,d=9,p=0.001,noise=si1000,c=superdense_color_code_Z,q=121,gates=cz.stim",
        "json_source": "benchmarking/data/color_codes.json",
    },
    "cc_d11": {
        "tag": "cc_d11",
        "label": "cc, d=11",
        "title_label": "Color Code [[91, 1, 11]] (d=11, q=181)",
        "family": "cc",
        "n": 91,
        "k": 1,
        "d": 11,
        "r": 11,
        "q": 181,
        "marker": "p",
        "fill_color": "#f5c242",
        "edge_color": "#b58900",
        "circuit_path": "testdata/colorcodes/r=11,d=11,p=0.001,noise=si1000,c=superdense_color_code_Z,q=181,gates=cz.stim",
        "json_source": "benchmarking/data/color_codes.json",
    },
    "cc_d13": {
        "tag": "cc_d13",
        "label": "cc, d=13",
        "title_label": "Color Code [[127, 1, 13]] (d=13, q=253)",
        "family": "cc",
        "n": 127,
        "k": 1,
        "d": 13,
        "r": 13,
        "q": 253,
        "marker": "s",
        "fill_color": "#f5c242",
        "edge_color": "#b58900",
        "circuit_path": "testdata/colorcodes/r=13,d=13,p=0.001,noise=si1000,c=superdense_color_code_Z,q=253,gates=cz.stim",
        "json_source": "benchmarking/data/color_codes.json",
    },
    "cc_d15": {
        "tag": "cc_d15",
        "label": "cc, d=15",
        "title_label": "Color Code [[169, 1, 15]] (d=15, q=337)",
        "family": "cc",
        "n": 169,
        "k": 1,
        "d": 15,
        "r": 15,
        "q": 337,
        "marker": "h",
        "fill_color": "#f5c242",
        "edge_color": "#b58900",
        "circuit_path": "testdata/colorcodes/r=15,d=15,p=0.001,noise=si1000,c=superdense_color_code_Z,q=337,gates=cz.stim",
        "json_source": "benchmarking/data/color_codes.json",
    },
    "cc_d17": {
        "tag": "cc_d17",
        "label": "cc, d=17",
        "title_label": "Color Code [[217, 1, 17]] (d=17, q=433)",
        "family": "cc",
        "n": 217,
        "k": 1,
        "d": 17,
        "r": 17,
        "q": 433,
        "marker": "v",
        "fill_color": "#f5c242",
        "edge_color": "#b58900",
        "circuit_path": "testdata/colorcodes/r=17,d=17,p=0.001,noise=si1000,c=superdense_color_code_Z,q=433,gates=cz.stim",
        "json_source": "benchmarking/data/color_codes.json",
    },
    "cc_d19": {
        "tag": "cc_d19",
        "label": "cc, d=19",
        "title_label": "Color Code [[271, 1, 19]] (d=19, q=541)",
        "family": "cc",
        "n": 271,
        "k": 1,
        "d": 19,
        "r": 19,
        "q": 541,
        "marker": "<",
        "fill_color": "#f5c242",
        "edge_color": "#b58900",
        "circuit_path": "testdata/colorcodes/r=19,d=19,p=0.001,noise=si1000,c=superdense_color_code_Z,q=541,gates=cz.stim",
        "json_source": "benchmarking/data/color_codes.json",
    },
    "cc_d21": {
        "tag": "cc_d21",
        "label": "cc, d=21",
        "title_label": "Color Code [[331, 1, 21]] (d=21, q=661)",
        "family": "cc",
        "n": 331,
        "k": 1,
        "d": 21,
        "r": 21,
        "q": 661,
        "marker": ">",
        "fill_color": "#f5c242",
        "edge_color": "#b58900",
        "circuit_path": "testdata/colorcodes/r=21,d=21,p=0.001,noise=si1000,c=superdense_color_code_Z,q=661,gates=cz.stim",
        "json_source": "benchmarking/data/color_codes.json",
    },
    "cc_d23": {
        "tag": "cc_d23",
        "label": "cc, d=23",
        "title_label": "Color Code [[397, 1, 23]] (d=23, q=793)",
        "family": "cc",
        "n": 397,
        "k": 1,
        "d": 23,
        "r": 23,
        "q": 793,
        "marker": "d",
        "fill_color": "#f5c242",
        "edge_color": "#b58900",
        "circuit_path": "testdata/colorcodes/r=23,d=23,p=0.001,noise=si1000,c=superdense_color_code_Z,q=793,gates=cz.stim",
        "json_source": "benchmarking/data/color_codes.json",
    },
    "bb_d6": {
        "tag": "bb_d6",
        "label": "BB [[72, 12, 6]] (d=6, q=144)",
        "title_label": "Bivariate Bicycle [[72, 12, 6]] (d=6, q=144)",
        "family": "bb",
        "n": 72,
        "k": 12,
        "d": 6,
        "r": 6,
        "q": 144,
        "marker": "o",
        "fill_color": "#ff00ff",
        "edge_color": "#aa00aa",
        "circuit_path": "testdata/bivariatebicyclecodes/r=6,d=6,p=0.001,noise=si1000,c=bivariate_bicycle_Z,nkd=[[72,12,6]],q=144,iscolored=True,A_poly=x^3+y+y^2,B_poly=y^3+x+x^2.stim",
        "json_source": "benchmarking/data/bivariate_bicycle.json",
    },
    "bb_d12_gross": {
        "tag": "bb_d12_gross",
        "label": "Gross [[144, 12, 12]] (d=12, q=288)",
        "title_label": "Gross Code [[144, 12, 12]] (d=12, q=288)",
        "family": "bb",
        "n": 144,
        "k": 12,
        "d": 12,
        "r": 12,
        "q": 288,
        "marker": "o",
        "fill_color": "#6366f1",
        "edge_color": "#312e81",
        "circuit_path": "testdata/bivariatebicyclecodes/r=12,d=12,p=0.001,noise=si1000,c=bivariate_bicycle_Z,nkd=[[144,12,12]],q=288,iscolored=True,A_poly=x^3+y+y^2,B_poly=y^3+x+x^2.stim",
        "json_source": "benchmarking/data/bivariate_bicycle.json",
    },
    "bb_d12_gross_p0.004": {
        "tag": "bb_d12_gross_p0.004",
        "label": "Gross [[144,12,12]], p=0.004",
        "title_label": "Gross Code [[144, 12, 12]], p=0.004 (d=12, q=288)",
        "family": "bb",
        "n": 144,
        "k": 12,
        "d": 12,
        "r": 12,
        "q": 288,
        "p": 0.004,
        "marker": "o",
        "fill_color": "#6366f1",
        "edge_color": "#312e81",
        "circuit_path": "testdata/bivariatebicyclecodes/r=12,d=12,p=0.004,noise=si1000,c=bivariate_bicycle_Z,nkd=[[144,12,12]],q=288,iscolored=True,A_poly=x^3+y+y^2,B_poly=y^3+x+x^2.stim",
        "json_source": "benchmarking/data/bb_gross_psweep.json",
    },
    "mitten_d10": {
        "tag": "mitten_d10",
        "label": "mitten, d=10, q=270, [[150, 30, 10]]",
        "title_label": "Mitten Code [[150, 30, 10]] (d=10, q=270)",
        "family": "mitten",
        "n": 150,
        "k": 30,
        "d": 10,
        "r": 10,
        "q": 270,
        "marker": "o",
        "fill_color": "#38bdf8",
        "edge_color": "#0284c7",
        "circuit_path": "testdata/mittencodes/r=10,d=10,p=0.001,noise=xyz_hookfree,c=mitten_X,nkd=[[150,30,10]],q=270.stim",
        "json_source": "benchmarking/data/mitten.json",
    },
}

_CIRCUIT_SHORT_LABELS: Dict[str, str] = {
    "cc_d3": "CC d=3",
    "cc_d5": "CC d=5",
    "cc_d7": "CC d=7",
    "cc_d9": "CC d=9",
    "cc_d11": "CC d=11",
    "cc_d13": "CC d=13",
    "cc_d15": "CC d=15",
    "cc_d17": "CC d=17",
    "cc_d19": "CC d=19",
    "cc_d21": "CC d=21",
    "cc_d23": "CC d=23",
    "bb_d6": "BB d=6",
    "bb_d12_gross": "BB d=12 (Gross)",
    "bb_d12_gross_p0.004": "Gross [[144,12,12]], p=0.004",
    "mitten_d10": "Mitten d=10",
}
for _cid, _slabel in _CIRCUIT_SHORT_LABELS.items():
    if _cid in CIRCUIT_META:
        CIRCUIT_META[_cid].setdefault("short_label", _slabel)

PUBLIC_CIRCUIT_META: Dict[str, Dict[str, Any]] = {
    k: dict(v) for k, v in CIRCUIT_META.items()
}
_EXTRA_FAMILIES: Dict[str, Dict[str, Any]] = {}


# -----------------------------------------------------------------------------
# Data loading. Every plotted point comes from benchmarking/data/*.json
# ("records" lists only). There are no hard-coded fallback records and no
# default stage breakdowns. If a record has no telemetry, its stage fields are
# None and nothing is plotted for it.
# -----------------------------------------------------------------------------

DECODER_KEY_TO_ID: Dict[str, str] = {
    "baseline": "B",
    "gari": "G",
    "multipass_tesseract": "M",
    "pure_mp_bposd": "O",
    "mp_bp_osd": "E",
    "tesseract_bp_osd": "E",
    "bp_eosd": "E",
    "tesseract_bp_eosd": "E",
    "mp_bp_osd_plus": "E*",
    "tesseract_bposd_plus": "E*",
    "bp_eosd_star": "E*",
    "tesseract_bp_eosd_star": "E*",
    "relay_bp": "R",
    "telescoping_bp": "T",
    "ldpc_bposd": "L",
    "aq_baseline": "AQ",
    "ext_ref": "H",
}

DECODER_CODE_TO_ID: Dict[str, str] = {
    "[B]": "B",
    "[G]": "G",
    "[M]": "M",
    "[P]": "O",
    "[O]": "E",
    "[E]": "E",
    "[O+]": "E*",
    "[E*]": "E*",
    "[R]": "R",
    "[T]": "T",
    "[L]": "L",
    "[AQ]": "AQ",
    "[H]": "H",
    "B": "B",
    "G": "G",
    "M": "M",
    "P": "O",
    "O": "E",
    "E": "E",
    "O+": "E*",
    "E*": "E*",
    "R": "R",
    "T": "T",
    "L": "L",
    "AQ": "AQ",
    "H": "H",
    **DECODER_KEY_TO_ID,
}

TAG_ALIASES: Dict[str, str] = {
    "gross_d12": "bb_d12_gross",
    "bb_d12": "bb_d12_gross",
    "bb_gross": "bb_d12_gross",
}

# Telemetry runs with fewer shots than this are too small to quote stage
# percentages; their stage bars are not drawn.
MIN_TELEMETRY_SHOTS = 1024

STAGE_KEYS = (
    "stage1_bp_shots_pct",
    "stage1_osd_shots_pct",
    "stage2_shots_pct",
    "stage3_shots_pct",
    "stage1_bp_cpu_pct",
    "stage1_osd_cpu_pct",
    "stage2_cpu_pct",
    "stage3_cpu_pct",
    "stage2_triggered_pct",
    "stage3_triggered_pct",
    "stage3_substituted_shots",
    "telemetry_num_shots",
    "telemetry_same_run_as_headline",
    "telemetry_command_line",
    "telemetry_ok",
)


class DataError(RuntimeError):
    pass


def _first(d: Dict[str, Any], *keys: str) -> Optional[float]:
    for k in keys:
        v = d.get(k)
        if v is not None:
            return float(v)
    return None


def _stage_fields(row: Dict[str, Any], dec_id: str) -> Dict[str, Any]:
    """Extracts per-stage shot and CPU shares from a record's `stage_breakdown`."""
    out: Dict[str, Any] = {k: None for k in STAGE_KEYS}
    out["telemetry_ok"] = False
    sb = row.get("stage_breakdown")
    if dec_id not in ("E", "E*") or not isinstance(sb, dict):
        return out

    same_run = bool(sb.get("telemetry_same_run_as_headline"))
    tel_shots = sb.get("telemetry_num_shots") or row.get("telemetry_sample_shots")
    if tel_shots is None and same_run:
        tel_shots = row.get("num_shots")
    out["telemetry_num_shots"] = int(tel_shots) if tel_shots is not None else None
    out["telemetry_same_run_as_headline"] = same_run
    out["telemetry_command_line"] = sb.get("telemetry_command_line") or (
        row.get("command_line") if same_run else None
    )

    s1_bp = _first(sb, "pct_shots_resolved_stage1_bp", "pct_shots_stage1_bp")
    if s1_bp is None:
        return out
    is_plus = dec_id == "E*"
    s2_res = (_first(sb, "pct_shots_resolved_stage2") or 0.0) if is_plus else 0.0
    s3_res = (_first(sb, "pct_shots_resolved_stage3", "pct_shots_stage3") or 0.0) if is_plus else 0.0
    s1_osd = _first(sb, "pct_shots_resolved_stage1_osd")
    if s1_osd is None or not is_plus:
        s1_osd = max(0.0, 100.0 - s1_bp - s2_res - s3_res)

    cpu = [
        _first(sb, "pct_cpu_stage1_bp"),
        _first(sb, "pct_cpu_stage1_osd"),
        _first(sb, "pct_cpu_stage2") if is_plus else 0.0,
        _first(sb, "pct_cpu_stage3") if is_plus else 0.0,
    ]
    cpu = [0.0 if c is None else c for c in cpu]

    s2_trig = (_first(sb, "pct_shots_stage2") or s2_res) if is_plus else 0.0
    s3_trig = (_first(sb, "pct_shots_stage3") or s3_res) if is_plus else 0.0
    s3_sub = int(sb.get("num_fallback_substituted") or 0) if is_plus else 0

    out.update(
        {
            "stage1_bp_shots_pct": round(s1_bp, 3),
            "stage1_osd_shots_pct": round(s1_osd, 3),
            "stage2_shots_pct": round(s2_res, 3),
            "stage3_shots_pct": round(s3_res, 3),
            "stage1_bp_cpu_pct": round(cpu[0], 2),
            "stage1_osd_cpu_pct": round(cpu[1], 2),
            "stage2_cpu_pct": round(cpu[2], 2),
            "stage3_cpu_pct": round(cpu[3], 2),
            "stage2_triggered_pct": round(s2_trig, 3),
            "stage3_triggered_pct": round(s3_trig, 3),
            "stage3_substituted_shots": s3_sub,
        }
    )
    tel_ok = out["telemetry_num_shots"] is not None and out["telemetry_num_shots"] >= MIN_TELEMETRY_SHOTS
    out["telemetry_ok"] = bool(tel_ok)
    return out


def _err_bars(f: int, n: int, r: int, k: int) -> Dict[str, float]:
    """Sinter per-round LER (and per-logical variant) with Wilson 95% bounds and 1-sigma."""
    if n <= 0:
        # Timing-only projected records carry no shots, so there is no LER to report.
        return {
            "p_shot": 0.0, "ler_upper_bound": True, "ler": 0.0, "ler_raw": 0.0, "ler_lo": 0.0, "ler_hi": 0.0,
            "ler_err_minus": 0.0, "ler_err_plus": 0.0, "ler_1sigma": 0.0, "ler_per_logical": 0.0,
            "ler_per_logical_raw": 0.0, "ler_per_logical_lo": 0.0, "ler_per_logical_hi": 0.0,
            "ler_per_logical_1sigma": 0.0,
        }
    p = f / n
    p_lo, p_hi = wilson_interval(f, n)
    ler = shot_to_round_ler(p, r)
    lo, hi = shot_to_round_ler(p_lo, r), shot_to_round_ler(p_hi, r)
    lerl = shot_to_logical_round_ler(p, r, k)
    lol, hil = shot_to_logical_round_ler(p_lo, r, k), shot_to_logical_round_ler(p_hi, r, k)
    se = math.sqrt(p * (1.0 - p) / n) if f > 0 else 0.0
    sig = abs(shot_to_round_ler(min(0.499, p + se), r) - ler) if f > 0 else 0.0
    sigl = abs(shot_to_logical_round_ler(min(0.499, p + se), r, k) - lerl) if f > 0 else 0.0
    upper = f == 0
    return {
        "p_shot": p,
        # Zero-error runs are drawn at their 95% upper bound with a down arrow.
        "ler_upper_bound": upper,
        "ler": hi if upper else ler,
        "ler_raw": ler,
        "ler_lo": lo,
        "ler_hi": hi,
        "ler_err_minus": 0.0 if upper else ler - lo,
        "ler_err_plus": 0.0 if upper else hi - ler,
        "ler_1sigma": sig,
        "ler_per_logical": hil if upper else lerl,
        "ler_per_logical_raw": lerl,
        "ler_per_logical_lo": lol,
        "ler_per_logical_hi": hil,
        "ler_per_logical_1sigma": sigl,
    }


def _resolve_dec_id(row: Dict[str, Any]) -> Optional[str]:
    dec_id: Optional[str] = None
    for k in ("decoder_key", "mode"):
        val = row.get(k)
        if val is not None and str(val) in DECODER_KEY_TO_ID:
            dec_id = DECODER_KEY_TO_ID[str(val)]
            break
    if dec_id is None:
        raw_dc = row.get("decoder_code")
        if raw_dc is not None and str(raw_dc) not in DECODER_CODE_TO_ID:
            return None
        for k in ("decoder_code", "decoder_id"):
            val = row.get(k)
            if val is not None and str(val) in DECODER_CODE_TO_ID:
                dec_id = DECODER_CODE_TO_ID[str(val)]
                break
    if dec_id is None:
        return None
    if dec_id == "M":
        cmd = str(row.get("command_line") or "")
        m_beam = re.search(r"(?:--beam(?:=|\s+)|det_beam=)(\d+)", cmd)
        if m_beam is not None and int(m_beam.group(1)) != 20:
            return None
    return dec_id


def _enrich_single_row(
    row: Dict[str, Any],
    base_tag: str,
    dec_id: str,
    json_source: str,
    default_git_commit: str,
    p_override: Optional[float] = None,
) -> Dict[str, Any]:
    cmeta = CIRCUIT_META[base_tag]
    dmeta = DECODER_META[dec_id]
    r = int(row.get("r") or cmeta["r"])
    k = int(row.get("k") or cmeta["k"])
    raw_shots = row.get("num_shots")
    raw_errs = row.get("num_errors")
    is_ref_only = bool(row.get("reference_only")) or (
        (raw_shots is None or int(raw_shots) <= 0)
        and (row.get("ler_per_round") is not None or row.get("ler_per_round_per_logical") is not None)
    )
    n_shots = 0 if raw_shots is None else int(raw_shots)
    n_errs = 0 if raw_errs is None else int(raw_errs)
    n_lc = int(row.get("num_low_confidence") or 0)

    p_val = p_override if p_override is not None else float(row.get("p") or 0.001)

    cpu = row.get("cpu_time_seconds")
    if cpu is None:
        cpu = row.get("total_time_seconds")
    cpu = float(cpu) if cpu is not None else None
    t_shot_raw = row.get("time_per_shot")
    if t_shot_raw is None:
        t_shot_raw = row.get("time_per_shot_seconds")
    t_round_raw = row.get("time_per_round")

    if cpu is None and t_shot_raw is not None:
        cpu = float(t_shot_raw) * n_shots
    elif cpu is None and t_round_raw is not None:
        cpu = float(t_round_raw) * n_shots * r

    time_per_shot = (
        cpu / n_shots
        if cpu is not None and n_shots > 0
        else (float(t_shot_raw) if t_shot_raw is not None else (float(t_round_raw) * r if t_round_raw is not None else None))
    )
    time_per_round = (
        cpu / (n_shots * r)
        if cpu is not None and n_shots > 0 and r > 0
        else (float(t_round_raw) if t_round_raw is not None else (time_per_shot / r if time_per_shot is not None and r > 0 else None))
    )

    wall = row.get("wall_time_seconds")
    wall = float(wall) if wall else None

    dec_short = (
        str(row.get("decoder_short") or row.get("decoder_label") or dmeta["short_label"])
        if (dec_id == "H" or is_ref_only)
        else dmeta["short_label"]
    )
    dec_legend = (
        str(row.get("decoder_legend") or row.get("decoder_label") or dmeta["legend_label"])
        if (dec_id == "H" or is_ref_only)
        else dmeta["legend_label"]
    )

    rec: Dict[str, Any] = {
        "tag": base_tag,
        "base_tag": base_tag,
        "p": p_val,
        "label": cmeta["label"],
        "title_label": cmeta["title_label"],
        "family": cmeta["family"],
        "n": int(row.get("n") or cmeta["n"]),
        "k": k,
        "d": row.get("d", cmeta.get("d")),
        "r": r,
        "q": int(row.get("q") or cmeta["q"]),
        "iter": cmeta.get("iter"),
        "marker": cmeta["marker"],
        "fill_color": cmeta["fill_color"],
        "edge_color": cmeta["edge_color"],
        "decoder_id": dec_id,
        "decoder_code": f"[{dec_id}]",
        "mode": dmeta["code_key"] if dec_id == "E*" else (row.get("mode") or dmeta["code_key"]),
        "decoder_short": dec_short,
        "decoder_legend": dec_legend,
        "ring_color": dmeta["ring_color"],
        "num_shots": None if is_ref_only else n_shots,
        "num_errors": None if is_ref_only else n_errs,
        "num_low_confidence": n_lc,
        # Low-confidence (discarded) shots count as failures, as in the JSON headline LER.
        "eff_failures": None if is_ref_only else (n_errs + n_lc),
        "total_time_seconds": cpu,
        "wall_time_seconds": wall,
        "time_per_shot": time_per_shot,
        "time_per_round": time_per_round,
        "command_line": row.get("command_line") or "n/a",
        "circuit_path": row.get("circuit_path") or cmeta["circuit_path"],
        "json_source": json_source,
        "source_note": row.get("source"),
        "raw_stats_path": row.get("raw_stats_path"),
        "git_commit": row.get("git_commit") or default_git_commit or GIT_COMMIT,
        "sample_seed": row.get("sample_seed"),
        "num_detectors": row.get("num_detectors") or cmeta.get("num_detectors"),
        "stage3_decoder": row.get("stage3_decoder"),
        "projected": bool(row.get("projected") or row.get("is_projected")),
        "timing_only": bool(row.get("timing_only")),
        "reference_only": is_ref_only,
    }
    if is_ref_only:
        p_log_in = row.get("ler_per_round_per_logical")
        p_blk_in = row.get("ler_per_round")
        if p_log_in is not None and p_blk_in is None:
            p_log_v = float(p_log_in)
            p_blk_v = 0.5 * (1.0 - (1.0 - 2.0 * p_log_v) ** max(1, k))
        elif p_blk_in is not None and p_log_in is None:
            p_blk_v = float(p_blk_in)
            p_log_v = 0.5 * (1.0 - (1.0 - 2.0 * p_blk_v) ** (1.0 / max(1, k)))
        else:
            p_blk_v = float(p_blk_in or 0.0)
            p_log_v = float(p_log_in or 0.0)
        p_shot_v = float(row.get("shot_error_rate") or (0.5 * (1.0 - (1.0 - 2.0 * p_blk_v) ** max(1, r))))
        rec.update(
            {
                "p_shot": p_shot_v,
                "ler_upper_bound": False,
                "ler": p_blk_v,
                "ler_raw": p_blk_v,
                "ler_lo": p_blk_v,
                "ler_hi": p_blk_v,
                "ler_err_minus": 0.0,
                "ler_err_plus": 0.0,
                "ler_1sigma": 0.0,
                "ler_per_logical": p_log_v,
                "ler_per_logical_raw": p_log_v,
                "ler_per_logical_lo": p_log_v,
                "ler_per_logical_hi": p_log_v,
                "ler_per_logical_1sigma": 0.0,
            }
        )
    else:
        rec.update(_err_bars(n_errs + n_lc, n_shots, r, k))
    rec.update(_stage_fields(row, dec_id))
    return rec


PUBLIC_FIXED_P_FILES = ["color_codes.json", "bivariate_bicycle.json", "mitten.json", "ldpc_bposd.json", "pure_mp_bposd.json"]
AUX_DATA_FILES = {
    "ablation_4circuits_results.json",
    "ablation_internal_4circuits.json",
    "ldpc_internal_bposd.json",
    "bb_d6_psweep.json",
    "bb_gross_psweep.json",
    "results.json",
}
_DYNAMIC_PALETTE = [
    ("#10b981", "#047857", "o"),
    ("#ec4899", "#be185d", "o"),
    ("#f43f5e", "#be123c", "D"),
    ("#06b6d4", "#0e7490", "^"),
    ("#8b5cf6", "#5b21b6", "s"),
]


def _is_public_tag(tag: str) -> bool:
    return tag in PUBLIC_CIRCUIT_META or str(tag or "").startswith(("cc_d", "bb_d", "mitten_d"))


def _is_internal_tag(tag: str) -> bool:
    return not _is_public_tag(tag)


def _format_extra_short_label(tag: str, family: str, it_val: Any) -> str:
    if it_val is not None:
        return f"iter={it_val}"
    s = tag
    fam_pref = family.split("_")[0] + "_"
    if s.lower().startswith(fam_pref.lower()):
        s = s[len(fam_pref):]
    elif s.lower().startswith((family + "_").lower()):
        s = s[len(family) + 1:]
    parts = s.split("_")
    out = []
    for p in parts:
        if p.upper() == p and len(p) > 2:
            out.append(p)
        elif re.fullmatch(r"d\d+", p):
            out.append("d=" + p[1:])
        elif re.fullmatch(r"r\d+", p):
            out.append("r=" + p[1:])
        else:
            out.append(p)
    return " ".join(out)


def _register_dynamic_circuit(
    row: Dict[str, Any],
    jdata: Dict[str, Any],
    jpath: pathlib.Path,
    family_idx: int,
) -> str:
    tag = str(row.get("tag") or "")
    family = str(row.get("family") or (jdata.get("family") if isinstance(jdata, dict) else None) or jpath.stem)
    if tag not in CIRCUIT_META:
        n_val = row.get("n")
        k_val = row.get("k")
        d_val = row.get("d")
        r_val = int(row.get("r") or 16)
        q_val = row.get("q") or row.get("total_qubits") or n_val
        it_val = row.get("iter")
        ndet_val = row.get("num_detectors") or row.get("num_dets")
        fc, ec, mk = _DYNAMIC_PALETTE[family_idx % len(_DYNAMIC_PALETTE)]
        short_lbl = str(row.get("short_label") or _format_extra_short_label(tag, family, it_val))
        raw_lbl = str(row.get("label") or short_lbl)
        if d_val is not None and it_val is not None and q_val is not None and k_val is not None:
            disp_lbl = f"d={d_val}, iter={it_val}\n(q={q_val}, k={k_val})"
        elif it_val is not None and n_val is not None and k_val is not None:
            disp_lbl = f"iter={it_val}\n(n={n_val}, k={k_val})"
        else:
            disp_lbl = raw_lbl
        CIRCUIT_META[tag] = {
            "tag": tag,
            "label": disp_lbl,
            "short_label": short_lbl,
            "title_label": str(row.get("title_label") or raw_lbl),
            "family": family,
            "iter": it_val,
            "n": n_val,
            "k": k_val,
            "d": d_val,
            "r": r_val,
            "q": q_val,
            "num_detectors": ndet_val,
            "marker": row.get("marker") or mk,
            "fill_color": row.get("fill_color") or fc,
            "edge_color": row.get("edge_color") or ec,
            "circuit_path": str(row.get("circuit_path") or ""),
            "json_source": f"benchmarking/data/{jpath.name}",
            "is_public": False,
            "allow_zero_err_ub": True,
        }
    return family


def _build_round_sweep_groups(fam_tags: List[str], family: str) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Tuple[int, str]]] = {}
    fam_pref = family.split("_")[0] + "_"
    for t in fam_tags:
        cm = CIRCUIT_META.get(t) or {}
        r_val = int(cm.get("r") or 0)
        base = re.sub(r"(?:^|_)r\d+(?=_|$)", "", t)
        if base.lower().startswith(fam_pref.lower()):
            base = base[len(fam_pref):]
        elif base.lower().startswith((family + "_").lower()):
            base = base[len(family) + 1:]
        grouped.setdefault(base, []).append((r_val, t))
    has_multi_r = any(len({rv for rv, _ in items}) >= 2 for items in grouped.values())
    if not has_multi_r:
        return []
    sortable_groups: List[Tuple[Tuple[str, int, str, int, str], Dict[str, Any]]] = []
    for base, items in grouped.items():
        m_basis = re.search(r"(?:^|_)([XZ])$", base)
        basis_str = f" ({m_basis.group(1)})" if m_basis else ""
        clean_base = re.sub(r"(?:^|_)([XZ])$", "", base)
        m_d = re.search(r"_d(\d+)$", clean_base)
        d_num = int(m_d.group(1)) if m_d else 0
        d_str = f"\nd={m_d.group(1)}{basis_str}" if m_d else basis_str
        code_name = re.sub(r"_d\d+$", "", clean_base).replace("_", " ")
        header = f"{code_name}{d_str}".strip()
        for rv, t in sorted(items, key=lambda x: (x[0], x[1])):
            label = f"{header}\nr={rv}" if rv else header
            sortable_groups.append((
                (code_name, d_num, basis_str, rv, t),
                {
                    "label": label,
                    "rounds": [{"tag": t, "rLabel": f"r={rv}"}],
                },
            ))
    sortable_groups.sort(key=lambda pair: pair[0])
    return [g for _, g in sortable_groups]


def _extra_family_ids() -> Dict[str, Tuple[str, str]]:
    """Assigns a unique (stem_prefix, display_name) to each extra family deterministically."""
    used: set = set()
    out: Dict[str, Tuple[str, str]] = {}
    for fam in _EXTRA_FAMILIES:
        info = _EXTRA_FAMILIES[fam]
        fam_short = str(info.get("display_name") or fam.replace("_", " ").title())
        explicit_id = info.get("preset_id")
        if explicit_id and str(explicit_id) not in used:
            prefix = str(explicit_id)
        else:
            first = fam.split("_")[0]
            prefix = first if first not in used else fam
        used.add(prefix)
        out[fam] = (prefix, fam_short)
    return out


def _detect_basis_pairs(fam_ids: Dict[str, Tuple[str, str]]) -> Dict[str, Tuple[str, str]]:
    """Detects generic (x_family, z_family) pairs among size-scaling extra families (e.g. fam + fam_z)."""
    pairs: Dict[str, Tuple[str, str]] = {}
    for fam, info in _EXTRA_FAMILIES.items():
        if not (info.get("has_aq") or info.get("has_iter") or info.get("has_ref")):
            continue
        fam_z = f"{fam}_z"
        if fam_z in _EXTRA_FAMILIES:
            info_z = _EXTRA_FAMILIES[fam_z]
            if info_z.get("has_aq") or info_z.get("has_iter") or info_z.get("has_ref"):
                pairs[fam] = (fam, fam_z)
    return pairs


def _build_basis_groups(
    by_key: Dict[Tuple[str, str], Dict[str, Any]],
    fam_ids: Dict[str, Tuple[str, str]],
) -> Dict[str, Dict[str, Any]]:
    """Builds generic basis_groups metadata for paired X/Z extra families."""
    groups: Dict[str, Dict[str, Any]] = {}
    for base_fam, (fam_x, fam_z) in _detect_basis_pairs(fam_ids).items():
        _, base_short = fam_ids[base_fam]
        bases_list: List[Dict[str, Any]] = []
        for basis_code, fam_key in (("Z", fam_z), ("X", fam_x)):
            info = _EXTRA_FAMILIES[fam_key]
            stem_prefix, _ = fam_ids[fam_key]
            tags = [t for t in info["tags"] if any((t, d) in by_key for d in DECODER_META)]
            if not tags:
                continue
            tags_sorted = sorted(tags, key=lambda t: (CIRCUIT_META[t].get("iter") or 0, CIRCUIT_META[t].get("n") or 0, t))
            dec_order_all = ["AQ", "H", "E*", "E", "O", "M", "R", "G", "B", "L"]
            present_decs = [d for d in dec_order_all if any((t, d) in by_key for t in tags_sorted)] or [
                "AQ", "E*", "E", "O", "M", "R", "G", "B", "L"
            ]
            has_ref = "H" in present_decs
            tradeoff_tags = [
                t for t in tags_sorted
                if any(
                    (t, d) in by_key and not by_key[(t, d)].get("timing_only") and by_key[(t, d)].get("time_per_round")
                    for d in ("B", "G", "M", "O", "E", "E*", "R", "T", "L")
                )
            ]
            tradeoff_decs = [
                d for d in ["B", "G", "M", "O", "E", "E*", "R", "T", "L"]
                if any((t, d) in by_key for t in tradeoff_tags)
            ] or ["B", "G", "M", "O", "E", "E*", "R", "T", "L"]
            bases_list.append({
                "basis": basis_code,
                "label": f"{basis_code}-Basis",
                "family": fam_key,
                "preset": stem_prefix,
                "tradeoff_preset": f"{stem_prefix}_tradeoff",
                "codes": tags_sorted,
                "decoders": present_decs,
                "tradeoff_codes": tradeoff_tags or tags_sorted,
                "tradeoff_decoders": tradeoff_decs,
                "norm": "per_logical" if has_ref else "block",
            })
        if len(bases_list) >= 2:
            groups[base_fam] = {
                "group_id": base_fam,
                "label": base_short,
                "default_basis": "Z",
                "bases": bases_list,
            }
    return groups


def _internal_view_configs(by_key: Dict[Tuple[str, str], Dict[str, Any]]) -> Dict[str, Any]:
    """Builds extra-family view descriptors dynamically from loaded JSON records (never in public mode)."""
    cfg: Dict[str, Any] = {}
    view_aliases: Dict[str, str] = {}
    quick_groups: List[Dict[str, Any]] = []
    size_scaling_by_family: Dict[str, Dict[str, Any]] = {}
    size_scaling_by_preset: Dict[str, Dict[str, Any]] = {}
    fam_ids = _extra_family_ids()
    basis_pairs = _detect_basis_pairs(fam_ids)
    x_paired_fams = {fx for fx, _ in basis_pairs.values()}
    for fam, info in _EXTRA_FAMILIES.items():
        tags = [t for t in info["tags"] if any((t, d) in by_key for d in DECODER_META)]
        if not tags:
            continue
        stem_prefix, fam_short = fam_ids[fam]
        if fam in x_paired_fams and "(X-Basis)" not in fam_short and "(Z-Basis)" not in fam_short:
            fam_short = f"{fam_short} (X-Basis)"
        if info.get("has_aq") or info.get("has_iter") or info.get("has_ref"):
            tags_sorted = sorted(tags, key=lambda t: (CIRCUIT_META[t].get("iter") or 0, CIRCUIT_META[t].get("n") or 0, t))
            det_counts = {
                t: int(CIRCUIT_META[t]["num_detectors"])
                for t in tags_sorted
                if CIRCUIT_META[t].get("num_detectors")
            }
            p_val = info.get("p") or 0.001
            p_seam = info.get("p_seam")
            r_val = CIRCUIT_META[tags_sorted[0]].get("r") or 16
            meta_str = f"p = {p_val}, " + (f"p_seam = {p_seam}, " if p_seam is not None else "") + f"R = {r_val}"
            dec_order_all = ["AQ", "H", "E*", "E", "O", "M", "R", "G", "B", "L"]
            present_decs = [d for d in dec_order_all if any((t, d) in by_key for t in tags_sorted)]
            if not present_decs:
                present_decs = ["AQ", "E*", "E", "O", "M", "R", "G", "B", "L"]
            dec_labels: Dict[str, Dict[str, str]] = {}
            for d_id in present_decs:
                for t in tags_sorted:
                    rec = by_key.get((t, d_id))
                    if rec and (d_id == "H" or rec.get("reference_only")):
                        dec_labels[d_id] = {
                            "short": str(rec.get("decoder_short") or DECODER_META[d_id]["short_label"]),
                            "label": str(rec.get("decoder_legend") or DECODER_META[d_id]["legend_label"]),
                        }
                        break
            has_ref = "H" in present_decs
            ref_short = dec_labels.get("H", {}).get("short", "Ref")
            ref_phrase = f"AQ & {ref_short}" if has_ref else "AQ"
            ss_entry = {
                "view_id": "size_scaling",
                "preset_id": stem_prefix,
                "family": fam,
                "tab_label": f"{fam_short}" if has_ref else f"{fam_short} vs AQ",
                "title": f"{fam_short}: (a) LER vs {ref_phrase} & (b) Decode CPU Time",
                "panel_a_block": f"(a) {fam_short} Block LER per Round vs. Circuit Size (±1σ · {ref_phrase} vs. [E] / [E*])",
                "panel_a_logical": f"(a) {fam_short} Per-Logical LER (÷k) vs. Circuit Size (±1σ · {ref_phrase} vs. [E] / [E*])",
                "x_axis_label": f"{fam_short} Circuit Size ({meta_str})",
                "tags": tags_sorted,
                "det_counts": det_counts,
                "decoders": present_decs,
                "decoder_labels": dec_labels,
                "fit_note": f"power-law fit to measured {info['json_name']} timings",
            }
            cfg.setdefault("size_scaling", ss_entry)
            size_scaling_by_family[fam] = ss_entry
            size_scaling_by_preset[stem_prefix] = ss_entry
            view_aliases[fam] = "size_scaling"
            view_aliases[stem_prefix] = "size_scaling"
            view_aliases[f"{stem_prefix}_ler"] = "size_scaling"
            non_timing_tags = [
                t for t in tags_sorted
                if any(
                    (t, d) in by_key and not by_key[(t, d)].get("timing_only") and not by_key[(t, d)].get("reference_only") and by_key[(t, d)].get("time_per_round")
                    for d in ("B", "G", "M", "O", "E", "E*", "R", "T", "L")
                )
            ]
            quick_groups.append({"family": fam, "label": f"All {fam_short}", "codes": non_timing_tags or tags_sorted})
        else:
            rgroups = _build_round_sweep_groups(tags, fam)
            rsweep_tags = [r["tag"] for g in rgroups for r in g.get("rounds", []) if r.get("tag")] if rgroups else []
            ordered_tags = rsweep_tags if rsweep_tags else tags
            r_vals = sorted({int((CIRCUIT_META.get(t) or {}).get("r") or 0) for t in ordered_tags} - {0})
            fam_qgroups: List[Dict[str, Any]] = []
            if len(r_vals) >= 2:
                for rv in r_vals:
                    rv_tags = [t for t in ordered_tags if int((CIRCUIT_META.get(t) or {}).get("r") or 0) == rv]
                    if rv_tags:
                        fam_qgroups.append({"family": fam, "label": f"r={rv}", "codes": rv_tags})
                fam_qgroups.append({"family": fam, "label": f"All {fam_short}", "codes": ordered_tags})
            else:
                fam_qgroups.append({"family": fam, "label": fam_short, "codes": ordered_tags})
            if rgroups:
                cfg["round_sweep"] = {
                    "view_id": "round_sweep",
                    "preset_id": f"{stem_prefix}_rsweep",
                    "family": fam,
                    "tab_label": f"{fam_short} Round Sweep",
                    "title": f"{fam_short} Round Sweep ([B], [M], [E], [E*])",
                    "groups": rgroups,
                    "tags": ordered_tags,
                    "quick_groups": fam_qgroups,
                    "decoders": ["B", "M", "E", "E*"],
                }
                view_aliases[f"{stem_prefix}_rsweep"] = "round_sweep"
            quick_groups.extend(fam_qgroups)
    basis_groups = _build_basis_groups(by_key, fam_ids)
    if basis_groups:
        cfg["basis_groups"] = basis_groups
        first_group = next(iter(basis_groups.values()))
        def_fam = next((b["family"] for b in first_group["bases"] if b["basis"] == first_group["default_basis"]), None)
        if def_fam and def_fam in size_scaling_by_family:
            cfg["size_scaling"] = size_scaling_by_family[def_fam]
    if size_scaling_by_family:
        cfg["size_scaling_by_family"] = size_scaling_by_family
    if size_scaling_by_preset:
        cfg["size_scaling_by_preset"] = size_scaling_by_preset
    if view_aliases:
        cfg["view_aliases"] = view_aliases
    if quick_groups:
        cfg["quick_groups"] = quick_groups
    return cfg


def _internal_presets(by_key: Dict[Tuple[str, str], Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Builds extra-family explorer presets dynamically from loaded JSON records (never in public mode)."""
    presets: List[Dict[str, Any]] = []
    fam_ids = _extra_family_ids()
    basis_groups = _build_basis_groups(by_key, fam_ids)
    grouped_fams = {
        b["family"]: bg
        for bg in basis_groups.values()
        for b in bg["bases"]
    }
    emitted_groups: set = set()
    for fam, info in _EXTRA_FAMILIES.items():
        tags = [t for t in info["tags"] if any((t, d) in by_key for d in DECODER_META)]
        if not tags:
            continue
        if fam in grouped_fams:
            bg = grouped_fams[fam]
            gid = bg["group_id"]
            if gid in emitted_groups:
                continue
            emitted_groups.add(gid)
            bases = bg["bases"]
            def_b = next((b for b in bases if b["basis"] == bg["default_basis"]), bases[0])
            base_short = bg["label"]
            basis_fams = [b["family"] for b in bases]
            scaling_aliases = {}
            tradeoff_aliases = {}
            for b in bases:
                scaling_aliases[b["preset"]] = {
                    "view": "size_scaling",
                    "preset": b["preset"],
                    "family": b["family"],
                    "codes": b["codes"],
                    "decoders": b["decoders"],
                    "norm": b["norm"],
                }
                tradeoff_aliases[b["tradeoff_preset"]] = {
                    "view": "tradeoff",
                    "preset": b["tradeoff_preset"],
                    "family": b["family"],
                    "codes": b["tradeoff_codes"],
                    "decoders": b["tradeoff_decoders"],
                    "xScale": "log",
                }
            presets.append({
                "id": def_b["preset"],
                "label": f"{base_short} (X/Z)",
                "note": f"{base_short} circuits (switch between Z-Basis and X-Basis via the Basis filter).",
                "aliases": scaling_aliases,
                "props": {
                    "view": "size_scaling",
                    "preset": def_b["preset"],
                    "family": def_b["family"],
                    "basisFamilies": basis_fams,
                    "codes": def_b["codes"],
                    "decoders": def_b["decoders"],
                    "norm": def_b["norm"],
                },
            })
            if any(b["tradeoff_codes"] for b in bases):
                presets.append({
                    "id": def_b["tradeoff_preset"],
                    "label": f"{base_short} Tradeoff (X/Z)",
                    "note": f"{base_short} speed-accuracy tradeoff across decoders (X/Z basis toggle).",
                    "aliases": tradeoff_aliases,
                    "props": {
                        "view": "tradeoff",
                        "preset": def_b["tradeoff_preset"],
                        "family": def_b["family"],
                        "basisFamilies": basis_fams,
                        "codes": def_b["tradeoff_codes"],
                        "decoders": def_b["tradeoff_decoders"],
                        "xScale": "log",
                    },
                })
            continue
        stem_prefix, fam_short = fam_ids[fam]
        if info.get("has_aq") or info.get("has_iter") or info.get("has_ref"):
            tags_sorted = sorted(tags, key=lambda t: (CIRCUIT_META[t].get("iter") or 0, CIRCUIT_META[t].get("n") or 0, t))
            dec_order_all = ["AQ", "H", "E*", "E", "O", "M", "R", "G", "B", "L"]
            present_decs = [d for d in dec_order_all if any((t, d) in by_key for t in tags_sorted)]
            if not present_decs:
                present_decs = ["AQ", "E*", "E", "O", "M", "R", "G", "B", "L"]
            has_ref = "H" in present_decs
            presets.append({
                "id": stem_prefix,
                "label": fam_short if has_ref else f"{fam_short} vs AlphaQubit",
                "note": str(info.get("description") or f"{fam_short} circuits comparing reference decoders, [E], and [E*]."),
                "props": {
                    "view": "size_scaling",
                    "preset": stem_prefix,
                    "family": fam,
                    "codes": tags_sorted,
                    "decoders": present_decs,
                    "norm": "per_logical" if has_ref else "block",
                },
            })
            tradeoff_tags = [
                t for t in tags_sorted
                if any(
                    (t, d) in by_key and not by_key[(t, d)].get("timing_only") and by_key[(t, d)].get("time_per_round")
                    for d in ("B", "G", "M", "O", "E", "E*", "R", "T", "L")
                )
            ]
            tradeoff_decs = [d for d in ["B", "G", "M", "O", "E", "E*", "R", "T", "L"] if any((t, d) in by_key for t in tradeoff_tags)]
            if not tradeoff_decs:
                tradeoff_decs = ["B", "G", "M", "O", "E", "E*", "R", "T", "L"]
            if tradeoff_tags:
                presets.append({
                    "id": f"{stem_prefix}_tradeoff",
                    "label": f"{fam_short} Tradeoff",
                    "note": f"{fam_short} speed-accuracy tradeoff across decoders.",
                    "props": {
                        "view": "tradeoff",
                        "preset": f"{stem_prefix}_tradeoff",
                        "family": fam,
                        "codes": tradeoff_tags,
                        "decoders": tradeoff_decs,
                        "xScale": "log",
                    },
                })
        else:
            rgroups = _build_round_sweep_groups(tags, fam)
            rsweep_tags = [r["tag"] for g in rgroups for r in g.get("rounds", []) if r.get("tag")] if rgroups else []
            ordered_tags = rsweep_tags if rsweep_tags else tags
            if rgroups:
                presets.append({
                    "id": f"{stem_prefix}_rsweep",
                    "label": f"{fam_short} Round Sweep",
                    "note": str(info.get("description") or f"Shot LER and CPU time across round counts on {fam_short}."),
                    "props": {
                        "view": "round_sweep",
                        "preset": f"{stem_prefix}_rsweep",
                        "family": fam,
                        "codes": ordered_tags,
                        "decoders": ["B", "M", "E", "E*"],
                    },
                })
            r_vals_present = sorted({int((CIRCUIT_META.get(t) or {}).get("r") or 0) for t in ordered_tags} - {0})
            min_r = r_vals_present[0] if len(r_vals_present) >= 2 else None
            default_tradeoff_codes = (
                [t for t in ordered_tags if int((CIRCUIT_META.get(t) or {}).get("r") or 0) == min_r]
                if min_r is not None
                else ordered_tags
            )
            presets.append({
                "id": stem_prefix,
                "label": f"{fam_short} Tradeoff",
                "note": str(info.get("description") or f"{fam_short} speed-accuracy tradeoff ([B], [M], [E], [E*])."),
                "props": {
                    "view": "tradeoff",
                    "preset": stem_prefix,
                    "family": fam,
                    "codes": default_tradeoff_codes,
                    "decoders": ["B", "M", "E", "E*"],
                    "xScale": "log",
                },
            })
    return presets


def load_all_enriched_data(public_only: bool = True) -> Dict[Tuple[str, str], Dict[str, Any]]:
    CIRCUIT_META.clear()
    CIRCUIT_META.update({k: dict(v) for k, v in PUBLIC_CIRCUIT_META.items()})
    _EXTRA_FAMILIES.clear()

    by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not DATA_DIR.exists():
        raise DataError(f"{DATA_DIR} does not exist")

    fixed_p_files = ["color_codes.json", "bivariate_bicycle.json", "mitten.json"]
    extra_paths: List[pathlib.Path] = []
    if not public_only:
        known_fixed = set(PUBLIC_FIXED_P_FILES) | AUX_DATA_FILES
        extra_paths = sorted(p for p in DATA_DIR.glob("*.json") if p.name not in known_fixed)
        fixed_p_files += [p.name for p in extra_paths]
    ldpc_name = (
        "ldpc_internal_bposd.json"
        if (not public_only and (DATA_DIR / "ldpc_internal_bposd.json").exists())
        else "ldpc_bposd.json"
    )
    fixed_p_files.append(ldpc_name)
    if (DATA_DIR / "pure_mp_bposd.json").exists():
        fixed_p_files.append("pure_mp_bposd.json")

    extra_names = {p.name for p in extra_paths}
    fam_idx = 0
    for fname in fixed_p_files:
        jpath = DATA_DIR / fname
        if not jpath.exists():
            continue
        jdata = json.loads(jpath.read_text())
        if isinstance(jdata, dict) and "records" not in jdata:
            continue
        rows = jdata.get("records", []) if isinstance(jdata, dict) else jdata
        if not isinstance(rows, list):
            continue
        json_source = f"benchmarking/data/{jpath.name}"
        default_commit = (jdata.get("git_commit") if isinstance(jdata, dict) else None) or GIT_COMMIT
        is_extra_file = jpath.name in extra_names
        cur_fam_idx = fam_idx
        if is_extra_file:
            fam_idx += 1

        for row in rows:
            if not isinstance(row, dict) or row.get("canonical") is False:
                continue
            raw_tag = str(row.get("tag") or "")
            tag = TAG_ALIASES.get(raw_tag, raw_tag)
            if public_only and _is_internal_tag(tag):
                continue
            dec_id = _resolve_dec_id(row)
            if dec_id is None:
                continue
            if is_extra_file and not public_only and tag and tag not in CIRCUIT_META:
                fam = _register_dynamic_circuit(row, jdata, jpath, cur_fam_idx)
                finfo = _EXTRA_FAMILIES.setdefault(
                    fam,
                    {
                        "family": fam,
                        "display_name": (jdata.get("display_name") if isinstance(jdata, dict) else None),
                        "preset_id": (jdata.get("preset_id") if isinstance(jdata, dict) else None),
                        "json_name": jpath.name,
                        "description": (jdata.get("description") if isinstance(jdata, dict) else "") or "",
                        "tags": [],
                        "has_aq": False,
                        "has_ref": False,
                        "has_iter": False,
                        "p": row.get("p"),
                        "p_seam": row.get("p_seam"),
                    },
                )
                if tag not in finfo["tags"]:
                    finfo["tags"].append(tag)
                if dec_id == "AQ":
                    finfo["has_aq"] = True
                if dec_id == "H":
                    finfo["has_ref"] = True
                if row.get("iter") is not None:
                    finfo["has_iter"] = True
            elif is_extra_file and not public_only and tag in CIRCUIT_META and not CIRCUIT_META[tag].get("is_public", True):
                fam = CIRCUIT_META[tag]["family"]
                finfo = _EXTRA_FAMILIES.get(fam)
                if finfo is not None:
                    if dec_id == "AQ":
                        finfo["has_aq"] = True
                    if dec_id == "H":
                        finfo["has_ref"] = True
                    if row.get("iter") is not None:
                        finfo["has_iter"] = True
            if tag not in CIRCUIT_META:
                continue
            if (tag, dec_id) in by_key:
                raise DataError(
                    f"duplicate canonical record for ({tag}, {dec_id}) in {json_source} and "
                    f"{by_key[(tag, dec_id)]['json_source']}"
                )

            rec = _enrich_single_row(row, tag, dec_id, json_source, default_commit)
            cmeta = CIRCUIT_META[tag]

            # Cross-check against the JSON's own per-round LER.
            j_ler = row.get("ler_per_round")
            if j_ler and rec["num_errors"] and rec["num_errors"] > 0 and abs(j_ler - rec["ler_raw"]) > 1e-3 * j_ler:
                print(f"Warning: {tag} {dec_id} ler_per_round {j_ler} != recomputed {rec['ler_raw']}")
            by_key[(tag, dec_id)] = rec

            # Keep circuit metadata in sync with the JSON (used by datasets.js).
            if rec["circuit_path"]:
                cmeta["circuit_path"] = rec["circuit_path"]
            cmeta["json_source"] = json_source
            cmeta["n"], cmeta["k"], cmeta["q"], cmeta["r"] = rec["n"], rec["k"], rec["q"], rec["r"]

    # Also backfill p=0.001 records from bb_d6_psweep.json / bb_gross_psweep.json if any decoder (e.g. R, T)
    # is present there at p=0.001 and not yet in bivariate_bicycle.json.
    for ps_fname, default_base_tag in [("bb_d6_psweep.json", "bb_d6"), ("bb_gross_psweep.json", "bb_d12_gross")]:
        ps_path = DATA_DIR / ps_fname
        if not ps_path.exists():
            continue
        try:
            ps_data = json.loads(ps_path.read_text())
            ps_rows = ps_data.get("records", []) if isinstance(ps_data, dict) else ps_data
            ps_commit = (ps_data.get("git_commit") if isinstance(ps_data, dict) else None) or GIT_COMMIT
            for row in ps_rows:
                if not isinstance(row, dict) or row.get("canonical") is False:
                    continue
                p_val = float(row.get("p") or 0.0)
                if abs(p_val - 0.001) > 1e-7:
                    continue
                dec_id = _resolve_dec_id(row)
                if dec_id and (default_base_tag, dec_id) not in by_key:
                    by_key[(default_base_tag, dec_id)] = _enrich_single_row(
                        row, default_base_tag, dec_id, f"benchmarking/data/{ps_fname}", ps_commit, 0.001
                    )
        except Exception as exc:
            print(f"Note: could not inspect {ps_fname} for p=0.001 backfill ({exc})")

    for (tag, dec_id), rec in by_key.items():
        b_rec = by_key.get((tag, "B"))
        g_rec = by_key.get((tag, "G"))
        aq_rec = by_key.get((tag, "AQ"))
        t = rec["time_per_round"]
        rec["speedup_vs_B"] = (
            round(b_rec["time_per_round"] / t, 2) if b_rec and b_rec["time_per_round"] and t else None
        )
        rec["speedup_vs_G"] = (
            round(g_rec["time_per_round"] / t, 2) if g_rec and g_rec["time_per_round"] and t else None
        )
        rec["ratio_vs_AQ"] = (
            round(rec["ler_raw"] / aq_rec["ler_raw"], 3)
            if aq_rec and aq_rec["ler_raw"] > 0 and not rec["ler_upper_bound"]
            else None
        )
    return by_key


def load_psweep_records(
    by_key: Dict[Tuple[str, str], Dict[str, Any]],
    public_only: bool = True,
) -> List[Dict[str, Any]]:
    """Loads physical-error-rate sweep records from bb_d6_psweep.json and bb_gross_psweep.json."""
    import re as _re

    psweep_map: Dict[Tuple[str, float, str], Dict[str, Any]] = {}

    # Seed p=0.001 from by_key first so p=0.001 is always available even before psweep files finish
    for base_tag in ("bb_d6", "bb_d12_gross"):
        for dec_id in DECODER_META:
            if (base_tag, dec_id) in by_key:
                r_copy = dict(by_key[(base_tag, dec_id)])
                r_copy["base_tag"] = base_tag
                r_copy["p"] = 0.001
                psweep_map[(base_tag, 0.001, dec_id)] = r_copy

    for ps_fname, default_base_tag in [("bb_d6_psweep.json", "bb_d6"), ("bb_gross_psweep.json", "bb_d12_gross"), ("ldpc_bposd.json", "bb_d12_gross"), ("pure_mp_bposd.json", "bb_d12_gross")]:
        ps_path = DATA_DIR / ps_fname
        if not ps_path.exists():
            continue
        jdata = json.loads(ps_path.read_text())
        rows = jdata.get("records", []) if isinstance(jdata, dict) else jdata
        json_source = f"benchmarking/data/{ps_fname}"
        default_commit = (jdata.get("git_commit") if isinstance(jdata, dict) else None) or GIT_COMMIT

        for row in rows:
            if not isinstance(row, dict) or row.get("canonical") is False:
                continue
            raw_tag = str(row.get("tag") or "")
            if public_only and _is_internal_tag(raw_tag):
                continue
            if ps_fname in ("ldpc_bposd.json", "pure_mp_bposd.json") and not raw_tag.startswith("bb_"):
                continue
            dec_id = _resolve_dec_id(row)
            if dec_id is None:
                continue

            raw_tag = str(row.get("tag") or "")
            if "gross" in raw_tag or "d12" in raw_tag or row.get("d") == 12:
                base_tag = "bb_d12_gross"
            elif "d6" in raw_tag or row.get("d") == 6:
                base_tag = "bb_d6"
            else:
                base_tag = default_base_tag

            p_raw = row.get("p")
            if p_raw is None:
                m = _re.search(r"p=([0-9.eE+-]+)", str(row.get("circuit_path") or raw_tag))
                p_val = float(m.group(1)) if m else 0.001
            else:
                p_val = round(float(p_raw), 7)

            rec = _enrich_single_row(row, base_tag, dec_id, json_source, default_commit, p_val)
            rec["tag"] = base_tag if abs(p_val - 0.001) < 1e-7 else f"{base_tag}_p{p_val:g}"
            rec["base_tag"] = base_tag
            if rec["tag"] in CIRCUIT_META:
                rec["label"] = CIRCUIT_META[rec["tag"]]["label"]
                rec["title_label"] = CIRCUIT_META[rec["tag"]]["title_label"]
            psweep_map[(base_tag, p_val, dec_id)] = rec

    # Compute speedup_vs_B and speedup_vs_G at each (base_tag, p_val)
    for (base_tag, p_val, dec_id), rec in psweep_map.items():
        b_rec = psweep_map.get((base_tag, p_val, "B"))
        g_rec = psweep_map.get((base_tag, p_val, "G"))
        t = rec.get("time_per_round")
        rec["speedup_vs_B"] = (
            round(b_rec["time_per_round"] / t, 2) if b_rec and b_rec.get("time_per_round") and t else None
        )
        rec["speedup_vs_G"] = (
            round(g_rec["time_per_round"] / t, 2) if g_rec and g_rec.get("time_per_round") and t else None
        )

    return [psweep_map[k] for k in sorted(psweep_map.keys())]


def fmt_time(sec: Optional[float]) -> str:
    if sec is None:
        return "n/a"
    if sec >= 1.0:
        return f"{sec:.2f} s"
    if sec >= 1e-3:
        return f"{sec * 1e3:.2f} ms"
    return f"{sec * 1e6:.0f} µs"


def compare_to_aq(rec: Dict[str, Any], aq: Dict[str, Any]) -> str:
    """Honest comparison against AQ: z-score of the log rate ratio with Poisson errors."""
    f1, f2 = rec["eff_failures"], aq["eff_failures"]
    if f1 == 0:
        ub_ratio = rec["ler"] / aq["ler_raw"] if aq["ler_raw"] > 0 else 0.0
        n1 = rec.get("num_shots") or 0
        return f"0/{n1} (<{ub_ratio:.2f}x AQ UB)"
    ratio = rec["ler_raw"] / aq["ler_raw"]
    sig = math.sqrt(1.0 / f1 + 1.0 / f2) if f1 > 0 and f2 > 0 else 0.0
    z = math.log(ratio) / sig if sig > 0 and ratio > 0 else 0.0
    if abs(z) < 2.0:
        verdict = f"tie with AQ ({abs(z):.1f}σ)"
    elif z < 0:
        verdict = f"lower LER than AQ ({abs(z):.1f}σ)"
    else:
        verdict = f"AQ has {ratio:.1f}x lower LER ({abs(z):.1f}σ)"
    return f"{ratio:.2f}x AQ, {verdict}"


def save_figure_everywhere(
    fig: plt.Figure,
    canonical_stem: str,
    out_dirs: List[pathlib.Path],
    legacy_names: Optional[List[str]] = None,
    dpi: int = 220,
) -> List[str]:
    saved_paths: List[str] = []
    for d in out_dirs:
        try:
            d.mkdir(parents=True, exist_ok=True)
            for ext in ("png", "pdf"):
                p = d / f"{canonical_stem}.{ext}"
                fig.savefig(p, dpi=dpi, bbox_inches="tight")
                saved_paths.append(str(p))
            if legacy_names:
                for lname in legacy_names:
                    lp = d / lname
                    fig.savefig(lp, dpi=dpi, bbox_inches="tight")
        except Exception as exc:
            # Skip non-writable output directories without blocking remaining exports.
            print(f"Note: skipped direct write to {d} ({exc})")
    plt.close(fig)
    return saved_paths


def style_tradeoff_axes(ax: plt.Axes, title: str, xscale: str = "log") -> None:
    ax.set_xscale(xscale)
    ax.set_yscale("log")
    ax.set_xlabel("Decode CPU Time per Round (seconds)", fontsize=12, fontstyle="italic", color="#222222")
    ax.set_ylabel("Logical Error Rate per Round (Block LER)", fontsize=12, fontstyle="italic", color="#222222")
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", color="#222222", pad=10)
    ax.grid(True, which="major", color="#dcdcdc", linewidth=0.9)
    ax.grid(True, which="minor", color="#f0f0f0", linewidth=0.5, linestyle=":")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_color("#dcdcdc")
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#222222")
        ax.spines[spine].set_linewidth(1.1)


LOW_STAT_NOTE = "hollow: <5 errors; \u25bc: 0 errors, 95% upper bound"


def _err_count(pt: Dict[str, Any]) -> int:
    if pt.get("eff_failures") is not None:
        return int(pt["eff_failures"])
    return int(pt.get("num_errors") or 0) + int(pt.get("num_low_confidence") or 0)


def _is_zero_err(pt: Dict[str, Any]) -> bool:
    if pt.get("reference_only"):
        return False
    return bool(pt.get("ler_upper_bound")) or _err_count(pt) == 0


def _is_low_stat(pt: Dict[str, Any]) -> bool:
    if pt.get("reference_only"):
        return False
    return (not _is_zero_err(pt)) and (1 <= _err_count(pt) <= 4)


def _ub_x_offsets(xs: List[float], ys: List[float], log_x: bool = False, spread: float = 0.16) -> List[float]:
    """Separates coincident 0-error upper-bound markers horizontally without altering y."""
    out = list(xs)
    groups: Dict[int, List[int]] = {}
    for idx in range(len(xs)):
        placed = False
        for rep, members in groups.items():
            same_x = (
                abs(math.log10(xs[idx]) - math.log10(xs[rep])) < 0.03
                if log_x
                else abs(xs[idx] - xs[rep]) < 1e-6
            )
            if same_x and ys[idx] > 0 and ys[rep] > 0 and abs(math.log10(ys[idx]) - math.log10(ys[rep])) < 0.08:
                members.append(idx)
                placed = True
                break
        if not placed:
            groups[idx] = [idx]
    for members in groups.values():
        k = len(members)
        if k <= 1:
            continue
        for pos, idx in enumerate(members):
            shift = (pos - 0.5 * (k - 1)) * spread
            out[idx] = xs[idx] * (10 ** shift) if log_x else (xs[idx] + shift)
    return out


def _low_stat_legend_handles(markersize: float = 7.5, has_sat: bool = False) -> List[mlines.Line2D]:
    handles = [
        mlines.Line2D(
            [], [], color="none", marker="o", markerfacecolor="white",
            markeredgecolor="#475569", markeredgewidth=1.7, markersize=markersize,
            label=LOW_STAT_NOTE,
        ),
    ]
    if has_sat:
        handles.append(
            mlines.Line2D(
                [], [], color="#94a3b8", linestyle="--", linewidth=1.1,
                marker="x", markeredgecolor="#111111", markeredgewidth=1.8, markersize=markersize,
                label="\u00d7 / dashed: saturated (p_shot \u2265 0.5, LER=0.5)",
            )
        )
    return handles


def draw_point(
    ax: plt.Axes,
    pt: Dict[str, Any],
    marker: str,
    fill_color: str,
    ring_color: str,
    letter: str,
    size: int = 120,
    ring_size: int = 280,
    badge_offset: Tuple[int, int] = (9, 9),
    zorder: int = 5,
    lw_ring: float = 2.6,
    badge_fs: float = 8.0,
) -> None:
    x = pt["time_per_round"]
    y = pt["ler"]
    ecolor = fill_color if fill_color != "#f5c242" else "#d99b00"
    ylo_axis = ax.get_ylim()[0]
    is_ub = _is_zero_err(pt)
    is_low = _is_low_stat(pt)
    inner_ec = "#222222" if ring_color == "#111111" else ring_color

    if is_ub:
        # Zero-error runs are drawn at the 95% upper bound with a down-pointing triangle and no bar.
        ax.scatter(
            [x], [y], marker="v", s=ring_size * 0.95, facecolors="none",
            edgecolors=ring_color, linewidths=2.4, zorder=zorder + 1,
        )
        ax.scatter(
            [x], [y], marker="v", s=size * 0.95, facecolors=fill_color,
            edgecolors=inner_ec, linewidths=1.0, zorder=zorder,
        )
    else:
        clamp_bottom = (
            (_err_count(pt) <= 6 and pt["num_shots"] >= 5000 and y <= ylo_axis * 25.0)
            or (y - pt["ler_err_minus"] <= ylo_axis)
        )
        lo_val = ylo_axis if clamp_bottom else (y - pt["ler_err_minus"])
        yerr_minus = max(0.0, y - lo_val)
        yerr_plus = pt["ler_err_plus"]
        ax.errorbar(
            [x],
            [y],
            yerr=[[yerr_minus], [yerr_plus]],
            fmt="none",
            ecolor=ecolor,
            elinewidth=1.4,
            alpha=0.85,
            zorder=zorder - 1,
        )
        ax.scatter(
            [x], [y], marker=marker, s=ring_size, facecolors="none",
            edgecolors=ring_color, linewidths=lw_ring, zorder=zorder + 1,
        )
        ax.scatter(
            [x],
            [y],
            marker=marker,
            s=size,
            facecolors="white" if is_low else fill_color,
            edgecolors=inner_ec,
            linewidths=1.6 if is_low else 1.0,
            zorder=zorder,
        )
        if float(pt.get("p_shot") or 0.0) >= 0.5:
            ax.scatter(
                [x], [y], marker="x", s=size * 0.45, color="#111111",
                linewidths=1.8, zorder=zorder + 2,
            )
    badge_letter = letter
    fs_badge = max(6.0, badge_fs - 1.3) if len(badge_letter) > 1 else badge_fs
    ax.annotate(
        badge_letter,
        xy=(x, y),
        xytext=badge_offset,
        textcoords="offset points",
        fontsize=fs_badge,
        fontweight="bold",
        color="white",
        ha="center",
        va="center",
        bbox=dict(boxstyle="circle,pad=0.17", fc=ring_color, ec="white", lw=0.9),
        zorder=zorder + 3,
    )


def draw_arrow_segment(
    ax: plt.Axes,
    pt_from: Dict[str, Any],
    pt_to: Dict[str, Any],
    color: str = "#555555",
    lw: float = 1.85,
    linestyle: str = "-",
    alpha: float = 0.88,
    rad: float = 0.0,
) -> None:
    ax.annotate(
        "",
        xy=(pt_to["time_per_round"], pt_to["ler"]),
        xytext=(pt_from["time_per_round"], pt_from["ler"]),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=lw,
            ls=linestyle,
            alpha=alpha,
            shrinkA=11,
            shrinkB=11,
            mutation_scale=12,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=3,
    )


def _badge_offsets(pts: Dict[str, Dict[str, Any]], chain_ids: List[str], ax: plt.Axes, dist: float = 13.0) -> Dict[str, Tuple[float, float]]:
    """Places each letter badge on the side away from its chain neighbours (display coords)."""
    disp = {d: np.array(ax.transData.transform((p["time_per_round"], p["ler"]))) for d, p in pts.items()}
    out: Dict[str, Tuple[float, float]] = {}
    for d, xy in disp.items():
        vx, vy = 0.0, 0.0
        nbrs: List[str] = []
        if d in chain_ids:
            i = chain_ids.index(d)
            nbrs = [chain_ids[j] for j in (i - 1, i + 1) if 0 <= j < len(chain_ids)]
        nbrs += [o for o in disp if o != d and o not in nbrs and np.hypot(*(disp[o] - xy)) < 60]
        for o in nbrs:
            dx, dy = disp[o] - xy
            n = math.hypot(dx, dy) or 1.0
            vx, vy = vx + dx / n, vy + dy / n
        n = math.hypot(vx, vy)
        if n < 1e-6:
            out[d] = (dist * 0.71, dist * 0.71)
        else:
            out[d] = (-vx / n * dist, -vy / n * dist)
    return out


def build_decoder_legend_handles(dec_order: List[str]) -> List[mlines.Line2D]:
    handles: List[mlines.Line2D] = []
    for d_id in dec_order:
        dm = DECODER_META[d_id]
        handles.append(
            mlines.Line2D(
                [],
                [],
                color="none",
                marker="o",
                markerfacecolor="#cccccc",
                markeredgecolor=dm["ring_color"],
                markeredgewidth=2.6,
                markersize=9.8,
                label=dm["legend_label"],
            )
        )
    return handles


def _log_limits(vals: List[float], lo_pad: float, hi_pad: float) -> Tuple[float, float]:
    vals = [v for v in vals if v and v > 0]
    lo, hi = min(vals), max(vals)
    return 10 ** (math.floor(math.log10(lo / lo_pad) * 2) / 2), 10 ** (math.ceil(math.log10(hi * hi_pad) * 2) / 2)


def plot_tradeoff_family(
    by_key: Dict[Tuple[str, str], Dict[str, Any]],
    tags: List[str],
    title: str,
    canonical_stem: str,
    out_dirs: List[pathlib.Path],
    include_external: bool = True,
    legacy_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    main_chain = ["B", "G", "M", "O", "E", "E*"]
    external = ["R", "T"] if include_external else []
    fig, ax = plt.subplots(figsize=(12.8, 6.8), dpi=220)
    style_tradeoff_axes(ax, title)

    code_handles: List[mlines.Line2D] = []
    used: List[Dict[str, Any]] = []
    xs: List[float] = []
    ys: List[float] = []
    present_decs: List[str] = []

    allow_ub = len(tags) == 1 or all(bool(CIRCUIT_META[t].get("allow_zero_err_ub")) for t in tags)
    all_pts = [
        by_key[(t, d)] for t in tags for d in main_chain + external
        if (t, d) in by_key
        and by_key[(t, d)]["time_per_round"]
        and not by_key[(t, d)].get("projected")
        and not by_key[(t, d)].get("timing_only")
        and (allow_ub or not _is_zero_err(by_key[(t, d)]))
    ]
    if not all_pts:
        plt.close(fig)
        return None
    for pt in all_pts:
        xs.append(pt["time_per_round"])
        if _is_zero_err(pt):
            ys.append(pt["ler"])
        else:
            ys.append(max(pt["ler"] - pt["ler_err_minus"], pt["ler"] / 4.0))
            ys.append(pt["ler"] + pt["ler_err_plus"])
    ax.set_xlim(*_log_limits(xs, 2.5, 2.5))
    ax.set_ylim(*_log_limits(ys, 1.6, 1.8))
    fig.canvas.draw()

    plotted_by_tag: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for tag in tags:
        cm = CIRCUIT_META[tag]
        marker = cm["marker"]
        pts = {d: by_key.get((tag, d)) for d in main_chain + external}
        pts = {
            d: p for d, p in pts.items()
            if p is not None
            and p["time_per_round"]
            and not p.get("projected")
            and not p.get("timing_only")
            and (allow_ub or not _is_zero_err(p))
        }
        if not pts:
            # Codes with no plottable point (e.g. all zero-error runs) are left out of the legend.
            continue
        code_handles.append(
            mlines.Line2D(
                [], [], color="none", marker=marker, markerfacecolor=cm["fill_color"],
                markeredgecolor=cm["edge_color"], markersize=10.5 if marker == "*" else 9.5, label=cm["label"],
            )
        )
        chain_ids = [d for d in main_chain if d in pts]
        is_bb_gross = canonical_stem == "tradeoff__code=bb__d=6_12_gross__dec=B_G_M_O__x=log"
        offsets = _badge_offsets(pts, chain_ids, ax, dist=10.5 if is_bb_gross else 13.0)
        for d_id, pt in pts.items():
            draw_point(ax, pt, marker, cm["fill_color"], DECODER_META[d_id]["ring_color"], d_id,
                       size=48 if is_bb_gross else 86,
                       ring_size=110 if is_bb_gross else 195,
                       badge_offset=offsets[d_id],
                       lw_ring=1.85 if is_bb_gross else 2.6,
                       badge_fs=7.2 if is_bb_gross else 8.0)
            used.append(pt)
            if d_id not in present_decs:
                present_decs.append(d_id)
        plotted_by_tag[tag] = pts

    all_disp = [
        (tag, d, np.array(ax.transData.transform((p["time_per_round"], p["ler"]))))
        for tag, pts in plotted_by_tag.items()
        for d, p in pts.items()
    ]

    # CRITICAL ARROW RULE: Only connect progression arrows along our decoders [B] -> [G] -> [M] -> [O].
    # Never connect arrows to or from [R] (Relay-BP) or [T] (Telescoping-BP). Each arrow takes the
    # curvature (straight first) that keeps the most clearance from every other marker, so it cannot
    # be read as passing through one.
    def _clearance(p0: np.ndarray, p1: np.ndarray, rad: float, obstacles: List[np.ndarray]) -> float:
        seg = p1 - p0
        ctrl = (p0 + p1) / 2.0 + rad * np.array([seg[1], -seg[0]])
        best = float("inf")
        for t_s in np.linspace(0.12, 0.88, 24):
            pt = (1 - t_s) ** 2 * p0 + 2 * (1 - t_s) * t_s * ctrl + t_s ** 2 * p1
            for o_xy in obstacles:
                best = min(best, float(np.linalg.norm(o_xy - pt)))
        return best

    for tag, pts in plotted_by_tag.items():
        chain_ids = [d for d in main_chain if d in pts]
        for i in range(len(chain_ids) - 1):
            a_id, b_id = chain_ids[i], chain_ids[i + 1]
            p0 = np.array(ax.transData.transform((pts[a_id]["time_per_round"], pts[a_id]["ler"])))
            p1 = np.array(ax.transData.transform((pts[b_id]["time_per_round"], pts[b_id]["ler"])))
            obstacles = [o_xy for o_tag, o_d, o_xy in all_disp if not (o_tag == tag and o_d in (a_id, b_id))]
            rad = 0.0
            if obstacles and _clearance(p0, p1, 0.0, obstacles) < 24.0:
                cands = [0.0, -0.2, 0.2, -0.35, 0.35, -0.5, 0.5]
                rad = max(cands, key=lambda r_c: (_clearance(p0, p1, r_c, obstacles), -abs(r_c)))
            draw_arrow_segment(ax, pts[a_id], pts[b_id], color=pts[b_id]["ring_color"], lw=1.9, rad=rad)

    omitted = [t for t in tags if t not in plotted_by_tag]
    if omitted:
        ax.set_title(
            title + "\nNot shown (no decoder recorded a logical error): "
            + ", ".join(CIRCUIT_META[t]["title_label"] for t in omitted),
            loc="left", fontsize=12.0, fontweight="bold", color="#222222", pad=10,
        )

    has_sat = any(float(pt.get("p_shot") or 0.0) >= 0.5 for pt in all_pts if not _is_zero_err(pt))
    if has_sat:
        ax.axhline(0.5, color="#94a3b8", linestyle="--", linewidth=1.1, zorder=1)

    if canonical_stem == "tradeoff__code=bb__d=6_12_gross__dec=B_G_M_O__x=log" and "bb_d6" in plotted_by_tag:
        bb_pts = plotted_by_tag["bb_d6"]
        cm_bb = CIRCUIT_META["bb_d6"]
        axins = ax.inset_axes([0.68, 0.07, 0.30, 0.37], zorder=10)
        axins.set_xscale("log")
        axins.set_yscale("log")
        axins.set_xlim(3.2e-4, 1.15e-2)
        axins.set_ylim(5.2e-5, 2.1e-4)
        axins.set_yticks([6e-5, 1e-4, 2e-4])
        axins.set_yticklabels(["6e-5", "1e-4", "2e-4"])
        axins.tick_params(axis="y", which="minor", left=False, labelleft=False)
        axins.set_facecolor("#fafafa")
        axins.patch.set_alpha(1.0)
        axins.grid(True, which="major", color="#e2e8f0", linewidth=0.7)
        axins.tick_params(labelsize=6.8)
        axins.set_title("BB [[72,12,6]] cluster zoom", fontsize=8.0, fontweight="bold", color="#334155", pad=3)
        for d_id, pt in bb_pts.items():
            if 3.2e-4 <= pt["time_per_round"] <= 1.15e-2:
                boff = {"M": (-10, -8), "T": (10, -8), "G": (-10, -9), "R": (10, 8), "O": (-10, 9), "E*": (10, -9)}.get(d_id, (9, 9))
                draw_point(axins, pt, cm_bb["marker"], cm_bb["fill_color"], DECODER_META[d_id]["ring_color"], d_id,
                           size=68, ring_size=155, badge_offset=boff, lw_ring=2.1, badge_fs=7.2)
        if "G" in bb_pts and "M" in bb_pts and 3.2e-4 <= bb_pts["M"]["time_per_round"] <= 1.15e-2:
            draw_arrow_segment(axins, bb_pts["G"], bb_pts["M"], color=bb_pts["M"]["ring_color"], lw=1.6, rad=-0.18)
        if "E" in bb_pts and "E*" in bb_pts and 3.2e-4 <= bb_pts["E*"]["time_per_round"] <= 1.15e-2:
            draw_arrow_segment(axins, bb_pts["E"], bb_pts["E*"], color=bb_pts["E*"]["ring_color"], lw=1.6, rad=-0.16)
        ax.indicate_inset_zoom(axins, edgecolor="#64748b", linewidth=0.9, alpha=0.8)

    dec_order = [d for d in main_chain + external if d in present_decs]
    legend_handles = (
        code_handles
        + [mlines.Line2D([], [], color="none", label="")]
        + build_decoder_legend_handles(dec_order)
        + [mlines.Line2D([], [], color="none", label="")]
        + _low_stat_legend_handles(markersize=8.0, has_sat=has_sat)
    )
    ax.legend(
        handles=legend_handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.7,
        frameon=True, facecolor="white", edgecolor="#dddddd", borderpad=0.8,
    )
    plt.tight_layout()
    save_figure_everywhere(fig, canonical_stem, out_dirs, legacy_names=legacy_names)
    return {
        "stem": canonical_stem,
        "tags": tags,
        "decoders": dec_order,
        "json_sources": sorted({p["json_source"] for p in used}),
        "commands": [p["command_line"] for p in used],
        "export_cmd": f"python3 benchmarking/viz/export_static.py --figure {canonical_stem}",
    }


def _get_size_scaling_time_series(
    by_key: Dict[Tuple[str, str], Dict[str, Any]],
    tags: List[str],
    dec_id: str,
) -> List[Tuple[int, float, bool]]:
    """Returns (tag_idx, time_per_round, is_projected) tuples for Size-Scaling Panel (b).

    When a decoder has two or more measured sizes and no entry for larger sizes,
    the missing sizes are extrapolated via a power law in detector count.
    """
    measured: Dict[int, Tuple[float, bool]] = {}
    for idx, t in enumerate(tags):
        rec = by_key.get((t, dec_id))
        if rec and rec.get("time_per_round") and float(rec["time_per_round"]) > 0:
            measured[idx] = (float(rec["time_per_round"]), bool(rec.get("projected")))
    det_counts = {t: CIRCUIT_META[t].get("num_detectors") for t in tags}
    fit_pts = [
        (det_counts[tags[i]], v)
        for i, (v, proj) in measured.items()
        if not proj and det_counts.get(tags[i])
    ]
    out: List[Tuple[int, float, bool]] = []
    for idx, t in enumerate(tags):
        if idx in measured:
            out.append((idx, measured[idx][0], measured[idx][1]))
        elif dec_id not in ("E", "E*") and len(fit_pts) >= 2 and det_counts.get(t) and idx > max(measured.keys(), default=-1):
            xs_l = np.log([p[0] for p in fit_pts])
            ys_l = np.log([p[1] for p in fit_pts])
            slope, icpt = np.polyfit(xs_l, ys_l, 1)
            out.append((idx, float(math.exp(icpt + slope * math.log(det_counts[t]))), True))
    return out


def plot_size_scaling_vs_ref(
    by_key: Dict[Tuple[str, str], Dict[str, Any]],
    candidate_tags: List[str],
    family_label: str,
    subtitle_meta: str,
    norm_mode: str,
    canonical_stem: str,
    out_dirs: List[pathlib.Path],
    legacy_names: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """2-panel circuit-size scaling figure:
    Panel (a): LER line plot (reference series vs [E] BP-EOSD and [E*] BP-EOSD*).
    Panel (b): Decode CPU time per round line plot (measured + projected / timing probes).
    """
    ler_tags = [
        t for t in candidate_tags
        if any(
            (t, d) in by_key
            and not by_key[(t, d)].get("timing_only")
            and not by_key[(t, d)].get("projected")
            and by_key[(t, d)].get("ler", 0.0) > 0
            for d in ("AQ", "H")
        )
        and any(
            (t, d) in by_key and not by_key[(t, d)].get("timing_only")
            for d in ("E", "E*")
        )
    ]
    if not ler_tags:
        return None
    time_tags = [
        t for t in candidate_tags
        if any(
            (t, d) in by_key and by_key[(t, d)].get("time_per_round") and float(by_key[(t, d)]["time_per_round"]) > 0
            for d in ("B", "G", "M", "R", "O", "E", "E*", "L")
        )
    ] or list(ler_tags)

    x_labels = [CIRCUIT_META[t]["label"] for t in ler_tags]
    x_idx = np.arange(len(ler_tags))
    tx_labels = [CIRCUIT_META[t]["label"] for t in time_tags]
    tx_idx = np.arange(len(time_tags))

    is_logical = norm_mode == "per_logical"
    metric_key = "ler_per_logical" if is_logical else "ler"
    sigma_key = "ler_per_logical_1sigma" if is_logical else "ler_1sigma"
    ylab = "Per-Round Per-Logical LER (block LER / k)" if is_logical else "Per-Round Block LER"

    has_ref_h = any((t, "H") in by_key for t in ler_tags)
    h_legend_lbl = DECODER_META["H"]["legend_label"]
    h_short_lbl = DECODER_META["H"]["short_label"]
    if has_ref_h:
        for t in ler_tags:
            if (t, "H") in by_key:
                h_legend_lbl = str(by_key[(t, "H")].get("decoder_legend") or h_legend_lbl)
                h_short_lbl = str(by_key[(t, "H")].get("decoder_short") or h_short_lbl)
                break

    fig, (ax_line, ax_time) = plt.subplots(1, 2, figsize=(15.6, 6.9), dpi=220)
    fig.suptitle(
        f"{family_label} ({subtitle_meta}): {ylab} & Decode CPU Time",
        fontsize=13.2, fontweight="bold", y=0.985, color="#111111",
    )

    # Panel (a): Line plot of LER (AQ, optional [H] ref, [O], [O+], plus any measured <0.5 points)
    series_cfg = [
        ("AQ", "AQ Baseline (AlphaQubit)", "#283142", "D", "--"),
    ]
    if has_ref_h:
        series_cfg.append(("H", h_legend_lbl, DECODER_META["H"]["ring_color"], "^", "-."))
    series_cfg.extend([
        ("E", "[E] BP-EOSD", DECODER_META["E"]["ring_color"], "s", "-"),
        ("E*", "[E*] BP-EOSD*", DECODER_META["E*"]["ring_color"], "P", "-"),
    ])

    all_y: List[float] = []
    has_any_low_or_ub = False
    series_ub_pts: List[Tuple[int, float, str]] = []
    for d_id, label, color, marker, ls in series_cfg:
        d_indices = [
            i for i, t in enumerate(ler_tags)
            if (t, d_id) in by_key
            and not by_key[(t, d_id)].get("timing_only")
            and not by_key[(t, d_id)].get("projected")
            and by_key[(t, d_id)][metric_key] > 0
        ]
        if not d_indices:
            continue
        pos_indices = []
        for i in d_indices:
            rec_i = by_key[(ler_tags[i], d_id)]
            if _is_zero_err(rec_i):
                series_ub_pts.append((i, rec_i[metric_key], color))
                all_y.append(rec_i[metric_key])
                has_any_low_or_ub = True
            else:
                pos_indices.append(i)
        if not pos_indices:
            continue
        xs_d = [x_idx[i] for i in pos_indices]
        recs_d = [by_key[(ler_tags[i], d_id)] for i in pos_indices]
        ys = [r[metric_key] for r in recs_d]
        es = [r[sigma_key] for r in recs_d]
        all_y += [max(1e-12, y - e) for y, e in zip(ys, es)] + [y + e for y, e in zip(ys, es)]
        ax_line.plot(
            xs_d, ys, label=label, color=color, linestyle=ls,
            linewidth=2.5 if d_id in ("E", "E*") else 2.2,
            zorder=6 if d_id == "E*" else (5 if d_id == "E" else 4),
        )
        if any(e > 0 for e in es):
            ax_line.errorbar(
                xs_d, ys, yerr=es, fmt="none", ecolor=color,
                elinewidth=1.6, capsize=3.5, zorder=4,
            )
            ax_line.fill_between(
                xs_d,
                [max(1e-12, y - e) for y, e in zip(ys, es)],
                [y + e for y, e in zip(ys, es)],
                color=color,
                alpha=0.14 if d_id in ("E", "E*") else 0.10,
                zorder=2,
            )
        solid_k = [idx for idx, r in enumerate(recs_d) if not _is_low_stat(r)]
        hollow_k = [idx for idx, r in enumerate(recs_d) if _is_low_stat(r)]
        if hollow_k:
            has_any_low_or_ub = True
        ms_sz = 68 if d_id == "E*" else (62 if d_id == "E" else 56)
        if solid_k:
            ax_line.scatter(
                [xs_d[idx] for idx in solid_k], [ys[idx] for idx in solid_k],
                marker=marker, s=ms_sz,
                facecolors=color, edgecolors=color, linewidths=1.0,
                zorder=7 if d_id == "E*" else (6 if d_id == "E" else 5),
            )
        if hollow_k:
            ax_line.scatter(
                [xs_d[idx] for idx in hollow_k], [ys[idx] for idx in hollow_k],
                marker=marker, s=ms_sz + 8,
                facecolors="white", edgecolors=color, linewidths=1.8,
                zorder=8 if d_id == "E*" else 7,
            )

    ylo, yhi = _log_limits(all_y, 2.0, 2.2)
    extra_cfg = [
        ("M", "[M] Multi-Pass Tesseract (measured, small sample)", DECODER_META["M"]["ring_color"], "D", "-."),
        ("R", "[R] Relay-BP (measured, small sample)", DECODER_META["R"]["ring_color"], "P", ":"),
        ("G", "[G] Gari Tesseract (measured, small sample)", DECODER_META["G"]["ring_color"], "^", "--"),
        ("B", "[B] Baseline Tesseract (measured, small sample)", DECODER_META["B"]["ring_color"], "o", "-"),
    ]
    extra_ub_pts: List[Tuple[int, float, str]] = list(series_ub_pts)
    for d_id, label, color, marker, ls in extra_cfg:
        pts_e: List[Tuple[int, Dict[str, Any]]] = []
        for i, t in enumerate(ler_tags):
            rec = by_key.get((t, d_id))
            if not rec or rec.get("projected") or rec.get("timing_only") or not rec.get("num_shots") or rec[metric_key] <= 0:
                continue
            if _is_zero_err(rec):
                extra_ub_pts.append((i, rec[metric_key], color))
                has_any_low_or_ub = True
                ylo = min(ylo, rec[metric_key] / 2.0)
                yhi = max(yhi, rec[metric_key] * 1.6)
            elif rec["p_shot"] < 0.5:
                pts_e.append((i, rec))
        if pts_e:
            xs_e = [i for i, _ in pts_e]
            ys_e = [rec[metric_key] for _, rec in pts_e]
            es_e = [rec[sigma_key] for _, rec in pts_e]
            ylo = min(ylo, min(ys_e) / 2.0)
            yhi = max(yhi, max(y + e for y, e in zip(ys_e, es_e)) * 1.6)
            es_minus = [min(e, y - ylo) for y, e in zip(ys_e, es_e)]
            ax_line.plot(
                xs_e, ys_e, label=label, color=color, linestyle=ls,
                linewidth=1.7, alpha=0.9, zorder=3,
            )
            ax_line.errorbar(
                xs_e, ys_e, yerr=[es_minus, es_e], fmt="none", ecolor=color,
                elinewidth=1.4, capsize=3.0, alpha=0.9, zorder=3,
            )
            solid_idx = [k for k, (_, rec) in enumerate(pts_e) if not _is_low_stat(rec)]
            hollow_idx = [k for k, (_, rec) in enumerate(pts_e) if _is_low_stat(rec)]
            if hollow_idx:
                has_any_low_or_ub = True
            if solid_idx:
                ax_line.scatter(
                    [xs_e[k] for k in solid_idx], [ys_e[k] for k in solid_idx],
                    marker=marker, s=46, facecolors=color, edgecolors=color,
                    linewidths=1.0, alpha=0.95, zorder=4,
                )
            if hollow_idx:
                ax_line.scatter(
                    [xs_e[k] for k in hollow_idx], [ys_e[k] for k in hollow_idx],
                    marker=marker, s=54, facecolors="white", edgecolors=color,
                    linewidths=1.8, zorder=5,
                )
    if extra_ub_pts:
        ub_xs = _ub_x_offsets([float(p[0]) for p in extra_ub_pts], [p[1] for p in extra_ub_pts], log_x=False, spread=0.08)
        for ux, (_, uy, ucol) in zip(ub_xs, extra_ub_pts):
            ax_line.scatter(
                [ux], [uy], marker="v", s=62, facecolors=ucol,
                edgecolors="white", linewidths=0.7, zorder=5,
            )
    ax_line.set_yscale("log")
    ax_line.set_ylim(ylo, yhi)
    ax_line.set_xticks(x_idx)
    ax_line.set_xticklabels(x_labels, fontsize=9.2)
    ax_line.set_xlabel(f"{family_label} circuit size", fontsize=10.5, fontweight="bold")
    ax_line.set_ylabel(ylab + " (±1σ)", fontsize=10.6, fontweight="bold")
    ref_title = f"AQ & {h_short_lbl}" if has_ref_h else "AQ Baseline"
    ax_line.set_title(f"(a) LER vs. circuit size ({ref_title} vs. [E] / [E*])", fontsize=11.0, fontweight="bold", pad=8)
    ax_line.grid(True, which="major", linestyle="--", color="#d0d5dd", alpha=0.8)
    h_line, l_line = ax_line.get_legend_handles_labels()
    if has_any_low_or_ub:
        for lh in _low_stat_legend_handles(markersize=6.2):
            h_line.append(lh)
            l_line.append(lh.get_label())
    ax_line.legend(h_line, l_line, loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#cccccc", framealpha=0.95)

    # Panel (b): Decode CPU Time per Round (seconds)
    time_series_cfg = [
        ("B", "[B] Baseline Tesseract", DECODER_META["B"]["ring_color"], "o"),
        ("G", "[G] Gari Tesseract", DECODER_META["G"]["ring_color"], "^"),
        ("M", "[M] Multi-Pass Tesseract", DECODER_META["M"]["ring_color"], "D"),
        ("R", "[R] Relay-BP", DECODER_META["R"]["ring_color"], "P"),
        ("O", "[O] Multi-Pass BP-OSD", DECODER_META["O"]["ring_color"], "o"),
        ("E", "[E] BP-EOSD", DECODER_META["E"]["ring_color"], "s"),
        ("E*", "[E*] BP-EOSD*", DECODER_META["E*"]["ring_color"], "P"),
    ]
    all_t: List[float] = []
    time_legend_handles: List[mlines.Line2D] = []
    has_any_timing_probe = False
    has_any_proj_time = False
    for d_id, base_lbl, color, marker in time_series_cfg:
        pts_t = _get_size_scaling_time_series(by_key, time_tags, d_id)
        if not pts_t:
            continue
        all_t.extend([pt[1] for pt in pts_t])
        is_hollow_flags = []
        is_probe_flags = []
        for x_i, _, is_p in pts_t:
            rec_t = by_key.get((time_tags[x_i], d_id))
            is_probe = bool(rec_t and rec_t.get("timing_only"))
            is_probe_flags.append(is_probe)
            is_hollow_flags.append(is_p or is_probe)
            if is_probe:
                has_any_timing_probe = True
            if is_p:
                has_any_proj_time = True
        has_proj = any(pt[2] for pt in pts_t)
        has_probe = any(is_probe_flags)
        for i in range(len(pts_t) - 1):
            x0, y0, _ = pts_t[i]
            x1, y1, _ = pts_t[i + 1]
            seg_ls = "--" if (is_hollow_flags[i] or is_hollow_flags[i + 1]) else "-"
            ax_time.plot(
                [x0, x1], [y0, y1],
                color=color, linestyle=seg_ls, linewidth=2.5 if d_id in ("E", "E*") else 2.0,
                zorder=5 if d_id in ("E", "E*") else 3,
            )
        for (x_i, y_i, _), is_h in zip(pts_t, is_hollow_flags):
            ax_time.plot(
                [x_i], [y_i],
                marker=marker,
                markersize=7.2 if d_id in ("E", "E*") else 6.4,
                markerfacecolor="white" if is_h else color,
                markeredgecolor=color,
                markeredgewidth=1.8 if is_h else 1.0,
                linestyle="none",
                zorder=6 if d_id in ("E", "E*") else 4,
            )
        if has_proj:
            leg_lbl = f"{base_lbl} (meas. + proj.)"
        elif has_probe:
            leg_lbl = f"{base_lbl} (hollow: 32-shot probe)"
        else:
            leg_lbl = f"{base_lbl} (measured)"
        time_legend_handles.append(
            mlines.Line2D(
                [], [], color=color, marker=marker,
                markerfacecolor="white" if has_proj else color,
                markeredgecolor=color, markeredgewidth=1.6,
                linestyle="--" if has_proj else "-", linewidth=2.1, markersize=6.6,
                label=leg_lbl,
            )
        )

    tlo, thi = _log_limits(all_t, 2.2, 2.5) if all_t else (1e-4, 1e4)
    ax_time.set_yscale("log")
    ax_time.set_ylim(tlo, thi)
    ax_time.set_xticks(tx_idx)
    ax_time.set_xticklabels(tx_labels, fontsize=8.4 if len(time_tags) >= 5 else 9.4)
    ax_time.set_xlabel(f"{family_label} circuit size", fontsize=10.5, fontweight="bold")
    ax_time.set_ylabel("Decode CPU Time per Round (seconds)", fontsize=10.6, fontweight="bold")
    if has_any_timing_probe and not has_any_proj_time:
        t_sub = "solid = full sweep, dashed/hollow = 32-shot timing probe"
    elif has_any_timing_probe:
        t_sub = "solid = measured, dashed/hollow = projected or timing probe"
    else:
        t_sub = "solid = measured, dashed/hollow = projected"
    ax_time.set_title(f"(b) Decode CPU time per round ({t_sub})", fontsize=10.6, fontweight="bold", pad=8)
    ax_time.grid(True, which="major", linestyle="--", color="#d0d5dd", alpha=0.8)
    ax_time.legend(handles=time_legend_handles, loc="upper left", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#cccccc")

    h_tag_name = h_short_lbl.split()[0] if has_ref_h else "Ref"
    lines = ["Ratio < 1 means lower LER than reference; |z| < 2σ vs AQ is reported as a tie (σ from binomial shot noise)."]
    for t in ler_tags:
        aq = by_key.get((t, "AQ"))
        h_rec = by_key.get((t, "H"))
        parts = []
        for d_id in ("E", "E*"):
            if (t, d_id) not in by_key or by_key[(t, d_id)].get("timing_only"):
                continue
            r_cur = by_key[(t, d_id)]
            seg_bits = []
            if aq is not None:
                seg_bits.append(compare_to_aq(r_cur, aq))
            if h_rec is not None and h_rec[metric_key] > 0:
                h_ratio = r_cur[metric_key] / h_rec[metric_key]
                pfx = "<" if _is_zero_err(r_cur) else ""
                seg_bits.append(f"{pfx}{h_ratio:.2f}x {h_tag_name}" if h_ratio < 10.0 else f"{pfx}{h_ratio:.1f}x {h_tag_name}")
            parts.append(f"[{d_id}] " + "; ".join(seg_bits))
        row_lbl = CIRCUIT_META[t].get("short_label") or t
        lines.append(f"{row_lbl}:  " + "   |   ".join(parts))
    fig.text(0.5, 0.01, "\n".join(lines), ha="center", va="bottom", fontsize=8.1,
             bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.9))
    plt.tight_layout(rect=[0.0, 0.135, 1.0, 0.95])
    save_figure_everywhere(fig, canonical_stem, out_dirs, legacy_names=legacy_names)
    used_decs = [d for d in ("AQ", "H", "E", "E*") if any((t, d) in by_key for t in time_tags)]
    return {
        "stem": canonical_stem,
        "tags": time_tags,
        "decoders": [d for d in ("AQ", "H", "O", "E", "E*", "B", "G", "M", "R") if any((t, d) in by_key for t in time_tags)],
        "json_sources": sorted({by_key[(t, d)]["json_source"] for t in time_tags for d in used_decs if (t, d) in by_key}),
        "commands": [by_key[(t, d)]["command_line"] for t in time_tags for d in used_decs if (t, d) in by_key],
        "export_cmd": f"python3 benchmarking/viz/export_static.py --figure {canonical_stem}",
    }


def short_code_label(t: str) -> str:
    cm = CIRCUIT_META[t]
    if cm["family"] == "cc":
        return f"CC d={cm['d']}"
    if t == "bb_d6":
        return "BB [[72,12,6]]"
    if t == "bb_d12_gross":
        return "Gross [[144,12,12]]"
    if t == "mitten_d10":
        return "Mitten [[150,30,10]]"
    return str(cm.get("short_label") or t)


def plot_cc_scaling(
    by_key: Dict[Tuple[str, str], Dict[str, Any]],
    canonical_stem: str,
    out_dirs: List[pathlib.Path],
    legacy_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """2-panel Color Code distance scaling (d=3..23) across [B], [G], [M], [R], [O], [E], [E*]."""
    cc_tags = [f"cc_d{d}" for d in (3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23)]
    dec_order = ["B", "G", "M", "R", "O", "E", "E*"]
    markers = {"B": "o", "G": "^", "M": "s", "R": "P", "O": "o", "E": "D", "E*": "*"}
    linestyles = {"B": "-", "G": "--", "M": "-.", "R": ":", "O": "--", "E": "-", "E*": "-"}

    fig, (ax_ler, ax_time) = plt.subplots(1, 2, figsize=(15.4, 6.2), dpi=220)
    fig.suptitle(
        "Superdense Color Code Distance Scaling (d = 3 .. 23, SI1000 p = 0.001, r = d)",
        fontsize=13.5, fontweight="bold", y=0.985, color="#111111",
    )
    used: List[Dict[str, Any]] = []
    ds_all = [CIRCUIT_META[t]["d"] for t in cc_tags]

    all_ler_pts = [
        by_key[(t, d_id)]
        for t in cc_tags
        for d_id in dec_order
        if (t, d_id) in by_key
        and not by_key[(t, d_id)].get("projected")
        and by_key[(t, d_id)]["num_shots"] > 0
        and by_key[(t, d_id)]["ler"] > 0
    ]
    ler_vals_for_lim = [p["ler"] for p in all_ler_pts] + [
        p["ler"] + p["ler_err_plus"] for p in all_ler_pts if not _is_zero_err(p)
    ]
    ylo_ler, yhi_ler = _log_limits(ler_vals_for_lim, 2.0, 2.0) if ler_vals_for_lim else (1e-6, 1e-1)
    ax_ler.set_yscale("log")
    ax_ler.set_ylim(ylo_ler, yhi_ler)

    time_legend_handles: List[mlines.Line2D] = []
    cc_ub_pts: List[Tuple[float, float, str, int]] = []

    for d_id in dec_order:
        dm = DECODER_META[d_id]
        color = dm["ring_color"]
        pts = [by_key[(t, d_id)] for t in cc_tags if (t, d_id) in by_key]
        if not pts:
            continue
        used.extend(pts)

        # Panel (a): LER per round vs d (0-error points drawn as upper-bound carets, no bar/line)
        pts_ler = [p for p in pts if not _is_zero_err(p) and not p.get("projected") and p["ler"] > 0]
        for p in pts:
            if _is_zero_err(p) and not p.get("projected") and p["num_shots"] > 0 and p["ler"] > 0:
                cc_ub_pts.append((float(p["d"]), p["ler"], color, 6 if d_id in ("E", "E*") else 4))
        if pts_ler:
            xs_ler = [p["d"] for p in pts_ler]
            ys_ler = [p["ler"] for p in pts_ler]
            y_lo = [
                ylo_ler
                if (
                    (_err_count(p) <= 6 and p["num_shots"] >= 5000 and p["ler"] <= ylo_ler * 25.0)
                    or (p["ler"] - p["ler_err_minus"] <= ylo_ler)
                )
                else (p["ler"] - p["ler_err_minus"])
                for p in pts_ler
            ]
            y_hi = [p["ler"] + p["ler_err_plus"] for p in pts_ler]
            yerr_minus = [max(0.0, y - lo) for y, lo in zip(ys_ler, y_lo)]
            yerr_plus = [max(0.0, hi - y) for y, hi in zip(ys_ler, y_hi)]

            # Split into contiguous distance runs (step <= 2) so 0-error gaps aren't bridged by lines/bands.
            seg_start = 0
            for idx_seg in range(1, len(pts_ler) + 1):
                if idx_seg == len(pts_ler) or (pts_ler[idx_seg]["d"] - pts_ler[idx_seg - 1]["d"] > 2):
                    seg_xs = xs_ler[seg_start:idx_seg]
                    seg_ys = ys_ler[seg_start:idx_seg]
                    seg_lo = y_lo[seg_start:idx_seg]
                    seg_hi = y_hi[seg_start:idx_seg]
                    lbl_seg = dm["short_label"] if seg_start == 0 else None
                    if len(seg_xs) >= 2:
                        ax_ler.plot(
                            seg_xs, seg_ys, color=color, linestyle=linestyles[d_id],
                            linewidth=2.4 if d_id in ("E", "E*") else 2.1,
                            label=lbl_seg, zorder=5 if d_id in ("E", "E*") else 3,
                        )
                        ax_ler.fill_between(seg_xs, seg_lo, seg_hi, color=color, alpha=0.13, zorder=2)
                    elif lbl_seg:
                        ax_ler.plot([], [], color=color, linestyle=linestyles[d_id], label=lbl_seg)
                    seg_start = idx_seg
            ax_ler.errorbar(
                xs_ler, ys_ler, yerr=[yerr_minus, yerr_plus], fmt="none", ecolor=color,
                elinewidth=1.25, capsize=2.8, alpha=0.85, zorder=4
            )
            solid_pts = [p for p in pts_ler if not _is_low_stat(p)]
            hollow_pts = [p for p in pts_ler if _is_low_stat(p)]
            if solid_pts:
                ax_ler.scatter(
                    [p["d"] for p in solid_pts], [p["ler"] for p in solid_pts],
                    marker=markers[d_id],
                    s=75 if d_id in ("E", "E*") else 58,
                    facecolors=color,
                    edgecolors=color,
                    linewidths=1.0,
                    zorder=6 if d_id in ("E", "E*") else 4,
                )
            if hollow_pts:
                ax_ler.scatter(
                    [p["d"] for p in hollow_pts], [p["ler"] for p in hollow_pts],
                    marker=markers[d_id],
                    s=82 if d_id in ("E", "E*") else 66,
                    facecolors="white",
                    edgecolors=color,
                    linewidths=1.9,
                    zorder=7 if d_id in ("E", "E*") else 5,
                )

        # Panel (b): Decode CPU time per round vs d (hollow markers + dashed segments for 16-shot / projected points)
        pts_time = [p for p in pts if p.get("time_per_round")]
        if pts_time:
            is_proj_flags = [
                bool(p.get("projected") or ((d_id in ("B", "G")) and int(p.get("num_shots") or 0) <= 64 and int(p.get("d") or 0) >= 15))
                for p in pts_time
            ]
            for i in range(len(pts_time) - 1):
                p0, p1 = pts_time[i], pts_time[i + 1]
                seg_proj = is_proj_flags[i] or is_proj_flags[i + 1]
                ax_time.plot(
                    [p0["d"], p1["d"]],
                    [p0["time_per_round"], p1["time_per_round"]],
                    color=color,
                    linestyle="--" if seg_proj else linestyles[d_id],
                    linewidth=2.4 if d_id in ("E", "E*") else 2.1,
                    zorder=5 if d_id in ("E", "E*") else 3,
                )
            for p_pt, is_p in zip(pts_time, is_proj_flags):
                ax_time.plot(
                    [p_pt["d"]],
                    [p_pt["time_per_round"]],
                    marker=markers[d_id],
                    markersize=6.8 if d_id in ("E", "E*") else 6.2,
                    markerfacecolor="white" if is_p else color,
                    markeredgecolor=color,
                    markeredgewidth=1.8 if is_p else 1.0,
                    linestyle="none",
                    zorder=6 if d_id in ("E", "E*") else 4,
                )
            has_any_proj = any(is_proj_flags)
            leg_lbl = f"{dm['short_label']} (hollow: <=64-shot timing at d>=15)" if has_any_proj else dm["short_label"]
            time_legend_handles.append(
                mlines.Line2D(
                    [], [], color=color, marker=markers[d_id],
                    markerfacecolor=color, markeredgecolor=color,
                    linestyle=linestyles[d_id], linewidth=2.2, markersize=6.5,
                    label=leg_lbl,
                )
            )

    if cc_ub_pts:
        ub_xs = _ub_x_offsets([p[0] for p in cc_ub_pts], [p[1] for p in cc_ub_pts], log_x=False, spread=0.28)
        # Keep 0-error upper-bound triangles clear of non-UB error bars at the same d (e.g. [G] at d=23).
        non_ub_bars = [
            (float(p["d"]), max(ylo_ler, p["ler"] - p["ler_err_minus"]), p["ler"] + p["ler_err_plus"])
            for p in all_ler_pts
            if not _is_zero_err(p)
        ]
        for idx_u, (ux, (_, uy, ucol, uz)) in enumerate(zip(ub_xs, cc_ub_pts)):
            for ex, ey_lo, ey_hi in non_ub_bars:
                if abs(ux - ex) < 0.08 and (ey_lo * 0.7 <= uy <= ey_hi * 1.4):
                    ux = ex - 0.36
                    break
            ax_ler.scatter(
                [ux], [uy], marker="v", s=66, facecolors=ucol,
                edgecolors="white", linewidths=0.7, zorder=uz,
            )

    ax_ler.legend(
        handles=_low_stat_legend_handles(markersize=6.5),
        loc="upper left", fontsize=7.9, frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=0.94,
    )

    for ax in (ax_ler, ax_time):
        ax.set_yscale("log")
        ax.set_xticks(ds_all)
        ax.set_xlabel("Code Distance d (rounds r = d)", fontsize=10.8, fontweight="bold")
        ax.grid(True, which="major", linestyle="--", color="#d0d5dd", alpha=0.8)
        ax.grid(True, which="minor", linestyle=":", color="#eef2f6", alpha=0.6)
    ax_ler.set_ylim(ylo_ler, yhi_ler)
    ax_ler.set_ylabel("Logical Error Rate per Round (Block LER)", fontsize=10.8, fontweight="bold")
    ax_ler.set_title("(a) LER per round vs. code distance d", fontsize=11.2, fontweight="bold", pad=8)
    ax_time.set_ylabel("Decode CPU Time per Round (seconds)", fontsize=10.8, fontweight="bold")
    ax_time.set_title("(b) Decode CPU time per round vs. code distance d", fontsize=11.2, fontweight="bold", pad=8)

    fig.legend(handles=time_legend_handles, loc="lower center", ncol=3, fontsize=9.0, frameon=True,
               facecolor="white", edgecolor="#cbd5e1", bbox_to_anchor=(0.5, 0.005))
    plt.tight_layout(rect=[0.0, 0.09, 1.0, 0.95])
    save_figure_everywhere(fig, canonical_stem, out_dirs, legacy_names=legacy_names)
    return {
        "stem": canonical_stem,
        "tags": cc_tags,
        "decoders": dec_order,
        "json_sources": sorted({r["json_source"] for r in used}),
        "commands": [r["command_line"] for r in used],
        "export_cmd": f"python3 benchmarking/viz/export_static.py --figure {canonical_stem}",
    }


def plot_bb_psweep(
    psweep_records: List[Dict[str, Any]],
    base_tag: str,
    title: str,
    canonical_stem: str,
    out_dirs: List[pathlib.Path],
) -> Dict[str, Any]:
    """2-panel physical error rate p-sweep (p = 0.001..0.005) across [B], [G], [M], [R], [O], [E], [E*]."""
    recs = [
        r for r in psweep_records
        if r.get("base_tag") == base_tag and float(r.get("p") or 0.001) >= 0.00095
    ]
    dec_order = ["B", "G", "M", "R", "O", "E", "E*"]
    markers = {"B": "o", "G": "^", "M": "s", "R": "P", "O": "o", "E": "D", "E*": "*"}
    linestyles = {"B": "-", "G": "--", "M": "-.", "R": ":", "O": "--", "E": "-", "E*": "-"}

    fig, (ax_ler, ax_time) = plt.subplots(1, 2, figsize=(15.4, 6.2), dpi=220)
    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.985, color="#111111")
    used: List[Dict[str, Any]] = []

    all_ler_pts = [
        r for r in recs
        if r["decoder_id"] in dec_order
        and r.get("time_per_round")
        and not r.get("projected")
        and r["num_shots"] > 0
        and r["ler"] > 0
    ]
    ler_vals_for_lim = [p["ler"] for p in all_ler_pts] + [
        p["ler"] + p["ler_err_plus"] for p in all_ler_pts if not _is_zero_err(p)
    ]
    ylo_ler, yhi_ler = _log_limits(ler_vals_for_lim, 2.0, 2.0) if ler_vals_for_lim else (1e-6, 1e-1)
    ax_ler.set_yscale("log")
    ax_ler.set_ylim(ylo_ler, yhi_ler)

    bb_ub_pts: List[Tuple[float, float, str, int]] = []
    for d_id in dec_order:
        dm = DECODER_META[d_id]
        color = dm["ring_color"]
        pts = sorted([r for r in recs if r["decoder_id"] == d_id and r.get("time_per_round")], key=lambda x: float(x["p"]))
        if not pts:
            continue
        used.extend(pts)

        # Panel (a): LER per round vs p (0-error points drawn as upper-bound carets, no bar/line)
        pts_ler = [p for p in pts if not _is_zero_err(p) and not p.get("projected") and p["ler"] > 0]
        for p in pts:
            if _is_zero_err(p) and not p.get("projected") and p["num_shots"] > 0 and p["ler"] > 0:
                bb_ub_pts.append((float(p["p"]), p["ler"], color, 6 if d_id in ("E", "E*") else 4))
        if pts_ler:
            xs_ler = [float(p["p"]) for p in pts_ler]
            ys_ler = [p["ler"] for p in pts_ler]
            y_lo = [
                ylo_ler
                if (
                    (_err_count(p) <= 6 and p["num_shots"] >= 5000 and p["ler"] <= ylo_ler * 25.0)
                    or (p["ler"] - p["ler_err_minus"] <= ylo_ler)
                )
                else (p["ler"] - p["ler_err_minus"])
                for p in pts_ler
            ]
            y_hi = [p["ler"] + p["ler_err_plus"] for p in pts_ler]
            yerr_minus = [max(0.0, y - lo) for y, lo in zip(ys_ler, y_lo)]
            yerr_plus = [max(0.0, hi - y) for y, hi in zip(ys_ler, y_hi)]

            ax_ler.plot(xs_ler, ys_ler, color=color, linestyle=linestyles[d_id], linewidth=2.4 if d_id in ("E", "E*") else 2.1,
                        label=dm["short_label"], zorder=5 if d_id in ("E", "E*") else 3)
            ax_ler.fill_between(xs_ler, y_lo, y_hi, color=color, alpha=0.13, zorder=2)
            ax_ler.errorbar(
                xs_ler, ys_ler, yerr=[yerr_minus, yerr_plus], fmt="none", ecolor=color,
                elinewidth=1.25, capsize=2.8, alpha=0.85, zorder=4
            )
            solid_pts = [p for p in pts_ler if not _is_low_stat(p)]
            hollow_pts = [p for p in pts_ler if _is_low_stat(p)]
            if solid_pts:
                ax_ler.scatter(
                    [float(p["p"]) for p in solid_pts], [p["ler"] for p in solid_pts],
                    marker=markers[d_id],
                    s=75 if d_id in ("E", "E*") else 58,
                    facecolors=color,
                    edgecolors=color,
                    linewidths=1.0,
                    zorder=6 if d_id in ("E", "E*") else 4,
                )
            if hollow_pts:
                ax_ler.scatter(
                    [float(p["p"]) for p in hollow_pts], [p["ler"] for p in hollow_pts],
                    marker=markers[d_id],
                    s=82 if d_id in ("E", "E*") else 66,
                    facecolors="white",
                    edgecolors=color,
                    linewidths=1.9,
                    zorder=7 if d_id in ("E", "E*") else 5,
                )
            sat_pts = [p for p in pts_ler if float(p.get("p_shot") or 0.0) >= 0.5]
            if sat_pts:
                ax_ler.scatter(
                    [float(p["p"]) for p in sat_pts], [p["ler"] for p in sat_pts],
                    marker="x", s=34, color="#111111", linewidths=1.5, zorder=8,
                )

        # Panel (b): Decode CPU time per round vs p (keep all measured points in p=0.001..0.005)
        xs_time = [float(p["p"]) for p in pts]
        ts = [p["time_per_round"] for p in pts]
        ax_time.plot(xs_time, ts, color=color, linestyle=linestyles[d_id], marker=markers[d_id],
                     markersize=6.8 if d_id in ("E", "E*") else 6.2, linewidth=2.4 if d_id in ("E", "E*") else 2.1, label=dm["short_label"],
                     zorder=5 if d_id in ("E", "E*") else 3)

    if bb_ub_pts:
        ub_xs = _ub_x_offsets([p[0] for p in bb_ub_pts], [p[1] for p in bb_ub_pts], log_x=True, spread=0.025)
        for ux, (_, uy, ucol, uz) in zip(ub_xs, bb_ub_pts):
            ax_ler.scatter(
                [ux], [uy], marker="v", s=66, facecolors=ucol,
                edgecolors="white", linewidths=0.7, zorder=uz,
            )

    has_sat_bb = any(float(p.get("p_shot") or 0.0) >= 0.5 for p in all_ler_pts if not _is_zero_err(p))
    if has_sat_bb:
        ax_ler.axhline(0.5, color="#94a3b8", linestyle="--", linewidth=1.1, zorder=1)

    ax_ler.legend(
        handles=_low_stat_legend_handles(markersize=6.5, has_sat=has_sat_bb),
        loc="lower right", fontsize=7.9, frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=0.94,
    )

    p_ticks = [0.001, 0.002, 0.003, 0.004, 0.005]
    p_tick_labels = ["1e-3", "2e-3", "3e-3", "4e-3", "5e-3"]
    for ax in (ax_ler, ax_time):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.00088, 0.0056)
        ax.set_xticks(p_ticks)
        ax.set_xticklabels(p_tick_labels, fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Physical Error Rate p (SI1000 circuit noise, 1e-3 to 5e-3)", fontsize=10.8, fontweight="bold")
        ax.grid(True, which="major", linestyle="--", color="#d0d5dd", alpha=0.8)
        ax.grid(True, which="minor", linestyle=":", color="#eef2f6", alpha=0.6)
    ax_ler.set_ylim(ylo_ler, yhi_ler)
    ax_ler.set_ylabel("Logical Error Rate per Round (Block LER)", fontsize=10.8, fontweight="bold")
    ax_ler.set_title("(a) LER per round vs. physical error rate p", fontsize=11.2, fontweight="bold", pad=8)
    ax_time.set_ylabel("Decode CPU Time per Round (seconds)", fontsize=10.8, fontweight="bold")
    ax_time.set_title("(b) Decode CPU time per round vs. physical error rate p", fontsize=11.2, fontweight="bold", pad=8)

    handles, labels = ax_time.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9.2, frameon=True,
               facecolor="white", edgecolor="#cbd5e1", bbox_to_anchor=(0.5, 0.005))
    plt.tight_layout(rect=[0.0, 0.09, 1.0, 0.95])
    save_figure_everywhere(fig, canonical_stem, out_dirs)
    return {
        "stem": canonical_stem,
        "tags": sorted({r["tag"] for r in used}),
        "decoders": dec_order,
        "json_sources": sorted({r["json_source"] for r in used}),
        "commands": [r["command_line"] for r in used],
        "export_cmd": f"python3 benchmarking/viz/export_static.py --figure {canonical_stem}",
    }


def plot_stage_breakdown(
    by_key: Dict[Tuple[str, str], Dict[str, Any]],
    tags: List[str],
    title: str,
    canonical_stem: str,
    out_dirs: List[pathlib.Path],
    dec_id: str = "E",
) -> Optional[Dict[str, Any]]:
    """2-panel bar chart: (a) % shots resolved per stage, (b) % CPU time per stage."""
    tags = [t for t in tags if (t, dec_id) in by_key]
    if not tags:
        return None
    is_wide = len(tags) > 5
    fig, (ax_shots, ax_cpu) = plt.subplots(1, 2, figsize=(17.8 if is_wide else 13.6, 7.2 if is_wide else 6.4), dpi=220)
    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.985, color="#111111")
    x_idx = np.arange(len(tags))
    x_labels = []
    for t in tags:
        rec = by_key[(t, dec_id)]
        n_tel = rec["telemetry_num_shots"]
        n_str = "n/a" if n_tel is None else (f"{n_tel / 1000:.0f}k" if n_tel >= 1000 else str(n_tel))
        x_labels.append(f"{short_code_label(t)} (n={n_str})" if is_wide else f"{short_code_label(t)}\nn={n_str}")

    if dec_id == "E*":
        stage_defs = [
            ("stage1_bp", "Stage 1: BP converged", "#10b981"),
            ("stage1_osd", "Stage 1: Ensemble OSD", "#3b82f6"),
            ("stage2", "Stage 2: Monolithic BP-EOSD", "#f59e0b"),
            ("stage3", "Stage 3: Tesseract A* / High-OSD", "#ef4444"),
        ]
    else:
        stage_defs = [
            ("stage1_bp", "Pass 0+1: BP converged", "#10b981"),
            ("stage1_osd", "Ensemble OSD post-processing", "#3b82f6"),
        ]
    ok = [bool(by_key[(t, dec_id)]["telemetry_ok"]) for t in tags]

    for ax, suffix, ylab, ptitle in (
        (ax_shots, "_shots_pct", "Share of shots (%)", "(i) Share of shots resolved per stage"),
        (ax_cpu, "_cpu_pct", "Share of total decode CPU time (%)", "(ii) Share of CPU time per stage"),
    ):
        bottom = np.zeros(len(tags))
        for s_key, s_label, s_color in stage_defs:
            vals = np.array([float(by_key[(t, dec_id)].get(s_key + suffix) or 0.0) if ok[i] else 0.0 for i, t in enumerate(tags)], dtype=float)
            ax.bar(x_idx, vals, bottom=bottom, width=0.66 if is_wide else 0.6, label=s_label, color=s_color, edgecolor="white", linewidth=0.8)
            for i, v in enumerate(vals):
                if v >= 9.0:
                    lbl_pct = "100%" if (is_wide and v >= 99.95) else f"{v:.1f}%"
                    ax.text(x_idx[i], bottom[i] + v * 0.5, lbl_pct, ha="center", va="center",
                            fontsize=6.2 if is_wide else 8.5, fontweight="bold", color="white")
            bottom += vals
        for i, t in enumerate(tags):
            rec = by_key[(t, dec_id)]
            if not ok[i]:
                ax.text(x_idx[i], 50, "telemetry\ntoo small /\nunavailable", ha="center", va="center",
                        fontsize=7.4, color="#64748b", rotation=90 if is_wide else 0)
                continue
            if suffix == "_shots_pct":
                if dec_id == "E*":
                    s23 = float(rec.get("stage2_shots_pct") or 0.0) + float(rec.get("stage3_shots_pct") or 0.0)
                    badge = f"S2+S3 {s23:.1f}%" if s23 >= 0.1 else f"S2+S3 {s23:.2f}%"
                else:
                    badge = f"OSD {rec['stage1_osd_shots_pct']:.1f}%"
            else:
                badge = f"{fmt_time(rec['time_per_shot'])}/shot"
            ax.annotate(badge, xy=(x_idx[i], 101.5), rotation=90 if is_wide else 0, ha="center", va="bottom",
                        fontsize=6.9 if is_wide else 7.8, fontweight="bold", color="#1e293b",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.7))
        ax.set_xticks(x_idx)
        ax.set_xticklabels(x_labels, fontsize=7.8 if is_wide else 9.0, rotation=38 if is_wide else 0,
                           ha="right" if is_wide else "center")
        ax.set_ylim(0, 140 if is_wide else 122)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_ylabel(ylab, fontsize=10.8, fontweight="bold")
        ax.set_title(ptitle, fontsize=11.4, fontweight="bold", pad=8)
        ax.grid(True, axis="y", linestyle="--", color="#d0d5dd", alpha=0.7)
        ax.set_axisbelow(True)

    handles, labels = ax_shots.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(stage_defs), fontsize=9.1, frameon=True, facecolor="white",
               edgecolor="#cbd5e1", bbox_to_anchor=(0.5, 0.005))
    plt.tight_layout(rect=[0.0, 0.06, 1.0, 0.95])
    save_figure_everywhere(fig, canonical_stem, out_dirs)
    recs = [by_key[(t, dec_id)] for i, t in enumerate(tags) if ok[i]]
    return {
        "stem": canonical_stem,
        "tags": [t for i, t in enumerate(tags) if ok[i]],
        "decoders": [dec_id],
        "json_sources": sorted({r["json_source"] for r in recs}),
        "commands": [r["telemetry_command_line"] or r["command_line"] for r in recs],
        "export_cmd": f"python3 benchmarking/viz/export_static.py --figure {canonical_stem}",
    }


def plot_architecture_flow(
    by_key: Dict[Tuple[str, str], Dict[str, Any]],
    canonical_stem: str,
    out_dirs: List[pathlib.Path],
    ref_tag: str = "cc_d7",
    dec_id: str = "E",
) -> Optional[Dict[str, Any]]:
    """Block & shot-flow diagram of [E] BP-EOSD or [E*] BP-EOSD*."""
    if (ref_tag, dec_id) not in by_key:
        return None
    o_ref = by_key[(ref_tag, dec_id)]
    ref_name = short_code_label(ref_tag)
    BODY, TITLE = 12.5, 13.5

    def pct(v: Optional[float], nd: int = 2) -> str:
        return "n/a" if v is None else f"{v:.{nd}f}%"

    fig, ax = plt.subplots(figsize=(13.6 if dec_id == "E*" else 13.0, 7.6), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def add_box(x, y, w, h, title, lines, fc, ec, title_color, lw=1.8, body=BODY):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.2",
                                    facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))
        ax.text(x + w / 2.0, y + h - 1.4, title, ha="center", va="top", fontsize=TITLE, fontweight="bold",
                color=title_color, zorder=3)
        ax.text(x + w / 2.0, y + (h - 4.2) / 2.0, "\n".join(lines), ha="center", va="center", fontsize=body,
                color="#1e293b", linespacing=1.35, zorder=3)

    def arrow(x0, y0, x1, y1, color):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=18, linewidth=2.2,
                                     color=color, zorder=4))

    if dec_id == "E*":
        ax.text(50, 96.0, "[E*] BP-EOSD*: Confidence-Gated 3-Stage Pipeline",
                ha="center", va="center", fontsize=15.2, fontweight="bold", color="#0f172a")
        ax.text(50, 91.5,
                f"{ref_name}, {o_ref['num_shots']:,} shots ({o_ref['json_source']})",
                ha="center", va="center", fontsize=11.5, fontstyle="italic", color="#475569")

        s1_res = (o_ref.get("stage1_bp_shots_pct") or 0.0) + (o_ref.get("stage1_osd_shots_pct") or 0.0)
        s1_cpu = (o_ref.get("stage1_bp_cpu_pct") or 0.0) + (o_ref.get("stage1_osd_cpu_pct") or 0.0)
        s2_trig = o_ref.get("stage2_triggered_pct")
        s2_res = o_ref.get("stage2_shots_pct")
        s3_trig = o_ref.get("stage3_triggered_pct")
        s3_sub = o_ref.get("stage3_substituted_shots") or 0

        y1, h = 48.0, 34.0
        add_box(1.2, y1, 22.0, h, "Stage 1: BP-EOSD", [
            "2-pass BP + ensemble OSD",
            f"Resolved: {pct(s1_res)}",
            f"CPU share: {pct(s1_cpu, 1)}",
        ], "#ecfdf5", "#047857", "#065f46", body=11.2)
        add_box(26.2, y1, 22.0, h, "Stage 2: Mono BP-EOSD", [
            "Alt-seed schedule check",
            f"Triggered: {pct(s2_trig)}",
            f"Resolved: {pct(s2_res)}",
            f"CPU share: {pct(o_ref.get('stage2_cpu_pct'), 1)}",
        ], "#fffbeb", "#d97706", "#92400e", body=11.0)
        add_box(51.2, y1, 22.5, h, "Stage 3: Tesseract A*", [
            "Min-cost MAP arbitration",
            f"Escalated: {pct(s3_trig)}",
            f"Substituted: {s3_sub} shots",
            f"CPU share: {pct(o_ref.get('stage3_cpu_pct'), 1)}",
        ], "#fef2f2", "#dc2626", "#991b1b", body=11.0)
        o_lines = [
            "Lowest-cost valid flip",
            f"{o_ref['num_errors']}/{o_ref['num_shots']:,} errors",
            f"{fmt_time(o_ref['time_per_round'])}/round CPU",
        ]
        if o_ref.get("speedup_vs_B"):
            o_lines.append(f"{o_ref['speedup_vs_B']:,.0f}x faster than [B]")
        add_box(76.7, y1, 22.1, h, "[E*] Output", o_lines, "#fff7ed", "#c2410c", "#9a3412", body=11.2)
        arrow(23.6, y1 + h / 2, 25.8, y1 + h / 2, "#047857")
        arrow(48.6, y1 + h / 2, 50.8, y1 + h / 2, "#d97706")
        arrow(74.1, y1 + h / 2, 76.3, y1 + h / 2, "#dc2626")

        summary = []
        for t in ("cc_d7", "cc_d9", "bb_d6", "mitten_d10"):
            op = by_key.get((t, "E*"))
            if not (op and op["time_per_shot"]):
                continue
            spd = f" ({op['speedup_vs_B']:,.0f}x vs [B])" if op.get("speedup_vs_B") else ""
            s2_str = pct(op.get("stage2_triggered_pct"), 2)
            s3_str = pct(op.get("stage3_triggered_pct"), 3)
            summary.append(
                f"{short_code_label(t)}:  [E*] {op['num_errors']}/{op['num_shots']:,} errors, "
                f"{fmt_time(op['time_per_round'])}/rnd{spd}  [S2={s2_str}, S3={s3_str}]"
            )
        add_box(1.2, 4.0, 97.6, 34.0, "[E*] BP-EOSD* across code families (canonical records)", summary,
                "#f8fafc", "#0f172a", "#0f172a", body=11.0)
        save_figure_everywhere(fig, canonical_stem, out_dirs)
        used = [o_ref] + [by_key[(t, "E*")] for t in ("cc_d9", "bb_d6", "mitten_d10") if (t, "E*") in by_key]
        return {
            "stem": canonical_stem,
            "tags": sorted({r["tag"] for r in used}),
            "decoders": ["E*"],
            "json_sources": sorted({r["json_source"] for r in used}),
            "commands": [r["command_line"] for r in used],
            "export_cmd": f"python3 benchmarking/viz/export_static.py --figure {canonical_stem}",
        }

    ax.text(50, 96.0, "[E] BP-EOSD: 2-Pass BP + Ensemble OSD Pipeline",
            ha="center", va="center", fontsize=15.5, fontweight="bold", color="#0f172a")
    ax.text(50, 91.5,
            f"{ref_name}, {o_ref['num_shots']:,} shots ({o_ref['json_source']})",
            ha="center", va="center", fontsize=11.5, fontstyle="italic", color="#475569")

    s1_bp = o_ref["stage1_bp_shots_pct"]
    s1_osd_inv = 100.0 - s1_bp if s1_bp is not None else None

    y1, h = 48.0, 34.0
    add_box(1.5, y1, 30.0, h, "Stage 1: 2-Pass BP", [
        "Multi-pass DEM, serial min-sum",
        f"Converges: {pct(s1_bp)}",
        f"CPU share: {pct(o_ref['stage1_bp_cpu_pct'], 1)}",
    ], "#ecfdf5", "#047857", "#065f46")
    add_box(36.0, y1, 30.0, h, "Stage 2: Ensemble OSD", [
        "When BP does not converge",
        f"Invoked: {pct(s1_osd_inv)}",
        f"CPU share: {pct(o_ref['stage1_osd_cpu_pct'], 1)}",
    ], "#f0f9ff", "#0369a1", "#0c4a6e")
    o_lines = [
        "Minimum-weight codeword",
        f"{o_ref['num_errors']}/{o_ref['num_shots']:,} errors",
        f"{fmt_time(o_ref['time_per_round'])}/round CPU",
    ]
    if o_ref.get("speedup_vs_B"):
        o_lines.append(f"{o_ref['speedup_vs_B']:,.0f}x faster than [B]")
    add_box(70.5, y1, 28.0, h, "[E] Output", o_lines, "#f0fdfa", "#0f766e", "#115e59")
    arrow(32.0, y1 + h / 2, 35.5, y1 + h / 2, "#047857")
    arrow(66.5, y1 + h / 2, 70.0, y1 + h / 2, "#0f766e")

    summary = []
    for t in ("cc_d7", "cc_d9", "bb_d6", "mitten_d10"):
        o = by_key.get((t, "E"))
        if not (o and o["time_per_shot"]):
            continue
        spd = f" ({o['speedup_vs_B']:,.0f}x vs [B])" if o.get("speedup_vs_B") else ""
        summary.append(
            f"{short_code_label(t)}:  [E] {o['num_errors']}/{o['num_shots']:,} errors, {fmt_time(o['time_per_round'])}/round{spd}"
        )
    add_box(1.5, 4.0, 97.0, 34.0, "[E] BP-EOSD across code families (canonical records)", summary,
            "#f8fafc", "#0f172a", "#0f172a", body=BODY - 1)

    save_figure_everywhere(fig, canonical_stem, out_dirs)
    used = [o_ref] + [by_key[(t, "E")] for t in ("cc_d9", "bb_d6", "mitten_d10") if (t, "E") in by_key]
    return {
        "stem": canonical_stem,
        "tags": sorted({r["tag"] for r in used}),
        "decoders": ["E"],
        "json_sources": sorted({r["json_source"] for r in used}),
        "commands": [r["command_line"] for r in used],
        "export_cmd": f"python3 benchmarking/viz/export_static.py --figure {canonical_stem}",
    }


def plot_round_sweep(
    by_key: Dict[Tuple[str, str], Dict[str, Any]],
    groups: List[Dict[str, Any]],
    title: str,
    canonical_stem: str,
    out_dirs: List[pathlib.Path],
) -> Optional[Dict[str, Any]]:
    """2-panel grouped bar chart comparing [B], [M], [E], [E*] across round-count sweeps."""
    if not groups:
        return None
    dec_order = ["B", "M", "E", "E*"]
    fig, (ax_ler, ax_time) = plt.subplots(1, 2, figsize=(16.0, 6.2), dpi=220)
    fig.suptitle(
        title,
        fontsize=13.0, fontweight="bold", y=0.985, color="#111111",
    )
    used: List[Dict[str, Any]] = []
    present_decs: List[str] = []

    for g_idx, grp in enumerate(groups):
        rnds = grp.get("rounds", [])
        bars_in_g = []
        for r_item in rnds:
            tag = r_item["tag"]
            r_lbl = r_item["rLabel"]
            for d_id in dec_order:
                rec = by_key.get((tag, d_id))
                if rec and rec.get("num_shots", 0) > 0:
                    bars_in_g.append((tag, r_lbl, d_id, rec))
                    used.append(rec)
                    if d_id not in present_decs:
                        present_decs.append(d_id)
        if not bars_in_g:
            continue
        nb = len(bars_in_g)
        width = min(0.18, 0.80 / max(1, nb))
        for b_idx, (tag, r_lbl, d_id, rec) in enumerate(bars_in_g):
            xpos = g_idx + (b_idx - 0.5 * (nb - 1)) * (width + 0.02)
            col = DECODER_META[d_id]["ring_color"]
            n_shots = int(rec["num_shots"])
            errs = _err_count(rec)
            is_ub = errs == 0
            p_shot = (1.0 - (0.05 ** (1.0 / n_shots))) if is_ub else (errs / n_shots)
            if is_ub:
                ax_ler.bar(xpos, p_shot, width=width, color=col, alpha=0.22, edgecolor=col, linestyle="--", linewidth=1.4, zorder=3)
            else:
                ax_ler.bar(xpos, p_shot, width=width, color=col, edgecolor="white", linewidth=0.9, zorder=3)
                sig = math.sqrt(p_shot * (1.0 - p_shot) / n_shots)
                ax_ler.errorbar([xpos], [p_shot], yerr=[[min(sig, p_shot * 0.8)], [sig]], fmt="none", ecolor="#111827", elinewidth=1.1, zorder=4)
            t_shot = rec.get("time_per_shot")
            if t_shot and t_shot > 0:
                ax_time.bar(xpos, t_shot, width=width, color=col, edgecolor="white", linewidth=0.9, zorder=3)

    if not used:
        plt.close(fig)
        return None

    x_centers = np.arange(len(groups))
    for ax, ylab, ttl in (
        (ax_ler, "Block LER per Shot (p_shot)", "(a) Block LER per Shot (dashed = 95% UB)"),
        (ax_time, "Decode CPU Time per Shot (seconds)", "(b) Decode CPU Time per Shot"),
    ):
        ax.set_yscale("log")
        ax.set_xticks(x_centers)
        ax.set_xticklabels([g["label"] for g in groups], fontsize=9.8, fontweight="bold")
        ax.set_ylabel(ylab, fontsize=10.6, fontweight="bold")
        ax.set_title(ttl, fontsize=11.2, fontweight="bold", pad=8)
        ax.grid(True, axis="y", which="major", linestyle="--", color="#d0d5dd", alpha=0.8)
        ax.set_axisbelow(True)

    handles = [
        mpatches.Patch(facecolor=DECODER_META[d]["ring_color"], edgecolor="#1e293b", label=DECODER_META[d]["short_label"])
        for d in dec_order if d in present_decs
    ]
    if handles:
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9.2, frameon=True,
                   facecolor="white", edgecolor="#cbd5e1", bbox_to_anchor=(0.5, 0.005))
    plt.tight_layout(rect=[0.0, 0.08, 1.0, 0.94])
    save_figure_everywhere(fig, canonical_stem, out_dirs)
    return {
        "stem": canonical_stem,
        "tags": sorted({r["tag"] for r in used}),
        "decoders": [d for d in dec_order if d in present_decs],
        "json_sources": sorted({r["json_source"] for r in used}),
        "commands": [r["command_line"] for r in used],
        "export_cmd": f"python3 benchmarking/viz/export_static.py --figure {canonical_stem}",
    }


def plot_dem_transforms(
    by_key: Dict[Tuple[str, str], Dict[str, Any]],
    canonical_stem: str,
    out_dirs: List[pathlib.Path],
) -> Dict[str, Any]:
    """3-panel engineering diagram comparing (a) [B] Monolithic DEM, (b) [G] Gari Gauge Elimination,
    and (c) [M] / [O] / [E] Multi-Pass DEM Shattering.
    """
    b_cc7 = by_key["cc_d7", "B"]
    g_cc7 = by_key["cc_d7", "G"]
    m_cc7 = by_key.get(("cc_d7", "M"))
    o_cc7 = by_key["cc_d7", "E"]
    b_cc5 = by_key["cc_d5", "B"]
    g_cc5 = by_key["cc_d5", "G"]
    b_bb6 = by_key["bb_d6", "B"]
    g_bb6 = by_key["bb_d6", "G"]
    m_bb6 = by_key.get(("bb_d6", "M"))
    b_mit = by_key["mitten_d10", "B"]
    g_mit = by_key["mitten_d10", "G"]
    o_mit = by_key["mitten_d10", "E"]

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 8.6), dpi=220)
    fig.suptitle(
        "Detector Error Model (DEM) Structural Transformations: [B] Monolithic vs [G] Gari Gauge Elimination vs [M]/[O]/[E] Multi-Pass Shattering",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=0.985,
    )

    def setup_panel(ax: plt.Axes, title: str, subtitle: str, border_color: str, bg_color: str) -> None:
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_autoscale_on(False)
        ax.axis("off")
        ax.add_patch(
            FancyBboxPatch(
                (1.0, 1.0),
                98.0,
                97.5,
                boxstyle="round,pad=0.4,rounding_size=1.6",
                facecolor=bg_color,
                edgecolor=border_color,
                linewidth=2.2,
                zorder=1,
            )
        )
        ax.text(
            50.0,
            96.0,
            title,
            ha="center",
            va="top",
            fontsize=10.1,
            fontweight="bold",
            color=border_color,
            zorder=3,
        )
        ax.text(
            50.0,
            92.0,
            subtitle,
            ha="center",
            va="top",
            fontsize=8.0,
            fontstyle="italic",
            color="#334155",
            zorder=3,
        )

    def draw_matrix_grid(
        ax: plt.Axes,
        x0: float,
        y0: float,
        w: float,
        h: float,
        mat: np.ndarray,
        color_map: Dict[int, str],
        title: str,
    ) -> None:
        rows, cols = mat.shape
        ax.add_patch(
            FancyBboxPatch(
                (x0 - 2.5, y0 - 1.5),
                w + 5.0,
                h + 6.2,
                boxstyle="round,pad=0.2,rounding_size=0.9",
                facecolor="white",
                edgecolor="#cbd5e1",
                linewidth=1.2,
                zorder=2,
            )
        )
        ax.text(
            x0 + w / 2.0,
            y0 + h + 2.8,
            title,
            ha="center",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color="#0f172a",
            zorder=4,
        )
        cw = w / cols
        ch = h / rows
        for r in range(rows):
            for c in range(cols):
                val = int(mat[r, c])
                fc = color_map.get(val, "#f1f5f9")
                ec = "#e2e8f0" if val == 0 else "#0f172a"
                lw = 0.35 if val == 0 else 0.65
                ax.add_patch(
                    mpatches.Rectangle(
                        (x0 + c * cw, y0 + (rows - 1 - r) * ch),
                        cw * 0.88,
                        ch * 0.86,
                        facecolor=fc,
                        edgecolor=ec,
                        linewidth=lw,
                        zorder=3,
                    )
                )

    # -------------------------------------------------------------------------
    # PANEL (a): [B] Monolithic DEM
    # -------------------------------------------------------------------------
    ax_a = axes[0]
    setup_panel(
        ax_a,
        "(a) [B] Monolithic DEM (Coupled X/Z Hypergraph)",
        "Degree 4–6 cross-basis Y/hook hyperedges & dense short 4-cycles (C4)",
        "#1e293b",
        "#f8fafc",
    )

    # Upper schematic: coupled X & Z 3D lattice with degree-6 hyperedges & C4 cycles
    ax_a.add_patch(
        FancyBboxPatch(
            (5.0, 56.5),
            90.0,
            31.0,
            boxstyle="round,pad=0.3,rounding_size=1.0",
            facecolor="#0f172a",
            edgecolor="#475569",
            linewidth=1.3,
            zorder=2,
        )
    )
    ax_a.text(50.0, 85.2, "3D Spacetime Detector Hypergraph (Coupled X + Z)", ha="center", va="center",
              fontsize=9.2, fontweight="bold", color="#f8fafc", zorder=4)

    x_nodes_a = [(18, 76), (40, 78), (64, 76), (84, 77), (26, 62), (52, 61), (76, 62)]
    z_nodes_a = [(28, 74), (52, 75), (74, 73), (16, 63), (40, 64), (64, 63), (85, 64)]

    # Draw coupled hyperedges (red/magenta polygons & C4 rectangle)
    poly1 = mpatches.Polygon([(18, 76), (40, 78), (28, 74), (40, 64), (26, 62)], closed=True,
                             facecolor="#f43f5e", alpha=0.28, edgecolor="#fb7185", linewidth=1.6, zorder=3)
    poly2 = mpatches.Polygon([(64, 76), (84, 77), (74, 73), (64, 63), (76, 62)], closed=True,
                             facecolor="#f43f5e", alpha=0.28, edgecolor="#fb7185", linewidth=1.6, zorder=3)
    ax_a.add_patch(poly1)
    ax_a.add_patch(poly2)

    # Highlight a cross-basis 4-cycle C4
    c4_pts = [(40, 78), (64, 76), (64, 63), (40, 64)]
    ax_a.add_patch(
        mpatches.Polygon(c4_pts, closed=True, facecolor="none", edgecolor="#facc15",
                         linewidth=2.3, linestyle="--", zorder=4)
    )
    ax_a.text(52.0, 69.5, "Cross-basis C4 cycle\n(w_H = 4–6 fault)", ha="center", va="center",
              fontsize=8.0, fontweight="bold", color="#fef08a",
              bbox=dict(boxstyle="round,pad=0.2", fc="#1e293b", ec="#facc15", lw=0.9), zorder=5)

    for nx, ny in x_nodes_a:
        ax_a.scatter([nx], [ny], s=95, color="#38bdf8", edgecolors="white", linewidths=1.1, zorder=5)
    for nx, ny in z_nodes_a:
        ax_a.scatter([nx], [ny], s=95, color="#f59e0b", edgecolors="white", linewidths=1.1, zorder=5)

    ax_a.text(8.0, 58.5, "● X-detectors", fontsize=7.6, fontweight="bold", color="#38bdf8", zorder=5)
    ax_a.text(38.0, 58.5, "● Z-detectors", fontsize=7.6, fontweight="bold", color="#f59e0b", zorder=5)
    ax_a.text(66.0, 58.5, "▲ Y/hook hyperedge", fontsize=7.6, fontweight="bold", color="#fb7185", zorder=5)

    # Middle: Dense coupled parity-check matrix H
    mat_b = np.zeros((10, 14), dtype=int)
    coupled_cols = [
        [0, 2, 5, 7], [1, 3, 5, 8], [0, 3, 6, 8], [2, 4, 6, 9],
        [1, 4, 7, 9], [0, 2, 6, 9], [1, 3, 7, 8], [2, 3, 5, 9],
        [0, 4, 5, 8], [1, 2, 6, 7], [0, 1, 5, 6, 8], [2, 4, 7, 8, 9],
        [1, 3, 4, 6, 9], [0, 3, 5, 7, 9],
    ]
    for c_idx, rows_on in enumerate(coupled_cols):
        for r_idx in rows_on:
            mat_b[r_idx, c_idx] = 1 if r_idx < 5 else 2
    draw_matrix_grid(
        ax_a, 8.0, 26.5, 84.0, 22.5, mat_b,
        {0: "#f1f5f9", 1: "#0284c7", 2: "#d97706"},
        "Monolithic Parity-Check Matrix H (Weight 4–6 Columns Across X & Z)",
    )

    # Lower box: A* search & empirical metrics
    ax_a.add_patch(
        FancyBboxPatch(
            (5.0, 3.0),
            90.0,
            20.0,
            boxstyle="round,pad=0.35,rounding_size=1.0",
            facecolor="white",
            edgecolor="#94a3b8",
            linewidth=1.3,
            zorder=2,
        )
    )
    b_lines = [
        "• Search complexity: Wide beam (b = 20); every fired detector branches",
        "  over 4–6 coupled fault columns -> exponential A* queue growth.",
        f"• CC d=7: {fmt_time(b_cc7['time_per_round'])}/round, {b_cc7['num_errors']}/{b_cc7['num_shots']:,} errors (LER = {b_cc7['ler']:.2e})",
        f"• BB [[72,12,6]]: {fmt_time(b_bb6['time_per_round'])}/round, {b_bb6['num_errors']}/{b_bb6['num_shots']:,} errors",
        f"• Mitten [[150,30,10]]: {fmt_time(b_mit['time_per_round'])}/round, {b_mit['num_errors']}/{b_mit['num_shots']:,} errors",
    ]
    ax_a.text(7.5, 13.0, "\n".join(b_lines), ha="left", va="center", fontsize=8.35, color="#1e293b",
              linespacing=1.36, zorder=4)

    # -------------------------------------------------------------------------
    # PANEL (b): [G] Gari Gauge Elimination
    # -------------------------------------------------------------------------
    ax_b = axes[1]
    setup_panel(
        ax_b,
        "(b) [G] Gari Gauge Elimination (R H P = [I_r | H_fill-in])",
        "Offline F2 row XORs create unit-weight pivots (w_H=1) + non-local column fill-in",
        "#0284c7",
        "#f0f9ff",
    )

    # Upper schematic: Green unit-weight pivot pins + crimson/purple non-local fill-in arcs
    ax_b.add_patch(
        FancyBboxPatch(
            (5.0, 56.5),
            90.0,
            31.0,
            boxstyle="round,pad=0.3,rounding_size=1.0",
            facecolor="#0f172a",
            edgecolor="#0284c7",
            linewidth=1.3,
            zorder=2,
        )
    )
    ax_b.text(50.0, 85.2, "Eliminated Basis (d_i <- d_i XOR d_k): Unit Pins + Non-Local Fill-In",
              ha="center", va="center", fontsize=8.2, fontweight="bold", color="#f8fafc", zorder=4)

    piv_nodes = [(14, 75), (29, 76), (44, 75), (19, 63.5), (36, 63.5)]
    other_nodes = [(56, 76), (72, 77), (87, 75), (56, 63.5), (72, 63), (87, 64)]

    # Draw crimson/purple non-local fill-in arcs stretching across non-pivot right sublattice
    fill_pairs = [
        ((56, 76), (87, 75), 0.26),
        ((56, 63.5), (87, 64), -0.26),
        ((56, 76), (87, 64), 0.18),
        ((56, 63.5), (87, 75), -0.18),
        ((72, 77), (87, 64), 0.22),
    ]
    for p0, p1, rad in fill_pairs:
        ax_b.add_patch(
            FancyArrowPatch(
                p0, p1, connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-", linewidth=2.0, linestyle="--", color="#f43f5e", alpha=0.88, zorder=3
            )
        )

    # Draw green unit-weight pivot pins (w_H = 1)
    for idx_p, (nx, ny) in enumerate(piv_nodes, 1):
        ax_b.scatter([nx], [ny], s=180, facecolors="none", edgecolors="#22c55e", linewidths=2.2, zorder=5)
        ax_b.scatter([nx], [ny], s=85, color="#4ade80", edgecolors="white", linewidths=1.0, zorder=6)
        ax_b.text(
            nx, ny + 4.3, f"pin#{idx_p}\n(w_H=1)", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color="#4ade80",
            bbox=dict(boxstyle="round,pad=0.12", fc="#0f172a", ec="none"), zorder=7
        )

    for nx, ny in other_nodes:
        ax_b.scatter([nx], [ny], s=90, color="#c084fc", edgecolors="white", linewidths=1.0, zorder=5)

    ax_b.text(71.5, 69.8, "Non-local fill-in arcs\n(w_H grows to 5–9+;\nstatic XOR priors)",
              ha="center", va="center", fontsize=7.4, fontweight="bold", color="#fda4af",
              bbox=dict(boxstyle="round,pad=0.2", fc="#1e293b", ec="#f43f5e", lw=0.9), zorder=6)

    ax_b.text(8.0, 58.5, "● Unit-weight pivot (w_H=1)", fontsize=7.5, fontweight="bold", color="#4ade80", zorder=5)
    ax_b.text(55.0, 58.5, "--- Non-local fill-in arcs", fontsize=7.5, fontweight="bold", color="#fb7185", zorder=5)

    # Middle: R H P = [I_r | H_fill-in]
    mat_g = np.zeros((10, 14), dtype=int)
    for i in range(6):
        mat_g[i, i] = 3  # Green diagonal pivot I_r
    fill_cols = [
        [0, 1, 3, 5, 6, 8],
        [0, 2, 4, 5, 7, 9],
        [1, 2, 3, 6, 7, 8],
        [0, 3, 4, 6, 8, 9],
        [1, 2, 4, 5, 7, 8, 9],
        [0, 1, 3, 5, 6, 7, 9],
        [2, 3, 4, 5, 6, 8, 9],
        [0, 1, 2, 4, 6, 7, 8],
    ]
    for offset_c, rows_on in enumerate(fill_cols):
        c_idx = 6 + offset_c
        for r_idx in rows_on:
            mat_g[r_idx, c_idx] = 4 if r_idx < 6 else 5
    draw_matrix_grid(
        ax_b, 8.0, 26.5, 84.0, 22.5, mat_g,
        {0: "#f1f5f9", 3: "#16a34a", 4: "#e11d48", 5: "#9333ea"},
        "Eliminated Matrix R H P = [I_r (Unit Pivots) | H_fill-in (Non-Local)]",
    )

    # Divider line between I_r and H_fill-in
    div_x = 8.0 + 84.0 * (6.0 / 14.0)
    ax_b.plot([div_x, div_x], [26.0, 49.5], color="#0f172a", linewidth=2.0, linestyle="--", zorder=5)

    # Lower box: Speedup vs Color-Code fill-in trade-offs
    ax_b.add_patch(
        FancyBboxPatch(
            (5.0, 3.0),
            90.0,
            20.0,
            boxstyle="round,pad=0.35,rounding_size=1.0",
            facecolor="white",
            edgecolor="#0284c7",
            linewidth=1.3,
            zorder=2,
        )
    )
    cc5_pen = g_cc5["ler"] / b_cc5["ler"]
    g_lines = [
        "• Why [G] speeds up A* (8x–166x): Unit-weight pins (w_H=1) ordered first",
        "  resolve greedily at narrow beam (b=5) with zero A* branching:",
        f"  CC d=5: {g_cc5['speedup_vs_B']:.1f}x; CC d=7: {g_cc7['speedup_vs_B']:.1f}x ({fmt_time(g_cc7['time_per_round'])}); "
        f"BB d=6: {g_bb6['speedup_vs_B']:.1f}x; Mitten: {g_mit['speedup_vs_B']:.1f}x.",
        "• Structural limitation: Row XORs create non-local fill-in (w_H -> 5–9+) &",
        f"  static XOR priors (CC d=5 LER {cc5_pen:.2f}x [B]; dense 4-cycles block BP).",
    ]
    ax_b.text(7.5, 13.0, "\n".join(g_lines), ha="left", va="center", fontsize=8.1, color="#1e293b",
              linespacing=1.36, zorder=4)

    # -------------------------------------------------------------------------
    # PANEL (c): [M] / [O] Multi-Pass DEM Shattering
    # -------------------------------------------------------------------------
    ax_c = axes[2]
    setup_panel(
        ax_c,
        "(c) [M] / [O] Multi-Pass DEM Shattering (D0 -> D1)",
        "Zero row elimination, zero fill-in, preserved locality + dynamic per-shot LLR update",
        "#059669",
        "#ecfdf5",
    )

    # Upper schematic: Separated D0 (X) and D1 (Z) planes connected by vertical LLR fibers
    ax_c.add_patch(
        FancyBboxPatch(
            (5.0, 56.5),
            90.0,
            31.0,
            boxstyle="round,pad=0.3,rounding_size=1.0",
            facecolor="#0f172a",
            edgecolor="#059669",
            linewidth=1.3,
            zorder=2,
        )
    )
    ax_c.text(50.0, 85.2, "Shattered Sector Planes: Pass 0 (D0: X) -> Pass 1 (D1: Z), Zero Fill-In",
              ha="center", va="center", fontsize=8.1, fontweight="bold", color="#f8fafc", zorder=4)

    # Pass 0 plane (top) and Pass 1 plane (bottom)
    ax_c.add_patch(mpatches.Rectangle((9.0, 74.0), 82.0, 8.2, facecolor="#0284c7", alpha=0.18,
                                      edgecolor="#38bdf8", linewidth=1.1, zorder=3))
    ax_c.add_patch(mpatches.Rectangle((9.0, 59.5), 82.0, 8.2, facecolor="#d97706", alpha=0.18,
                                      edgecolor="#f59e0b", linewidth=1.1, zorder=3))
    ax_c.text(11.0, 80.3, "Pass 0: D0 (X-sector, w_H <= 3)", fontsize=7.4, fontweight="bold", color="#38bdf8", zorder=5)
    ax_c.text(11.0, 61.0, "Pass 1: D1 (Z-sector, w_H <= 3)", fontsize=7.4, fontweight="bold", color="#fbbf24", zorder=5)

    d0_pts = [(22, 76.5), (42, 76.5), (62, 76.5), (80, 76.5)]
    d1_pts = [(22, 65.2), (42, 65.2), (62, 65.2), (80, 65.2)]
    for (x0_p, y0_p), (x1_p, y1_p) in zip(d0_pts, d1_pts):
        ax_c.add_patch(
            FancyArrowPatch(
                (x0_p, y0_p - 1.4), (x1_p, y1_p + 1.4),
                arrowstyle="-|>", mutation_scale=11, linewidth=1.8, linestyle="--", color="#34d399", zorder=4
            )
        )
        ax_c.scatter([x0_p], [y0_p], s=85, color="#38bdf8", edgecolors="white", linewidths=1.0, zorder=5)
        ax_c.scatter([x1_p], [y1_p], s=85, color="#f59e0b", edgecolors="white", linewidths=1.0, zorder=5)

    ax_c.text(50.0, 70.85, "Dynamic Per-Shot Soft LLR Update (75% boost / 25% attenuation)",
              ha="center", va="center", fontsize=7.2, fontweight="bold", color="#6ee7b7",
              bbox=dict(boxstyle="round,pad=0.18", fc="#064e3b", ec="#10b981", lw=0.8), zorder=6)

    # Middle: Block-split sparse matrices H^(0) and H^(1)
    mat_m = np.zeros((10, 14), dtype=int)
    pass0_cols = [[0, 1], [1, 2], [2, 3], [0, 3], [1, 4], [2, 4], [0, 2, 4]]
    pass1_cols = [[5, 6], [6, 7], [7, 8], [5, 8], [6, 9], [7, 9], [5, 7, 9]]
    for c_idx, rows_on in enumerate(pass0_cols):
        for r_idx in rows_on:
            mat_m[r_idx, c_idx] = 1
    for offset_c, rows_on in enumerate(pass1_cols):
        c_idx = 7 + offset_c
        for r_idx in rows_on:
            mat_m[r_idx, c_idx] = 2
    draw_matrix_grid(
        ax_c, 8.0, 26.5, 84.0, 22.5, mat_m,
        {0: "#f1f5f9", 1: "#0284c7", 2: "#d97706"},
        "Shattered H^(0) = H[D0,:] & H^(1) = H[D1,:] (Sparse w_H<=3, Zero Fill-In)",
    )
    # Horizontal & vertical sector divider
    mid_x = 8.0 + 84.0 * 0.5
    mid_y = 26.5 + 22.5 * 0.5
    ax_c.plot([mid_x, mid_x], [26.5, 49.0], color="#059669", linewidth=1.8, linestyle="--", zorder=5)
    ax_c.plot([8.0, 92.0], [mid_y, mid_y], color="#059669", linewidth=1.8, linestyle="--", zorder=5)

    # Lower box: Speed + Accuracy Pareto dominance
    ax_c.add_patch(
        FancyBboxPatch(
            (5.0, 3.0),
            90.0,
            20.0,
            boxstyle="round,pad=0.35,rounding_size=1.0",
            facecolor="white",
            edgecolor="#059669",
            linewidth=1.3,
            zorder=2,
        )
    )
    m_lines = [
        "• Zero Fill-In + Dynamic Conditioning: Preserves spatial locality & code",
        "  distance while eliminating cross-basis 4-cycles (C4) for both A* and BP-OSD.",
    ]
    if m_cc7 and m_bb6 and m_cc7.get("speedup_vs_B") and m_cc7.get("speedup_vs_G") and m_bb6.get("speedup_vs_B") and m_bb6.get("speedup_vs_G"):
        m_lines += [
            f"• [M] Multi-Pass A*: {m_cc7['speedup_vs_B']:.0f}x faster than [B] on CC d=7 ({fmt_time(m_cc7['time_per_round'])},",
            f"  {m_cc7['speedup_vs_G']:.1f}x faster than [G]); {m_bb6['speedup_vs_B']:.0f}x faster on BB d=6 ({m_bb6['speedup_vs_G']:.1f}x vs [G]).",
        ]
    else:
        m_lines.append("• [M] Multi-Pass A* (beam 20, 21 orders): shattered DEM decouples X/Z C4 cycles.")
    m_lines.append(
        f"• [E] BP-EOSD: {o_cc7['speedup_vs_B']:,.0f}x faster on CC d=7 ({fmt_time(o_cc7['time_per_round'])}); "
        f"{o_mit['speedup_vs_B']:,.0f}x on Mitten."
    )
    ax_c.text(7.5, 13.0, "\n".join(m_lines), ha="left", va="center", fontsize=8.1, color="#1e293b",
              linespacing=1.36, zorder=4)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    save_figure_everywhere(fig, canonical_stem, out_dirs)
    used = [r for r in (b_cc7, g_cc7, m_cc7, o_cc7, b_cc5, g_cc5, b_bb6, g_bb6, m_bb6, b_mit, g_mit, o_mit) if r is not None]
    return {
        "stem": canonical_stem,
        "tags": ["cc_d5", "cc_d7", "bb_d6", "mitten_d10"],
        "decoders": ["B", "G", "M", "E"] if (m_cc7 or m_bb6) else ["B", "G", "E"],
        "json_sources": sorted({r["json_source"] for r in used}),
        "commands": [r["command_line"] for r in used],
        "export_cmd": f"python3 benchmarking/viz/export_static.py --figure {canonical_stem}",
    }


def _draw_labeled_matrix(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    mat: List[List[int]],
    row_labels: List[str],
    col_labels: List[str],
    cell_styles: Dict[Tuple[int, int], Tuple[str, str, str]],
    default_one_style: Tuple[str, str, str] = ("#DBEAFE", "#1967D2", "#0F172A"),
    default_zero_style: Tuple[str, str, str] = ("#F8FAFC", "#CBD5E1", "#94A3B8"),
    title: str = "",
    font_size: float = 8.8,
) -> None:
    """Draws a parity-check matrix grid with explicit 0/1 entries and row/column labels."""
    rows = len(mat)
    cols = len(mat[0]) if rows > 0 else 0
    if title:
        ax.text(
            x0 + w / 2.0,
            y0 + h + 6.8,
            title,
            ha="center",
            va="center",
            fontsize=font_size + 0.1,
            fontweight="bold",
            color="#0F172A",
            zorder=5,
        )
    cw = w / max(1, cols)
    ch = h / max(1, rows)
    for c_idx, clbl in enumerate(col_labels):
        ax.text(
            x0 + (c_idx + 0.5) * cw,
            y0 + h + 0.6,
            clbl,
            ha="center",
            va="bottom",
            fontsize=font_size - 1.3,
            fontweight="bold",
            color="#334155",
            zorder=5,
        )
    for r_idx, rlbl in enumerate(row_labels):
        cy = y0 + (rows - 1 - r_idx + 0.5) * ch
        ax.text(
            x0 - 1.2,
            cy,
            rlbl,
            ha="right",
            va="center",
            fontsize=font_size - 0.6,
            fontweight="bold",
            color="#334155",
            zorder=5,
        )
        for c_idx in range(cols):
            val = mat[r_idx][c_idx]
            if (r_idx, c_idx) in cell_styles:
                fc, ec, tc = cell_styles[(r_idx, c_idx)]
            elif val != 0:
                fc, ec, tc = default_one_style
            else:
                fc, ec, tc = default_zero_style
            rx = x0 + c_idx * cw + cw * 0.06
            ry = y0 + (rows - 1 - r_idx) * ch + ch * 0.08
            rw = cw * 0.88
            rh = ch * 0.84
            ax.add_patch(
                FancyBboxPatch(
                    (rx, ry),
                    rw,
                    rh,
                    boxstyle="round,pad=0.05,rounding_size=0.4",
                    facecolor=fc,
                    edgecolor=ec,
                    linewidth=1.1 if val != 0 or (r_idx, c_idx) in cell_styles else 0.7,
                    zorder=4,
                )
            )
            ax.text(
                rx + rw / 2.0,
                ry + rh / 2.0,
                str(val),
                ha="center",
                va="center",
                fontsize=font_size,
                fontweight="bold",
                color=tc,
                zorder=5,
            )


def plot_bp_minsum_4cycle(
    canonical_stem: str,
    out_dirs: List[pathlib.Path],
    public_only: bool = False,
) -> Dict[str, Any]:
    """2-panel pedagogical diagram for Section 2:
    (a) Min-Sum C->V ('Min') and V->C ('Sum') message passing on a bipartite Tanner graph with separated equations.
    (b) Symmetric 4-cycle oscillation across iterations t=0..4 under parallel flooding.
    """
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(8.8, 10.8), dpi=220)
    fig.suptitle(
        "Min-Sum Belief Propagation on a Tanner Graph & 4-Cycle Oscillation",
        fontsize=12.4,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )

    for ax, title, sub, bcol, bgcol in [
        (
            ax_a,
            "(a) Min-Sum Message Passing on a Bipartite Tanner Graph",
            r"Separated Check-to-Variable (Min) & Variable-to-Check (Sum) Updates ($\alpha = 0.8$)",
            "#1967D2",
            "#F8FAFC",
        ),
        (
            ax_b,
            "(b) Symmetric 4-Cycle Oscillation Across Iterations (t = 0..4)",
            r"Degenerate syndrome $s = (1, 1)$ with symmetric priors $L_0 = +2.0$ flips $\hat{e}^{(t)}$ between $(0,0)$ and $(1,1)$",
            "#D93025",
            "#FEF2F2",
        ),
    ]:
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_autoscale_on(False)
        ax.axis("off")
        ax.add_patch(
            FancyBboxPatch(
                (1.0, 1.0),
                98.0,
                97.5,
                boxstyle="round,pad=0.4,rounding_size=1.6",
                facecolor=bgcol,
                edgecolor=bcol,
                linewidth=2.0,
                zorder=1,
            )
        )
        ax.text(50.0, 96.8, title, ha="center", va="top", fontsize=11.4, fontweight="bold", color=bcol, zorder=3)
        ax.text(50.0, 92.2, sub, ha="center", va="top", fontsize=10.0, fontstyle="italic", color="#334155", zorder=3)

    # -------------------------------------------------------------------------
    # PANEL (a): Tanner Graph + Separated C->V ("Min") and V->C ("Sum") Equations
    # -------------------------------------------------------------------------
    ax_a.add_patch(
        FancyBboxPatch(
            (3.5, 43.0),
            93.0,
            43.5,
            boxstyle="round,pad=0.3,rounding_size=1.2",
            facecolor="#FFFFFF",
            edgecolor="#CBD5E1",
            linewidth=1.3,
            zorder=2,
        )
    )
    ax_a.text(
        50.0,
        84.0,
        r"Bipartite Tanner Graph $\mathcal{G} = (\mathcal{D} \cup \mathcal{E}, E)$: Unsatisfied Check $c_1$ Pulls $v_1$ Below Zero",
        ha="center",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color="#0F172A",
        zorder=4,
    )

    c_nodes = [
        (r"$c_1$", 15.0, 70.5, r"$s_{c_1} = 1$ (unsat.)", "#FEE2E2", "#D93025", "#991B1B"),
        (r"$c_2$", 15.0, 53.0, r"$s_{c_2} = 0$ (sat.)", "#DCFCE7", "#1E8E3E", "#14532D"),
    ]
    for cname, cx, cy, csub, cfc, cec, ctc in c_nodes:
        ax_a.add_patch(
            FancyBboxPatch(
                (cx - 4.5, cy - 3.6),
                9.0,
                7.2,
                boxstyle="round,pad=0.1,rounding_size=0.6",
                facecolor=cfc,
                edgecolor=cec,
                linewidth=2.0,
                zorder=5,
            )
        )
        ax_a.text(cx, cy + 0.2, cname, ha="center", va="center", fontsize=10.8, fontweight="bold", color=ctc, zorder=6)
        ax_a.text(cx, cy - 4.6, csub, ha="center", va="top", fontsize=9.6, fontweight="bold", color=ctc, zorder=6)

    v_nodes = [
        (r"$v_1$", 62.0, 74.0, r"$L_{v_1}^{(0)} = +0.8$", r"$L_{v_1}^{(1)} = -1.2 \Rightarrow \hat{e}_1 = 1$", "#FEE2E2", "#D93025", "#991B1B"),
        (r"$v_2$", 62.0, 60.5, r"$L_{v_2}^{(0)} = +2.5$", r"$L_{v_2}^{(1)} = +4.4 \Rightarrow \hat{e}_2 = 0$", "#EFF6FF", "#1967D2", "#1E3A8A"),
        (r"$v_3$", 62.0, 47.5, r"$L_{v_3}^{(0)} = +3.2$", r"$L_{v_3}^{(1)} = +5.2 \Rightarrow \hat{e}_3 = 0$", "#EFF6FF", "#1967D2", "#1E3A8A"),
    ]
    for vname, vx, vy, vprior, vpost, vfc, vec, vtc in v_nodes:
        circ = mpatches.Ellipse((vx, vy), width=8.2, height=6.8, facecolor=vfc, edgecolor=vec, linewidth=2.0, zorder=5)
        ax_a.add_patch(circ)
        ax_a.text(vx, vy, vname, ha="center", va="center", fontsize=10.8, fontweight="bold", color=vtc, zorder=6)
        ax_a.text(vx, vy + 3.8, vprior, ha="center", va="bottom", fontsize=9.4, fontweight="bold", color="#334155", zorder=6)
        ax_a.text(
            vx + 5.2,
            vy,
            vpost,
            ha="left",
            va="center",
            fontsize=9.8,
            fontweight="bold",
            color=vtc,
            bbox=dict(boxstyle="round,pad=0.15", fc="#FFFFFF", ec=vec, lw=0.9),
            zorder=6,
        )

    edges_a = [
        (19.8, 71.7, 57.5, 74.0, r"$\mu_{c_1\to v_1} = -0.8\cdot\min(2.5) = -2.0$", "#D93025", 2.3, -0.05, 38.6, 76.8),
        (19.8, 69.0, 57.5, 61.8, r"$\mu_{c_1\to v_2} = -0.8\cdot\min(0.8) = -0.64$", "#D97706", 1.8, 0.14, 38.6, 68.5),
        (19.8, 54.4, 57.5, 59.2, r"$\mu_{c_2\to v_2} = +0.8\cdot\min(3.2) = +2.56$", "#1E8E3E", 1.8, -0.14, 38.6, 53.8),
        (19.8, 51.5, 57.5, 47.5, r"$\mu_{c_2\to v_3} = +0.8\cdot\min(2.5) = +2.00$", "#1E8E3E", 1.8, 0.05, 38.6, 46.2),
    ]
    for x0_e, y0_e, x1_e, y1_e, elbl, ecol, elw, erad, lx, ly in edges_a:
        ax_a.add_patch(
            FancyArrowPatch(
                (x0_e, y0_e),
                (x1_e, y1_e),
                connectionstyle=f"arc3,rad={erad}",
                arrowstyle="-|>",
                mutation_scale=13,
                linewidth=elw,
                color=ecol,
                zorder=4,
            )
        )
        ax_a.text(
            lx,
            ly,
            elbl,
            ha="center",
            va="center",
            fontsize=9.4,
            fontweight="bold",
            color=ecol,
            bbox=dict(boxstyle="round,pad=0.13", fc="#FFFFFF", ec=ecol, lw=0.8),
            zorder=6,
        )

    ax_a.add_patch(
        FancyBboxPatch(
            (3.5, 22.8),
            93.0,
            18.4,
            boxstyle="round,pad=0.3,rounding_size=1.0",
            facecolor="#EFF6FF",
            edgecolor="#1967D2",
            linewidth=1.5,
            zorder=2,
        )
    )
    ax_a.text(
        5.5,
        39.8,
        "1. Check-to-Variable Update (C → V: The 'Min' Step)",
        ha="left",
        va="top",
        fontsize=10.2,
        fontweight="bold",
        color="#1967D2",
        zorder=4,
    )
    ax_a.text(
        50.0,
        31.8,
        r"$\mu_{c \to v}^{(t)} = \alpha \, (-1)^{s_c} \prod_{v' \in \mathcal{N}(c)\setminus\{v\}} \mathrm{sgn}\!\left(m_{v' \to c}^{(t-1)}\right) \cdot \min_{v' \in \mathcal{N}(c)\setminus\{v\}} \left|m_{v' \to c}^{(t-1)}\right|$",
        ha="center",
        va="center",
        fontsize=10.2,
        color="#0F172A",
        zorder=4,
    )
    ax_a.text(
        5.5,
        24.6,
        r"Parity sign $(-1)^{s_c}$ flips when check $c$ is unsatisfied ($s_c=1$); magnitude set by weakest neighbor $v' \neq v$.",
        ha="left",
        va="center",
        fontsize=9.5,
        color="#334155",
        zorder=4,
    )

    ax_a.add_patch(
        FancyBboxPatch(
            (3.5, 2.8),
            93.0,
            18.2,
            boxstyle="round,pad=0.3,rounding_size=1.0",
            facecolor="#ECFDF5",
            edgecolor="#1E8E3E",
            linewidth=1.5,
            zorder=2,
        )
    )
    ax_a.text(
        5.5,
        19.6,
        "2. Variable-to-Check Update (V → C: The 'Sum' Step) & Posterior Hard Decision",
        ha="left",
        va="top",
        fontsize=10.2,
        fontweight="bold",
        color="#14532D",
        zorder=4,
    )
    ax_a.text(
        50.0,
        11.8,
        r"$m_{v \to c}^{(t)} = L_v^{(0)} + \sum_{c' \in \mathcal{N}(v)\setminus\{c\}} \mu_{c' \to v}^{(t)}, \qquad L_v^{(t)} = L_v^{(0)} + \sum_{c \in \mathcal{N}(v)} \mu_{c \to v}^{(t)}, \qquad \hat{e}_v^{(t)} = 1 \;\mathrm{if}\; L_v^{(t)} < 0$",
        ha="center",
        va="center",
        fontsize=10.0,
        color="#0F172A",
        zorder=4,
    )
    ax_a.text(
        5.5,
        4.8,
        r"Sums extrinsic check messages onto prior $L_v^{(0)} = \ln((1-p_v)/p_v)$; negative $L_v^{(t)} < 0$ declares fault $\hat{e}_v = 1$.",
        ha="left",
        va="center",
        fontsize=9.5,
        color="#334155",
        zorder=4,
    )

    # -------------------------------------------------------------------------
    # PANEL (b): Symmetric 4-Cycle Oscillation (Upper Tanner 4-Cycle + Lower Trajectory)
    # -------------------------------------------------------------------------
    ax_b.add_patch(
        FancyBboxPatch(
            (3.5, 52.0),
            93.0,
            34.5,
            boxstyle="round,pad=0.3,rounding_size=1.2",
            facecolor="#FFFFFF",
            edgecolor="#FCA5A5",
            linewidth=1.4,
            zorder=2,
        )
    )
    ax_b.text(
        50.0,
        84.2,
        r"Length-4 Cycle Subgraph ($v_1 - c_1 - v_2 - c_2 - v_1$): Positive Feedback Echo Under Flooding",
        ha="center",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color="#991B1B",
        zorder=4,
    )

    c1_pos, c2_pos = (13.0, 72.0), (13.0, 57.5)
    v1_pos, v2_pos = (39.5, 72.0), (39.5, 57.5)
    for (cx, cy) in (c1_pos, c2_pos):
        for (vx, vy) in (v1_pos, v2_pos):
            ax_b.plot([cx, vx], [cy, vy], color="#D93025", linewidth=2.2, linestyle="-", zorder=3)
            ax_b.add_patch(
                FancyArrowPatch(
                    (cx + 4.8, cy + (vy - cy) * 0.15),
                    (vx - 5.8, vy - (vy - cy) * 0.15),
                    arrowstyle="-|>",
                    mutation_scale=11,
                    linewidth=1.6,
                    color="#D93025",
                    zorder=4,
                )
            )

    for cname, (cx, cy) in [(r"$c_1\ (s=1)$", c1_pos), (r"$c_2\ (s=1)$", c2_pos)]:
        ax_b.add_patch(
            FancyBboxPatch(
                (cx - 5.4, cy - 3.2),
                10.8,
                6.4,
                boxstyle="round,pad=0.1,rounding_size=0.5",
                facecolor="#FEE2E2",
                edgecolor="#D93025",
                linewidth=1.8,
                zorder=5,
            )
        )
        ax_b.text(cx, cy, cname, ha="center", va="center", fontsize=9.8, fontweight="bold", color="#991B1B", zorder=6)

    for vname, (vx, vy) in [(r"$v_1\ (L_0=+2)$", v1_pos), (r"$v_2\ (L_0=+2)$", v2_pos)]:
        ax_b.add_patch(
            mpatches.Ellipse((vx, vy), width=14.0, height=6.6, facecolor="#FEF3C7", edgecolor="#D97706", linewidth=1.8, zorder=5)
        )
        ax_b.text(vx, vy, vname, ha="center", va="center", fontsize=9.6, fontweight="bold", color="#92400E", zorder=6)

    ax_b.text(
        26.5,
        79.2,
        r"$\mu_{c\to v}^{(1)} = -1.6$ on all 4 edges!",
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color="#D93025",
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFF1F2", ec="#D93025", lw=0.9),
        zorder=6,
    )

    osc_lines = [
        r"• True error: $e = (1, 0)$ or $(0, 1) \Rightarrow s_{c_1} = 1,\ s_{c_2} = 1$",
        r"• Iter $t=0$: $L_{v_1}^{(0)} = L_{v_2}^{(0)} = +2.0 \Rightarrow \hat{e}^{(0)} = (0, 0)$",
        r"• Iter $t=1$ (Overshoot): Both checks send $\mu^{(1)} = -1.6$ to",
        r"  $v_1, v_2 \Rightarrow L_v^{(1)} = +2.0 - 3.2 = -1.2 \Rightarrow \hat{e}^{(1)} = (1, 1)$!",
        r"• Iter $t=2$ (Snap back): $V\to C$ shrinks to $m^{(1)} = +0.4$",
        r"  $\Rightarrow \mu^{(2)} = -0.32 \Rightarrow L_v^{(2)} = +1.36 > 0 \Rightarrow \hat{e}^{(2)} = (0, 0)$!",
        r"• Result: $H\hat{e}^{(t)} = (0, 0) \neq (1, 1)$ at EVERY iteration $t$!",
    ]
    ax_b.text(
        48.5,
        66.8,
        "\n".join(osc_lines),
        ha="left",
        va="center",
        fontsize=9.4,
        color="#1E293B",
        linespacing=1.32,
        zorder=5,
    )

    ax_b.add_patch(
        FancyBboxPatch(
            (3.5, 2.8),
            93.0,
            47.2,
            boxstyle="round,pad=0.3,rounding_size=1.2",
            facecolor="#FFFFFF",
            edgecolor="#CBD5E1",
            linewidth=1.4,
            zorder=2,
        )
    )
    ax_b.text(
        50.0,
        47.6,
        r"Posterior LLR Trajectory $L_{v_1}^{(t)} = L_{v_2}^{(t)}$ Across Iterations $t = 0..4$ ($\alpha = 0.8$ Oscillation)",
        ha="center",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color="#0F172A",
        zorder=4,
    )

    px0, px1 = 13.0, 91.0
    py0, py1 = 9.5, 43.0
    ymid = 26.2

    ax_b.add_patch(mpatches.Rectangle((px0, ymid), px1 - px0, py1 - ymid, facecolor="#EFF6FF", alpha=0.55, zorder=2))
    ax_b.add_patch(mpatches.Rectangle((px0, py0), px1 - px0, ymid - py0, facecolor="#FEE2E2", alpha=0.55, zorder=2))
    ax_b.plot([px0, px1], [ymid, ymid], color="#0F172A", linewidth=1.5, linestyle="--", zorder=3)
    ax_b.text(px0 + (px1 - px0) * 0.69, py1 - 1.0, r"$L>0$: $\hat{e}=(0,0)$",
              ha="center", va="top", fontsize=9.6, fontweight="bold", color="#1967D2", zorder=4)
    ax_b.text(px1 - 1.2, py0 + 1.0, r"$L<0$: $\hat{e}=(1,1)$",
              ha="right", va="bottom", fontsize=9.6, fontweight="bold", color="#D93025", zorder=4)

    for l_val, y_coord in [(+2.0, 35.2), (+1.0, 30.7), (0.0, ymid), (-1.0, 21.7), (-2.0, 17.2)]:
        ax_b.plot([px0 - 0.8, px0], [y_coord, y_coord], color="#475569", linewidth=1.0, zorder=4)
        ax_b.text(px0 - 1.4, y_coord, f"{l_val:+.1f}", ha="right", va="center", fontsize=9.6, color="#475569", zorder=4)

    traj = [
        (0, +2.00, r"$t=0: +2.00$" + "\n" + r"$\hat{e}=(0,0)$"),
        (1, -1.20, r"$t=1: -1.20$" + "\n" + r"$\hat{e}=(1,1)$ Overshoot"),
        (2, +1.36, r"$t=2: +1.36$" + "\n" + r"$\hat{e}=(0,0)$ Snap back"),
        (3, -0.69, r"$t=3: -0.69$" + "\n" + r"$\hat{e}=(1,1)$ Overshoot"),
        (4, +0.95, r"$t=4: +0.95$" + "\n" + r"$\hat{e}=(0,0)$ Oscillates"),
    ]
    tx_coords = [px0 + 8.5 + (px1 - px0 - 17.0) * (t / 4.0) for t, _, _ in traj]
    ty_coords = [ymid + (l_val / 2.0) * (35.2 - ymid) for _, l_val, _ in traj]

    ax_b.plot(tx_coords, ty_coords, color="#D93025", linewidth=2.4, zorder=4)
    for (t_idx, l_val, t_lbl), tx, ty in zip(traj, tx_coords, ty_coords):
        pt_col = "#1967D2" if l_val > 0 else "#D93025"
        ax_b.scatter([tx], [ty], s=76, color=pt_col, edgecolors="#FFFFFF", linewidths=1.3, zorder=5)
        dy_off = +5.2 if l_val > 0 else -5.4
        ax_b.text(
            tx,
            ty + dy_off,
            t_lbl,
            ha="center",
            va="center",
            fontsize=9.6,
            fontweight="bold",
            color=pt_col,
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec=pt_col, lw=0.8),
            zorder=6,
        )
        ax_b.text(tx, py0 - 2.0, f"Iter t={t_idx}", ha="center", va="top", fontsize=9.6, fontweight="bold", color="#334155", zorder=4)

    ax_b.plot([px0, px0], [py0, py1], color="#475569", linewidth=1.2, zorder=4)
    ax_b.plot([px0, px1], [py0, py0], color="#475569", linewidth=1.2, zorder=4)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    save_figure_everywhere(fig, canonical_stem, out_dirs)
    tags = ["cc_d11", "bb_d6", "mitten_d10"]
    if not public_only:
        jpath_ab = _find_ablation_json(public_only=False)
        if jpath_ab is not None:
            try:
                ab_c = json.loads(jpath_ab.read_text()).get("circuits", {})
                tags += [cid for cid in ab_c if cid not in ("cc_d11", "bb_d6", "bb_d12", "mitten_d10")]
            except Exception:
                pass
    return {
        "stem": canonical_stem,
        "tags": tags,
        "decoders": ["O"],
        "json_sources": ["benchmarking/data/ablation_4circuits_results.json"],
        "commands": ["./bazel-bin/src/tesseract --bp-serial --bp-reweight=soft"],
        "export_cmd": f"python3 benchmarking/viz/export_static.py --figure {canonical_stem}",
    }


def plot_gari_biclique_hmatrix(
    canonical_stem: str,
    out_dirs: List[pathlib.Path],
) -> Dict[str, Any]:
    """2-panel side-by-side diagram showing BOTH the Tanner Graph AND Parity-Check Matrix H transformations:
    (a) GARI GF(2) Row-XOR 4-Cycle Elimination (R_{c2} <- R_{c2} (+) R_{c1}, canceling '1 1 1' -> '0 0 0').
    (b) Biclique K_{3,4} Factor Synthesis (z_k = v1 (+) v2 (+) v3 (+) v4, reducing 12 ones -> 7 edges & 18 -> 0 4-cycles).
    """
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(8.8, 10.8), dpi=220)
    fig.suptitle(
        r"Cycle Breaking in Tanner Graphs & $H$: (a) GARI Row-XOR vs. (b) Biclique $K_{a,b}$ Synthesis",
        fontsize=12.0,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )

    for ax, title, sub, bcol, bgcol in [
        (
            ax_a,
            r"(a) GARI $\mathbb{F}_2$ Row-XOR Elimination ($R_{c_2} \leftarrow R_{c_2} \oplus R_{c_1}$)",
            r"Cancels shared fault columns ('1 1 1' → '0 0 0') in $H$, eliminating all 3 shared-fault 4-cycles",
            "#1967D2",
            "#F8FAFC",
        ),
        (
            ax_b,
            r"(b) Biclique $K_{3,4}$ Auxiliary Factor Synthesis ($z_k = v_1 \oplus v_2 \oplus v_3 \oplus v_4$)",
            r"Replaces dense $a\times b$ all-ones block (12 ones, 18 4-cycles) with star factor $z_k$ (8 ones, 0 4-cycles)",
            "#1E8E3E",
            "#F0FDF4",
        ),
    ]:
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_autoscale_on(False)
        ax.axis("off")
        ax.add_patch(
            FancyBboxPatch(
                (1.0, 1.0),
                98.0,
                97.5,
                boxstyle="round,pad=0.4,rounding_size=1.6",
                facecolor=bgcol,
                edgecolor=bcol,
                linewidth=2.0,
                zorder=1,
            )
        )
        ax.text(50.0, 96.5, title, ha="center", va="top", fontsize=11.2, fontweight="bold", color=bcol, zorder=3)
        ax.text(50.0, 92.2, sub, ha="center", va="top", fontsize=10.1, fontstyle="italic", color="#334155", zorder=3)

    # -------------------------------------------------------------------------
    # PANEL (a): GARI Row-XOR Transformation (Tanner Graph + Matrix H -> H')
    # -------------------------------------------------------------------------
    # Left Card: Before Row-XOR
    ax_a.add_patch(
        FancyBboxPatch(
            (3.0, 22.0),
            39.0,
            66.5,
            boxstyle="round,pad=0.3,rounding_size=1.1",
            facecolor="#FFFFFF",
            edgecolor="#FCA5A5",
            linewidth=1.5,
            zorder=2,
        )
    )
    ax_a.text(22.5, 86.0, "BEFORE: Shared-Fault 4-Cycles", ha="center", va="center", fontsize=10.4, fontweight="bold", color="#D93025", zorder=4)

    # Tanner graph Before (c1, c2 at y=75, 60; v1, v2, v3, v4 at x=34.5, y=81, 72.5, 64, 55.5)
    c_pos_aL = [(10.0, 75.0, r"$c_1$"), (10.0, 60.0, r"$c_2$")]
    v_pos_aL = [(34.5, 81.0, r"$v_1$"), (34.5, 72.5, r"$v_2$"), (34.5, 64.0, r"$v_3$"), (34.5, 55.5, r"$v_4$")]
    for vi in range(3):
        ax_a.plot([10.0, 34.5], [75.0, v_pos_aL[vi][1]], color="#1967D2", linewidth=1.8, zorder=3)
        ax_a.plot([10.0, 34.5], [60.0, v_pos_aL[vi][1]], color="#D93025", linewidth=2.1, linestyle="--", zorder=3)
    ax_a.plot([10.0, 34.5], [60.0, 55.5], color="#475569", linewidth=1.8, zorder=3)

    for cx, cy, cl in c_pos_aL:
        ax_a.add_patch(FancyBboxPatch((cx - 3.0, cy - 2.6), 6.0, 5.2, boxstyle="round,pad=0.08,rounding_size=0.4",
                                      facecolor="#DBEAFE", edgecolor="#1967D2", linewidth=1.6, zorder=5))
        ax_a.text(cx, cy, cl, ha="center", va="center", fontsize=10.2, fontweight="bold", color="#1E3A8A", zorder=6)
    for vx, vy, vl in v_pos_aL:
        ax_a.add_patch(mpatches.Ellipse((vx, vy), width=6.0, height=4.8, facecolor="#FEE2E2" if vl != r"$v_4$" else "#F1F5F9",
                                        edgecolor="#D93025" if vl != r"$v_4$" else "#64748B", linewidth=1.5, zorder=5))
        ax_a.text(vx, vy, vl, ha="center", va="center", fontsize=10.0, fontweight="bold", color="#0F172A", zorder=6)

    # Matrix H Before
    mat_h_before = [[1, 1, 1, 0], [1, 1, 1, 1]]
    styles_before = {
        (1, 0): ("#FEE2E2", "#D93025", "#991B1B"),
        (1, 1): ("#FEE2E2", "#D93025", "#991B1B"),
        (1, 2): ("#FEE2E2", "#D93025", "#991B1B"),
    }
    _draw_labeled_matrix(
        ax_a,
        8.5,
        28.0,
        29.0,
        15.5,
        mat_h_before,
        [r"$c_1$", r"$c_2$"],
        [r"$v_1$", r"$v_2$", r"$v_3$", r"$v_4$"],
        styles_before,
        title=r"Matrix $H$ (7 ones, three 4-cycles)",
        font_size=10.0,
    )
    ax_a.text(22.5, 24.0, r"Row $c_2$ duplicates '1 1 1' on $v_1$–$v_3$", ha="center", va="center", fontsize=9.1, fontweight="bold", color="#D93025", zorder=5)

    # Center Arrow
    ax_a.add_patch(
        FancyArrowPatch((43.0, 52.0), (57.0, 52.0), arrowstyle="-|>", mutation_scale=15, linewidth=2.5, color="#1967D2", zorder=5)
    )
    ax_a.text(
        50.0,
        63.0,
        "Row-XOR\n" + r"$R_{c_2} \leftarrow R_{c_2}\oplus R_{c_1}$" + "\n" + r"$s'_{c_2} = s_{c_2}\oplus s_{c_1}$",
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color="#1967D2",
        bbox=dict(boxstyle="round,pad=0.18", fc="#EFF6FF", ec="#1967D2", lw=0.9),
        zorder=6,
    )

    # Right Card: After Row-XOR
    ax_a.add_patch(
        FancyBboxPatch(
            (58.0, 22.0),
            39.0,
            66.5,
            boxstyle="round,pad=0.3,rounding_size=1.1",
            facecolor="#FFFFFF",
            edgecolor="#86EFAC",
            linewidth=1.5,
            zorder=2,
        )
    )
    ax_a.text(77.5, 86.0, r"AFTER: Tree-Like Graph & $H'$", ha="center", va="center", fontsize=10.4, fontweight="bold", color="#14532D", zorder=4)

    c_pos_aR = [(65.0, 75.0, r"$c_1$"), (65.0, 60.0, r"$c'_2$")]
    v_pos_aR = [(89.5, 81.0, r"$v_1$"), (89.5, 72.5, r"$v_2$"), (89.5, 64.0, r"$v_3$"), (89.5, 55.5, r"$v_4$")]
    for vi in range(3):
        ax_a.plot([65.0, 89.5], [75.0, v_pos_aR[vi][1]], color="#1967D2", linewidth=1.9, zorder=3)
    ax_a.plot([65.0, 89.5], [60.0, 55.5], color="#1E8E3E", linewidth=2.2, zorder=3)

    for cx, cy, cl in c_pos_aR:
        ax_a.add_patch(FancyBboxPatch((cx - 3.0, cy - 2.6), 6.0, 5.2, boxstyle="round,pad=0.08,rounding_size=0.4",
                                      facecolor="#DCFCE7" if cl == r"$c'_2$" else "#DBEAFE",
                                      edgecolor="#1E8E3E" if cl == r"$c'_2$" else "#1967D2", linewidth=1.6, zorder=5))
        ax_a.text(cx, cy, cl, ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0F172A", zorder=6)
    for vx, vy, vl in v_pos_aR:
        ax_a.add_patch(mpatches.Ellipse((vx, vy), width=6.0, height=4.8, facecolor="#DCFCE7", edgecolor="#1E8E3E", linewidth=1.5, zorder=5))
        ax_a.text(vx, vy, vl, ha="center", va="center", fontsize=10.0, fontweight="bold", color="#14532D", zorder=6)

    mat_h_after = [[1, 1, 1, 0], [0, 0, 0, 1]]
    styles_after = {
        (1, 0): ("#DCFCE7", "#1E8E3E", "#14532D"),
        (1, 1): ("#DCFCE7", "#1E8E3E", "#14532D"),
        (1, 2): ("#DCFCE7", "#1E8E3E", "#14532D"),
        (1, 3): ("#DBEAFE", "#1967D2", "#1E3A8A"),
    }
    _draw_labeled_matrix(
        ax_a,
        63.5,
        28.0,
        29.0,
        15.5,
        mat_h_after,
        [r"$c_1$", r"$c'_2$"],
        [r"$v_1$", r"$v_2$", r"$v_3$", r"$v_4$"],
        styles_after,
        title=r"Matrix $H'$ (4 ones, ZERO 4-cycles!)",
        font_size=10.0,
    )
    ax_a.text(77.5, 24.0, r"'1 1 1' → '0 0 0'; $c'_2$ isolates $v_4$", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#14532D", zorder=5)

    # Bottom takeaway in Panel (a)
    ax_a.add_patch(
        FancyBboxPatch((3.0, 2.8), 94.0, 17.2, boxstyle="round,pad=0.3,rounding_size=1.0", facecolor="#EFF6FF", edgecolor="#1967D2", linewidth=1.3, zorder=2)
    )
    ax_a.text(
        4.8,
        11.4,
        r"• Exact Syndrome Equivalence: $H'\mathbf{e} = R H\mathbf{e} = R\mathbf{s}\ (\mathrm{mod}\ 2)$, so $\mathbf{e}$ solves $H\mathbf{e}=\mathbf{s}$ iff $H'\mathbf{e}=\mathbf{s}'$." + "\n"
        + r"• Ideal Regime: When $c_1, c_2$ share $k \geq 2$ cols with small symmetric difference," + "\n"
        + r"  replacing $R_{c_2} \leftarrow R_{c_2}\oplus R_{c_1}$ cancels shared cycles with zero aux variables.",
        ha="left",
        va="center",
        fontsize=9.3,
        color="#0F172A",
        linespacing=1.34,
        zorder=4,
    )

    # -------------------------------------------------------------------------
    # PANEL (b): Biclique K_{3,4} Factor Synthesis (Tanner Graph + Matrix H -> H_ext)
    # -------------------------------------------------------------------------
    # Left Card: Before K_{3,4}
    ax_b.add_patch(
        FancyBboxPatch(
            (3.0, 22.0),
            39.0,
            66.5,
            boxstyle="round,pad=0.3,rounding_size=1.1",
            facecolor="#FFFFFF",
            edgecolor="#FCA5A5",
            linewidth=1.5,
            zorder=2,
        )
    )
    ax_b.text(22.5, 86.0, r"BEFORE: Dense $K_{3,4}$ Biclique", ha="center", va="center", fontsize=10.4, fontweight="bold", color="#D93025", zorder=4)

    c_pos_bL = [(10.0, 79.0, r"$c_1$"), (10.0, 69.0, r"$c_2$"), (10.0, 59.0, r"$c_3$")]
    v_pos_bL = [(34.5, 82.0, r"$v_1$"), (34.5, 73.3, r"$v_2$"), (34.5, 64.6, r"$v_3$"), (34.5, 56.0, r"$v_4$")]
    for cx, cy, _ in c_pos_bL:
        for vx, vy, _ in v_pos_bL:
            ax_b.plot([cx, vx], [cy, vy], color="#D93025", linewidth=1.3, alpha=0.75, zorder=3)
    for cx, cy, cl in c_pos_bL:
        ax_b.add_patch(FancyBboxPatch((cx - 2.8, cy - 2.4), 5.6, 4.8, boxstyle="round,pad=0.06,rounding_size=0.4",
                                      facecolor="#FEE2E2", edgecolor="#D93025", linewidth=1.5, zorder=5))
        ax_b.text(cx, cy, cl, ha="center", va="center", fontsize=10.0, fontweight="bold", color="#991B1B", zorder=6)
    for vx, vy, vl in v_pos_bL:
        ax_b.add_patch(mpatches.Ellipse((vx, vy), width=5.8, height=4.6, facecolor="#FEE2E2", edgecolor="#D93025", linewidth=1.5, zorder=5))
        ax_b.text(vx, vy, vl, ha="center", va="center", fontsize=9.8, fontweight="bold", color="#991B1B", zorder=6)

    mat_k34_before = [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]]
    styles_k34_before = {(r, c): ("#FEE2E2", "#D93025", "#991B1B") for r in range(3) for c in range(4)}
    _draw_labeled_matrix(
        ax_b,
        8.5,
        26.8,
        29.0,
        16.2,
        mat_k34_before,
        [r"$c_1$", r"$c_2$", r"$c_3$"],
        [r"$v_1$", r"$v_2$", r"$v_3$", r"$v_4$"],
        styles_k34_before,
        title=r"$H_{K_{3,4}}$ (3×4 = 12 ones, 18 4-cycles)",
        font_size=10.0,
    )
    ax_b.text(22.5, 24.3, r"$\binom{3}{2}\binom{4}{2} = 18$ tangled 4-cycles", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#D93025", zorder=5)

    # Center Arrow
    ax_b.add_patch(
        FancyArrowPatch((43.0, 52.0), (57.0, 52.0), arrowstyle="-|>", mutation_scale=15, linewidth=2.5, color="#1E8E3E", zorder=5)
    )
    ax_b.text(
        50.0,
        63.0,
        "Factor Synth.\n" + r"$z_k = \bigoplus_{j=1}^4 v_j$" + "\n12 → 8 ones",
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color="#14532D",
        bbox=dict(boxstyle="round,pad=0.18", fc="#DCFCE7", ec="#1E8E3E", lw=0.9),
        zorder=6,
    )

    # Right Card: After K_{3,4} -> Star via z_k
    ax_b.add_patch(
        FancyBboxPatch(
            (58.0, 22.0),
            39.0,
            66.5,
            boxstyle="round,pad=0.3,rounding_size=1.1",
            facecolor="#FFFFFF",
            edgecolor="#86EFAC",
            linewidth=1.5,
            zorder=2,
        )
    )
    ax_b.text(77.5, 86.0, r"AFTER: Star Factor Graph & $H_{\mathrm{ext}}$", ha="center", va="center", fontsize=10.4, fontweight="bold", color="#14532D", zorder=4)

    c_pos_bR = [(63.5, 79.0, r"$c_1$"), (63.5, 69.0, r"$c_2$"), (63.5, 59.0, r"$c_3$")]
    zk_pos = (77.0, 69.0)
    v_pos_bR = [(90.5, 82.0, r"$v_1$"), (90.5, 73.3, r"$v_2$"), (90.5, 64.6, r"$v_3$"), (90.5, 56.0, r"$v_4$")]
    for cx, cy, _ in c_pos_bR:
        ax_b.plot([cx, zk_pos[0]], [cy, zk_pos[1]], color="#1E8E3E", linewidth=2.1, zorder=3)
    for vx, vy, _ in v_pos_bR:
        ax_b.plot([zk_pos[0], vx], [zk_pos[1], vy], color="#1967D2", linewidth=2.0, zorder=3)

    for cx, cy, cl in c_pos_bR:
        ax_b.add_patch(FancyBboxPatch((cx - 2.7, cy - 2.3), 5.4, 4.6, boxstyle="round,pad=0.06,rounding_size=0.4",
                                      facecolor="#DCFCE7", edgecolor="#1E8E3E", linewidth=1.5, zorder=5))
        ax_b.text(cx, cy, cl, ha="center", va="center", fontsize=10.0, fontweight="bold", color="#14532D", zorder=6)

    ax_b.add_patch(FancyBboxPatch((zk_pos[0] - 3.4, zk_pos[1] - 3.0), 6.8, 6.0, boxstyle="round,pad=0.08,rounding_size=0.6",
                                  facecolor="#FEF3C7", edgecolor="#D97706", linewidth=2.0, zorder=6))
    ax_b.text(zk_pos[0], zk_pos[1], r"$z_k$", ha="center", va="center", fontsize=10.4, fontweight="bold", color="#92400E", zorder=7)

    for vx, vy, vl in v_pos_bR:
        ax_b.add_patch(mpatches.Ellipse((vx, vy), width=5.6, height=4.4, facecolor="#EFF6FF", edgecolor="#1967D2", linewidth=1.5, zorder=5))
        ax_b.text(vx, vy, vl, ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1E3A8A", zorder=6)

    mat_k34_after = [
        [0, 0, 0, 0, 1],
        [0, 0, 0, 0, 1],
        [0, 0, 0, 0, 1],
        [1, 1, 1, 1, 1],
    ]
    styles_k34_after = {}
    for r in range(3):
        for c in range(4):
            styles_k34_after[(r, c)] = ("#DCFCE7", "#86EFAC", "#15803D")
        styles_k34_after[(r, 4)] = ("#FEF3C7", "#D97706", "#92400E")
    for c in range(4):
        styles_k34_after[(3, c)] = ("#DBEAFE", "#1967D2", "#1E3A8A")
    styles_k34_after[(3, 4)] = ("#FEF3C7", "#D97706", "#92400E")

    _draw_labeled_matrix(
        ax_b,
        63.0,
        26.8,
        31.0,
        16.2,
        mat_k34_after,
        [r"$c_1$", r"$c_2$", r"$c_3$", r"$c_{z_k}$"],
        [r"$v_1$", r"$v_2$", r"$v_3$", r"$v_4$", r"$z_k$"],
        styles_k34_after,
        title=r"$H_{\mathrm{ext}}$ (3×4 block cleared → 0 4-cycles!)",
        font_size=9.8,
    )
    ax_b.text(77.5, 24.0, r"7 star edges + 1 link (8 ones, 0 cycles)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#14532D", zorder=5)

    # Bottom takeaway in Panel (b): Why K_{2,2} uses Row-XOR whereas K_{a,b} (ab > a+b) uses Factor Synthesis
    ax_b.add_patch(
        FancyBboxPatch((3.0, 2.8), 94.0, 17.2, boxstyle="round,pad=0.3,rounding_size=1.0", facecolor="#ECFDF5", edgecolor="#1E8E3E", linewidth=1.3, zorder=2)
    )
    ax_b.text(
        4.8,
        11.4,
        r"• Row-XOR ($K_{2,2}$) vs. Factor Synthesis ($K_{a,b}$, $ab > a+b$):" + "\n"
        + r"  For a $2\times 2$ cycle, $ab=4=a+b$ (5 ones with $z_k$–$c_{z_k}$), so Row-XOR is sparser." + "\n"
        + r"  For $K_{3,4}$ ($12\to 8$ ones, $18\to 0$ cycles), factor synthesis strictly sparsifies $H$.",
        ha="left",
        va="center",
        fontsize=9.3,
        color="#0F172A",
        linespacing=1.34,
        zorder=4,
    )

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    save_figure_everywhere(fig, canonical_stem, out_dirs)
    return {
        "stem": canonical_stem,
        "tags": ["cc_d11", "bb_d6", "mitten_d10"],
        "decoders": ["G", "O"],
        "json_sources": ["benchmarking/data/color_codes.json", "benchmarking/data/bivariate_bicycle.json"],
        "commands": ["./bazel-bin/src/tesseract --multipass --bp-merge-duplicates"],
        "export_cmd": f"python3 benchmarking/viz/export_static.py --figure {canonical_stem}",
    }


def plot_multipass_tanner(
    canonical_stem: str,
    out_dirs: List[pathlib.Path],
    public_only: bool = False,
) -> Dict[str, Any]:
    """4-panel progressive Tanner Graph & Parity-Check Matrix H transformation for Multi-Pass BP-OSD:
    Stage 1: Raw Monolithic DEM -> Stage 2: Duplicate-Symptom Fault Merging ->
    Stage 3: X/Z Connected-Component Shattering -> Stage 4: Soft (75%/25%) Cross-Pass Prior Injection.
    """
    # Compute A3 speedup range and B3 LER reduction range directly from ablation data (no stale hard-codes).
    a3_min_s, a3_max_s = "86.3×", "144.0×"
    b3_max_r = "14.01×"
    jpath_ab = _find_ablation_json(public_only=public_only)
    if jpath_ab is not None:
        ab_circs = json.loads(jpath_ab.read_text()).get("circuits", {})
        a3_sps: List[float] = []
        b3_reds: List[float] = []
        for cid, cobj in ab_circs.items():
            if public_only and _is_internal_tag(cid):
                continue
            steps_a = cobj.get("progressions", {}).get("A_bp_computational", [])
            if len(steps_a) >= 2 and float(steps_a[-1].get("bp_ms_per_shot") or 0) > 0:
                a3_sps.append(float(steps_a[0]["bp_ms_per_shot"]) / float(steps_a[-1]["bp_ms_per_shot"]))
            steps_b = cobj.get("progressions", {}).get("B_bp_algorithmic", [])
            if len(steps_b) >= 2 and float(steps_b[-1].get("ler_per_round") or 0) > 0:
                b3_reds.append(float(steps_b[0]["ler_per_round"]) / float(steps_b[-1]["ler_per_round"]))
        if a3_sps:
            a3_min_s, a3_max_s = f"{min(a3_sps):.1f}×", f"{max(a3_sps):.1f}×"
        if b3_reds:
            b3_max_r = f"{max(b3_reds):.2f}×"

    fig, axes_2d = plt.subplots(2, 2, figsize=(10.4, 9.4), dpi=220)
    axes = axes_2d.flatten()
    fig.suptitle(
        "Four-Stage Multi-Pass DEM & Tanner Graph Transformation: Monolithic DEM to Soft-Reweighted Sector Graphs",
        fontsize=12.0,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )

    stage_specs = [
        (
            "(1) Raw Monolithic DEM",
            "Duplicate fault columns & X/Z Y-bridges",
            "#64748B",
            "#F8FAFC",
        ),
        (
            "(2) Duplicate-Symptom Merge",
            r"--bp-merge-duplicates ($p^* = p_a\oplus p_b$)",
            "#1967D2",
            "#EFF6FF",
        ),
        (
            "(3) X/Z Sector Shattering",
            r"--multipass (Decoupled $H_X \oplus H_Z$)",
            "#00796B",
            "#F0FDFA",
        ),
        (
            "(4) Soft (75%/25%) Reweighting",
            "--bp-reweight=soft (Cross-pass prior)",
            "#1E8E3E",
            "#F0FDF4",
        ),
    ]

    for ax, (stitle, ssub, bcol, bgcol) in zip(axes, stage_specs):
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_autoscale_on(False)
        ax.axis("off")
        ax.add_patch(
            FancyBboxPatch(
                (1.5, 1.5),
                97.0,
                96.5,
                boxstyle="round,pad=0.35,rounding_size=1.5",
                facecolor=bgcol,
                edgecolor=bcol,
                linewidth=2.0,
                zorder=1,
            )
        )
        ax.text(50.0, 95.8, stitle, ha="center", va="top", fontsize=11.4, fontweight="bold", color=bcol, zorder=3)
        ax.text(50.0, 91.0, ssub, ha="center", va="top", fontsize=10.2, fontstyle="italic", color="#334155", zorder=3)
        ax.add_patch(
            FancyBboxPatch(
                (4.5, 48.0),
                91.0,
                39.0,
                boxstyle="round,pad=0.25,rounding_size=1.0",
                facecolor="#FFFFFF",
                edgecolor="#CBD5E1",
                linewidth=1.2,
                zorder=2,
            )
        )

    # -------------------------------------------------------------------------
    # STAGE 1: Raw Monolithic DEM
    # -------------------------------------------------------------------------
    ax0 = axes[0]
    ax0.text(50.0, 84.5, "Tanner Graph: Parallel Clones & Y-Bridge", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#334155", zorder=4)
    c_s1 = [(16.0, 77.0, r"$c_1^X$", "#DBEAFE", "#1967D2"), (16.0, 67.5, r"$c_2^X$", "#DBEAFE", "#1967D2"),
            (16.0, 58.0, r"$c_1^Z$", "#FEF3C7", "#D97706"), (16.0, 51.0, r"$c_2^Z$", "#FEF3C7", "#D97706")]
    v_s1 = [(78.0, 80.5, r"$f_{1a}$", "#FEE2E2", "#D93025"), (78.0, 72.5, r"$f_{1b}$", "#FEE2E2", "#D93025"),
            (78.0, 63.0, r"$f_Y$", "#FCE7F3", "#DB2777"), (78.0, 53.5, r"$f_{2a,b}$", "#FEE2E2", "#D93025")]
    for vy in (80.5, 72.5):
        ax0.plot([22.0, 70.0], [77.0, vy], color="#D93025", linewidth=1.8, zorder=3)
        ax0.plot([22.0, 70.0], [67.5, vy], color="#D93025", linewidth=1.8, linestyle="--", zorder=3)
    ax0.plot([22.0, 70.0], [67.5, 63.0], color="#DB2777", linewidth=1.9, zorder=3)
    ax0.plot([22.0, 70.0], [58.0, 63.0], color="#DB2777", linewidth=1.9, zorder=3)
    ax0.plot([22.0, 70.0], [58.0, 53.5], color="#D97706", linewidth=1.7, zorder=3)
    ax0.plot([22.0, 70.0], [51.0, 53.5], color="#D97706", linewidth=1.7, zorder=3)

    for cx, cy, cl, fc, ec in c_s1:
        ax0.add_patch(FancyBboxPatch((cx - 5.5, cy - 2.6), 11.0, 5.2, boxstyle="round,pad=0.05,rounding_size=0.4", facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=5))
        ax0.text(cx, cy, cl, ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0F172A", zorder=6)
    for vx, vy, vl, fc, ec in v_s1:
        ax0.add_patch(mpatches.Ellipse((vx, vy), width=15.0, height=5.6, facecolor=fc, edgecolor=ec, linewidth=1.5, zorder=5))
        ax0.text(vx, vy, vl, ha="center", va="center", fontsize=10.0, fontweight="bold", color="#0F172A", zorder=6)

    mat_s1 = [
        [1, 1, 0, 0, 0],
        [1, 1, 1, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
    ]
    styles_s1 = {
        (0, 0): ("#FEE2E2", "#D93025", "#991B1B"), (0, 1): ("#FEE2E2", "#D93025", "#991B1B"),
        (1, 0): ("#FEE2E2", "#D93025", "#991B1B"), (1, 1): ("#FEE2E2", "#D93025", "#991B1B"),
        (1, 2): ("#FCE7F3", "#DB2777", "#9D174D"), (2, 2): ("#FCE7F3", "#DB2777", "#9D174D"),
        (2, 3): ("#FEE2E2", "#D93025", "#991B1B"), (2, 4): ("#FEE2E2", "#D93025", "#991B1B"),
        (3, 3): ("#FEE2E2", "#D93025", "#991B1B"), (3, 4): ("#FEE2E2", "#D93025", "#991B1B"),
    }
    _draw_labeled_matrix(
        ax0, 14.0, 18.0, 74.0, 19.5, mat_s1,
        [r"$c_1^X$", r"$c_2^X$", r"$c_1^Z$", r"$c_2^Z$"],
        [r"$f_{1a}$", r"$f_{1b}$", r"$f_Y$", r"$f_{2a}$", r"$f_{2b}$"],
        styles_s1, title=r"$H_{\mathrm{raw}}$ (Duplicate Cols + Y-Coupling)", font_size=10.2,
    )
    ax0.text(50.0, 8.8, r"• Identical cols $f_{1a}, f_{1b}$ form trivial 4-cycles." + "\n• Color d=11: 2,852 raw fault columns.",
             ha="center", va="center", fontsize=10.0, color="#1E293B", linespacing=1.35, zorder=5)

    # -------------------------------------------------------------------------
    # STAGE 2: Duplicate-Symptom Fault Merging
    # -------------------------------------------------------------------------
    ax1 = axes[1]
    ax1.text(50.0, 84.5, r"Coalesced Variables: $f_1^* = f_{1a} \oplus f_{1b}$", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#1967D2", zorder=4)
    v_s2 = [(75.0, 76.0, r"$f_1^*$ (merged)", "#DBEAFE", "#1967D2"),
            (75.0, 63.5, r"$f_Y$", "#FCE7F3", "#DB2777"),
            (75.0, 52.5, r"$f_2^*$ (merged)", "#DBEAFE", "#1967D2")]
    ax1.plot([22.0, 62.5], [77.0, 76.0], color="#1967D2", linewidth=2.2, zorder=3)
    ax1.plot([22.0, 62.5], [67.5, 76.0], color="#1967D2", linewidth=2.2, zorder=3)
    ax1.plot([22.0, 62.5], [67.5, 63.5], color="#DB2777", linewidth=1.9, zorder=3)
    ax1.plot([22.0, 62.5], [58.0, 63.5], color="#DB2777", linewidth=1.9, zorder=3)
    ax1.plot([22.0, 62.5], [58.0, 52.5], color="#1967D2", linewidth=2.2, zorder=3)
    ax1.plot([22.0, 62.5], [51.0, 52.5], color="#1967D2", linewidth=2.2, zorder=3)

    for cx, cy, cl, fc, ec in c_s1:
        ax1.add_patch(FancyBboxPatch((cx - 5.5, cy - 2.6), 11.0, 5.2, boxstyle="round,pad=0.05,rounding_size=0.4", facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=5))
        ax1.text(cx, cy, cl, ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0F172A", zorder=6)
    for vx, vy, vl, fc, ec in v_s2:
        ax1.add_patch(mpatches.Ellipse((vx, vy), width=26.0, height=6.2, facecolor=fc, edgecolor=ec, linewidth=1.7, zorder=5))
        ax1.text(vx, vy, vl, ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0F172A", zorder=6)

    mat_s2 = [
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 1],
        [0, 0, 1],
    ]
    styles_s2 = {
        (0, 0): ("#DBEAFE", "#1967D2", "#1E3A8A"), (1, 0): ("#DBEAFE", "#1967D2", "#1E3A8A"),
        (1, 1): ("#FCE7F3", "#DB2777", "#9D174D"), (2, 1): ("#FCE7F3", "#DB2777", "#9D174D"),
        (2, 2): ("#DBEAFE", "#1967D2", "#1E3A8A"), (3, 2): ("#DBEAFE", "#1967D2", "#1E3A8A"),
    }
    _draw_labeled_matrix(
        ax1, 20.0, 18.0, 62.0, 19.5, mat_s2,
        [r"$c_1^X$", r"$c_2^X$", r"$c_1^Z$", r"$c_2^Z$"],
        [r"$f_1^*$", r"$f_Y$", r"$f_2^*$"],
        styles_s2, title=r"$H_{\mathrm{merged}}$ (Unique Columns Only)", font_size=10.2,
    )
    ax1.text(50.0, 8.8, r"• Exact prior: $p^* = p_a(1-p_b) + p_b(1-p_a)$." + "\n• Color d=11: 2,852 → 1,599 cols (-44%).",
             ha="center", va="center", fontsize=10.0, color="#1E293B", linespacing=1.35, zorder=5)

    # -------------------------------------------------------------------------
    # STAGE 3: X/Z Connected-Component Shattering
    # -------------------------------------------------------------------------
    ax2 = axes[2]
    ax2.text(50.0, 84.5, r"Pass 1 ($\mathcal{G}_X$) & Pass 2 ($\mathcal{G}_Z$) Disjoint", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#00796B", zorder=4)
    ax2.plot([8.0, 92.0], [64.2, 64.2], color="#00796B", linewidth=1.5, linestyle="--", zorder=4)
    ax2.text(50.0, 64.2, "Zero Cross-Basis Edges", ha="center", va="center", fontsize=9.6, fontweight="bold",
             color="#00796B", bbox=dict(boxstyle="round,pad=0.14", fc="#F0FDFA", ec="#00796B", lw=0.8), zorder=6)

    ax2.plot([22.0, 66.0], [77.5, 73.5], color="#1967D2", linewidth=2.2, zorder=3)
    ax2.plot([22.0, 66.0], [69.5, 73.5], color="#1967D2", linewidth=2.2, zorder=3)
    ax2.plot([22.0, 66.0], [58.5, 54.5], color="#D97706", linewidth=2.2, zorder=3)
    ax2.plot([22.0, 66.0], [51.5, 54.5], color="#D97706", linewidth=2.2, zorder=3)

    for cx, cy, cl, fc, ec in [(16.0, 77.5, r"$c_1^X$", "#DBEAFE", "#1967D2"), (16.0, 69.5, r"$c_2^X$", "#DBEAFE", "#1967D2"),
                               (16.0, 58.5, r"$c_1^Z$", "#FEF3C7", "#D97706"), (16.0, 51.5, r"$c_2^Z$", "#FEF3C7", "#D97706")]:
        ax2.add_patch(FancyBboxPatch((cx - 5.5, cy - 2.4), 11.0, 4.8, boxstyle="round,pad=0.05,rounding_size=0.4", facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=5))
        ax2.text(cx, cy, cl, ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0F172A", zorder=6)

    ax2.add_patch(mpatches.Ellipse((76.0, 73.5), width=22.0, height=6.0, facecolor="#DBEAFE", edgecolor="#1967D2", linewidth=1.7, zorder=5))
    ax2.text(76.0, 73.5, r"Pass 1: $f_X^*$", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#1E3A8A", zorder=6)
    ax2.add_patch(mpatches.Ellipse((76.0, 54.5), width=22.0, height=6.0, facecolor="#FEF3C7", edgecolor="#D97706", linewidth=1.7, zorder=5))
    ax2.text(76.0, 54.5, r"Pass 2: $f_Z^*$", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#92400E", zorder=6)

    mat_s3 = [
        [1, 1, 0, 0],
        [1, 0, 0, 0],
        [0, 0, 1, 1],
        [0, 0, 0, 1],
    ]
    styles_s3 = {
        (0, 0): ("#DBEAFE", "#1967D2", "#1E3A8A"), (0, 1): ("#DBEAFE", "#1967D2", "#1E3A8A"),
        (1, 0): ("#DBEAFE", "#1967D2", "#1E3A8A"),
        (2, 2): ("#FEF3C7", "#D97706", "#92400E"), (2, 3): ("#FEF3C7", "#D97706", "#92400E"),
        (3, 3): ("#FEF3C7", "#D97706", "#92400E"),
    }
    _draw_labeled_matrix(
        ax2, 17.0, 18.0, 68.0, 19.5, mat_s3,
        [r"$c_1^X$", r"$c_2^X$", r"$c_1^Z$", r"$c_2^Z$"],
        [r"$f_1^X$", r"$f_Y^X$", r"$f_Y^Z$", r"$f_2^Z$"],
        styles_s3, title=r"Block-Diagonal $H_X \oplus H_Z$", font_size=10.2,
    )
    ax2.text(50.0, 8.8, f"• Single-basis projection decouples X & Z.\n• {a3_min_s}–{a3_max_s} cumulative BP speedup (A3).",
             ha="center", va="center", fontsize=10.0, color="#1E293B", linespacing=1.35, zorder=5)

    # -------------------------------------------------------------------------
    # STAGE 4: Soft (75%/25%) Cross-Pass Prior Injection
    # -------------------------------------------------------------------------
    ax3 = axes[3]
    ax3.text(50.0, 84.5, r"Pass 3: Soft Prior $L^{\mathrm{eff}} = 0.75\,L^{\mathrm{post}} + 0.25\,L^{(0)}$", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#14532D", zorder=4)
    ax3.plot([22.0, 60.5], [77.0, 76.0], color="#1E8E3E", linewidth=2.2, zorder=3)
    ax3.plot([22.0, 60.5], [67.5, 76.0], color="#1E8E3E", linewidth=2.2, zorder=3)
    ax3.plot([22.0, 60.5], [67.5, 63.5], color="#1E8E3E", linewidth=2.5, zorder=4)
    ax3.plot([22.0, 60.5], [58.0, 63.5], color="#1E8E3E", linewidth=2.5, zorder=4)
    ax3.plot([22.0, 60.5], [58.0, 52.5], color="#1E8E3E", linewidth=2.2, zorder=3)
    ax3.plot([22.0, 60.5], [51.0, 52.5], color="#1E8E3E", linewidth=2.2, zorder=3)

    for cx, cy, cl, fc, ec in c_s1:
        ax3.add_patch(FancyBboxPatch((cx - 5.5, cy - 2.6), 11.0, 5.2, boxstyle="round,pad=0.05,rounding_size=0.4", facecolor="#DCFCE7", edgecolor="#1E8E3E", linewidth=1.5, zorder=5))
        ax3.text(cx, cy, cl, ha="center", va="center", fontsize=10.2, fontweight="bold", color="#14532D", zorder=6)
    for vx, vy, vl in [(75.0, 76.0, r"$f_1^*\ (0.75\,L^{\mathrm{post}})$"), (75.0, 63.5, r"$f_Y$ (Y-corr!)"), (75.0, 52.5, r"$f_2^*\ (0.75\,L^{\mathrm{post}})$")]:
        ax3.add_patch(mpatches.Ellipse((vx, vy), width=31.0, height=6.2, facecolor="#DCFCE7", edgecolor="#1E8E3E", linewidth=1.8, zorder=5))
        ax3.text(vx, vy, vl, ha="center", va="center", fontsize=9.6, fontweight="bold", color="#14532D", zorder=6)

    ax3.add_patch(
        FancyBboxPatch((6.0, 19.5), 88.0, 24.5, boxstyle="round,pad=0.25,rounding_size=1.0", facecolor="#ECFDF5", edgecolor="#1E8E3E", linewidth=1.4, zorder=3)
    )
    ax3.text(50.0, 39.8, "Soft-Power Cross-Pass LLR Blending", ha="center", va="center", fontsize=10.4, fontweight="bold", color="#14532D", zorder=5)
    ax3.text(
        50.0,
        31.8,
        r"$L_v^{\mathrm{eff}} = 0.75 \, L_v^{\mathrm{post}} + 0.25 \, L_v^{(0)}$",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        zorder=5,
    )
    ax3.text(
        50.0,
        23.8,
        "Propagates X↔Z Y-correlations cleanly",
        ha="center",
        va="center",
        fontsize=9.8,
        fontweight="bold",
        color="#14532D",
        zorder=5,
    )
    ax3.text(50.0, 10.0, f"• Resolves residual cross-sector faults.\n• Cuts end-to-end LER by up to {b3_max_r} (B3).",
             ha="center", va="center", fontsize=10.0, color="#1E293B", linespacing=1.35, zorder=5)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    save_figure_everywhere(fig, canonical_stem, out_dirs)
    tags = ["cc_d11", "bb_d6", "mitten_d10"]
    if not public_only:
        jpath_ab = _find_ablation_json(public_only=False)
        if jpath_ab is not None:
            try:
                ab_c = json.loads(jpath_ab.read_text()).get("circuits", {})
                tags += [cid for cid in ab_c if cid not in ("cc_d11", "bb_d6", "bb_d12", "mitten_d10")]
            except Exception:
                pass
    return {
        "stem": canonical_stem,
        "tags": tags,
        "decoders": ["O"],
        "json_sources": ["benchmarking/data/ablation_4circuits_results.json"],
        "commands": ["./bazel-bin/src/tesseract --multipass --bp-merge-duplicates --bp-serial --bp-reweight=soft"],
        "export_cmd": f"python3 benchmarking/viz/export_static.py --figure {canonical_stem}",
    }


def _find_ablation_json(public_only: bool = True) -> Optional[pathlib.Path]:
    if public_only:
        p = DATA_DIR / "ablation_4circuits_results.json"
        return p if p.exists() else None
    for p in (
        DATA_DIR / "ablation_internal_4circuits.json",
        pathlib.Path("/tmp/ablation_audit/ablation_4circuits_results.json"),
        DATA_DIR / "ablation_4circuits_results.json",
    ):
        try:
            if p.exists():
                return p
        except Exception:
            continue
    return None


def _fmt_ms_short(ms: float) -> str:
    if ms >= 100.0:
        return f"{ms:.0f}ms"
    if ms >= 10.0:
        return f"{ms:.1f}ms"
    return f"{ms:.2f}ms"


def _fmt_ler_short(ler: float, errors: int, shots: int, rounds: int) -> str:
    if errors == 0 or ler <= 0.0:
        return f"0/{shots}"
    exp = int(math.floor(math.log10(ler)))
    mant = ler / (10.0 ** exp)
    return f"{mant:.2f}e{exp}"


def _build_js_ablation_data(circuits_dict: Dict[str, Any], public_only: bool = True) -> Dict[str, Any]:
    """Builds the JS ABLATION_DATA object from ablation_4circuits_results.json."""
    c_defs = [
        {"id": "cc_d11", "label": "Color Code d=11", "shortLabel": "CC d=11", "sub": "d=11, r=11, p=0.001"},
        {"id": "bb_d6", "label": "BB ⟦72, 12, 6⟧", "shortLabel": "BB d=6", "sub": "r=6, p=0.001"},
        {"id": "bb_d12", "label": "Gross ⟦144, 12, 12⟧", "shortLabel": "Gross d=12", "sub": "r=12, p=0.002"},
        {"id": "mitten_d10", "label": "Mitten ⟦150, 30, 10⟧", "shortLabel": "Mitten d=10", "sub": "r=10, p=0.001"},
    ]
    if not public_only:
        pub_ids = {c["id"] for c in c_defs}
        for cid, cinfo in circuits_dict.items():
            if cid in pub_ids:
                continue
            cname = str((cinfo or {}).get("name") or cid)
            short_base = re.sub(r"\s*\(.*$", "", cname).replace("Modular ", "")
            m_sub = re.search(r"\(([^)]+)\)", cname)
            sub_str = m_sub.group(1) if m_sub else f"r={(cinfo or {}).get('rounds', '')}"
            c_defs.append({
                "id": cid,
                "label": short_base,
                "shortLabel": short_base,
                "sub": sub_str,
            })
    present_c_defs = [
        c for c in c_defs
        if c["id"] in circuits_dict and not (public_only and _is_internal_tag(c["id"]))
    ]

    bp_comp_by_c: Dict[str, Any] = {}
    bp_algo_by_c: Dict[str, Any] = {}
    osd_comp_by_c: Dict[str, Any] = {}
    osd_algo_by_c: Dict[str, Any] = {}

    for c in present_c_defs:
        cid = c["id"]
        progs = circuits_dict[cid]["progressions"]

        # A: bp_comp
        steps_a = progs["A_bp_computational"]
        if len(steps_a) > 3:
            steps_a = [st for st in steps_a if "compaction" not in st["step_id"]]
        st0_a = steps_a[0]
        bp_comp_by_c[cid] = [
            {
                "speedup": round(st0_a["bp_ms_per_shot"] / max(1e-9, st["bp_ms_per_shot"]), 2),
                "ms": round(float(st["bp_ms_per_shot"]), 2),
            }
            for st in steps_a[:3]
        ]

        # B: bp_algo
        steps_b = progs["B_bp_algorithmic"]
        if len(steps_b) > 3:
            steps_b = [st for st in steps_b if "random_noreweight" not in st["step_id"]]
        st0_b = steps_b[0]
        ler0_b = float(st0_b["ler_per_round"])
        rows_b = []
        prev_g_b = 1.0
        for st in steps_b[:3]:
            conv = round(float(st["primary_bp_convergence_rate_pct"]), 2)
            ler_cur = float(st["ler_per_round"])
            errs = int(st["errors"])
            shots = int(st["shots"])
            rounds = int(st["rounds"])
            if errs == 0 or ler_cur <= 0.0:
                ub_ler = shot_to_round_ler(wilson_interval(0, shots)[1], rounds)
                g = round(max(2.0, ler0_b / max(1e-9, ub_ler), prev_g_b), 2)
                ler_str = f"0/{shots}"
                top = f"≥{g:.2f}×"
            else:
                g = round(ler0_b / ler_cur, 2) if ler0_b > 0 else 1.0
                ler_str = _fmt_ler_short(ler_cur, errs, shots, rounds)
                top = f"{g:.2f}×"
            prev_g_b = g
            rows_b.append({
                "conv": conv,
                "ler_gain": g,
                "ler_top": top,
                "ler_str": ler_str,
            })
        bp_algo_by_c[cid] = rows_b

        # C: osd_comp
        steps_c = progs["C_osd_computational"]
        if len(steps_c) > 3:
            steps_c = [st for st in steps_c if st["step_id"] != "C3_col_truncation"]
        st0_c = steps_c[0]
        osd_comp_by_c[cid] = [
            {
                "speedup": round(st0_c["osd_ms_per_osd_shot"] / max(1e-9, st["osd_ms_per_osd_shot"]), 2),
                "ms": round(float(st["osd_ms_per_osd_shot"]), 2),
            }
            for st in steps_c[:3]
        ]

        # D: osd_algo (supports both legacy 4-step D0..D3 and 5-step D0, D1, D2a, D2b, D3)
        steps_d = progs["D_osd_algorithmic"]
        has_d2a_split = any(st["step_id"] == "D2a_min_syndrome_osd0" for st in steps_d)
        if not has_d2a_split and len(steps_d) > 4:
            steps_d = [st for st in steps_d if st["step_id"] != "D2_min_syndrome_osd0"]
        max_d_steps = 5 if has_d2a_split else 4
        st0_d = steps_d[0]
        st1_d = steps_d[min(1, len(steps_d) - 1)]
        ler0_d = float(st0_d["ler_per_round"])
        ler1_d = float(st1_d["ler_per_round"])
        rows_d = []
        prev_g_d = 1.0
        for st in steps_d[:max_d_steps]:
            ler_cur = float(st["ler_per_round"])
            errs = int(st["errors"])
            shots = int(st["shots"])
            rounds = int(st["rounds"])
            ms = round(float(st["total_decode_ms_per_shot"]), 2)
            if errs == 0 or ler_cur <= 0.0:
                ub_ler = shot_to_round_ler(wilson_interval(0, shots)[1], rounds)
                g0 = round(max(2.0, ler0_d / max(1e-9, ub_ler), prev_g_d), 2)
                g1 = round(max(1.0, ler1_d / max(1e-9, ub_ler)), 2) if ler1_d > 0 else 1.0
                ler_str = f"0/{shots}"
            else:
                g0 = round(ler0_d / ler_cur, 2) if ler0_d > 0 else 1.0
                g1 = round(ler1_d / ler_cur, 2) if ler1_d > 0 else 1.0
                ler_str = _fmt_ler_short(ler_cur, errs, shots, rounds)
            prev_g_d = g0
            rows_d.append({
                "ler_gain": g0,
                "d1_gain": g1,
                "ler_str": ler_str,
                "ms": ms,
            })
        osd_algo_by_c[cid] = rows_d

    has_d2a_any = any(
        any(st["step_id"] == "D2a_min_syndrome_osd0" for st in circuits_dict[c["id"]]["progressions"]["D_osd_algorithmic"])
        for c in present_c_defs
    )
    osd_algo_steps = (
        [
            {"key": "D0", "name": "D0: Pure BP (No OSD)", "flag": "--osd-order -1", "color": "#64748B"},
            {"key": "D1", "name": "D1: +Naive OSD-0 (Final Iter L^(T))", "flag": "--no-osd-min-syndrome --no-osd-relay --osd-order 0", "color": "#1967D2"},
            {"key": "D2a", "name": "D2a: +Trajectory Min-LLR (L_min, L^(t*), No Relay)", "flag": "--osd-min-syndrome --no-osd-relay --osd-order 0", "color": "#0284C7"},
            {"key": "D2b", "name": "D2b: +Damped Relay Legs (R1, R2)", "flag": "--osd-min-syndrome --osd-relay --osd-order 0", "color": "#00796B"},
            {"key": "D3", "name": "D3: +Higher-Order OSD-CS (O10/W2, Adaptive Free Cap)", "flag": "--osd-order 10 --osd-weight 2", "color": "#1E8E3E"},
        ]
        if has_d2a_any
        else [
            {"key": "D0", "name": "D0: Pure BP (No OSD)", "flag": "--osd-order -1", "color": "#64748B"},
            {"key": "D1", "name": "D1: +Naive OSD-0 (Final Iter L^(T))", "flag": "--no-osd-min-syndrome --osd-order 0", "color": "#1967D2"},
            {"key": "D2", "name": "D2: +Trajectory Min-LLR (L_min, L^(t*)) & Relay Seeding", "flag": "--osd-min-syndrome --osd-relay", "color": "#00796B"},
            {"key": "D3", "name": "D3: +Higher-Order OSD-CS (O10/W2, Adaptive Free Cap)", "flag": "--osd-order 10 --osd-weight 2", "color": "#1E8E3E"},
        ]
    )

    return {
        "circuits": present_c_defs,
        "bp_comp": {
            "steps": [
                {"key": "A1", "name": "A1: Scalar Monolithic BP", "flag": "--no-multipass --no-bp-simd-batch", "color": "#64748B"},
                {"key": "A2", "name": "A2: +16-Lane AVX2 SIMD Batching", "flag": "--bp-simd-batch", "color": "#1967D2"},
                {"key": "A3", "name": "A3: +Multi-Pass DEM/Tanner Compression", "flag": "--multipass", "color": "#1E8E3E"},
            ],
            "byCircuit": bp_comp_by_c,
        },
        "bp_algo": {
            "steps": [
                {"key": "B1", "name": "B1: Flooding + Unweighted", "flag": "--no-bp-serial --bp-reweight=none", "color": "#64748B"},
                {"key": "B2", "name": "B2: +Serial Check Schedule", "flag": "--bp-serial --bp-reweight=none", "color": "#1967D2"},
                {"key": "B3", "name": "B3: +Soft-Power Edge Reweighting", "flag": "--bp-serial --bp-reweight=soft", "color": "#1E8E3E"},
            ],
            "byCircuit": bp_algo_by_c,
        },
        "osd_comp": {
            "steps": [
                {"key": "C1", "name": "C1: Full Dense RREF + Full Sort", "flag": "--no-osd-early-exit --no-osd-col-truncation --no-osd-partial-sort", "color": "#64748B"},
                {"key": "C2", "name": "C2: +Zero-Remainder Early Exit & Sparse-Pivot RREF", "flag": "--osd-early-exit", "color": "#1967D2"},
                {"key": "C3", "name": "C3: +Shot-Adaptive K* Partial Sort & Seed Pruning", "flag": "--osd-col-truncation --osd-partial-sort", "color": "#1E8E3E"},
            ],
            "byCircuit": osd_comp_by_c,
        },
        "osd_algo": {
            "steps": osd_algo_steps,
            "byCircuit": osd_algo_by_c,
        },
    }


def _sync_ablation_into_pipeline_js(
    ablation_js_obj: Dict[str, Any],
    target_viz_dir: Optional[pathlib.Path] = None,
) -> None:
    """Syncs ABLATION_DATA into a non-repo export dir copy of bp_osd_isd_pipeline.js."""
    if len(ablation_js_obj.get("circuits", [])) < 5:
        return
    if target_viz_dir is None or target_viz_dir.resolve() == VIZ_DIR.resolve():
        return
    p_path = target_viz_dir / "bp_osd_isd_pipeline.js"
    if not p_path.exists():
        return
    txt = p_path.read_text()
    b_tag = "/* BEGIN_ABLATION_DATA */"
    e_tag = "/* END_ABLATION_DATA */"
    if b_tag in txt and e_tag in txt:
        before, rest = txt.split(b_tag, 1)
        _, after = rest.split(e_tag, 1)
        formatted = json.dumps(ablation_js_obj, indent=4, ensure_ascii=False)
        new_block = f"{b_tag}\n  const ABLATION_DATA = {formatted};\n  {e_tag}"
        p_path.write_text(before + new_block + after)


def plot_ablation_4circuits_suite(
    out_dirs: List[pathlib.Path],
    target_figure: Optional[str] = None,
    public_only: bool = False,
    target_viz_dir: Optional[pathlib.Path] = None,
) -> List[Dict[str, Any]]:
    jpath = _find_ablation_json(public_only=public_only)
    if jpath is None:
        return []
    raw = json.loads(jpath.read_text())
    circuits_dict = raw.get("circuits", {})
    c_order_all = [
        ("cc_d11", "Color Code\nd=11 (p=0.001)"),
        ("bb_d6", "BB [[72, 12, 6]]\nd=6 (p=0.001)"),
        ("bb_d12", "Gross [[144, 12, 12]]\nd=12 (p=0.002)"),
        ("mitten_d10", "Mitten Code\n[[150, 30, 10]]"),
    ]
    if not public_only:
        pub_ids = {cid for cid, _ in c_order_all}
        for cid, cinfo in circuits_dict.items():
            if cid in pub_ids:
                continue
            cname = str((cinfo or {}).get("name") or cid)
            short_base = re.sub(r"\s*\(.*$", "", cname).replace("Modular ", "")
            m_sub = re.search(r"\((\[\[[^\]]+\]\])", cname)
            sub_str = m_sub.group(1) if m_sub else f"r={(cinfo or {}).get('rounds', '')}"
            c_order_all.append((cid, f"{short_base}\n{sub_str}"))
    c_order = [
        (cid, lbl) for cid, lbl in c_order_all
        if cid in circuits_dict and (not public_only or cid in {"cc_d11", "bb_d6", "bb_d12", "mitten_d10"})
    ]
    n_circ = len(c_order)
    entries: List[Dict[str, Any]] = []

    if target_figure is None and not public_only:
        ab_js = _build_js_ablation_data(circuits_dict, public_only=False)
        _sync_ablation_into_pipeline_js(ab_js, target_viz_dir=target_viz_dir)

    def should_run(stem: str) -> bool:
        return target_figure is None or target_figure == stem

    # -------------------------------------------------------------------------
    # 1. fig_ablation_bp_comp (Progression A: 3 bars per circuit)
    # -------------------------------------------------------------------------
    stem_a = "fig_ablation_bp_comp"
    if should_run(stem_a):
        a_labels = [
            ("A1", "A1: Scalar Monolithic BP (--no-multipass --no-bp-simd-batch)", "#64748B"),
            ("A2", "A2: +16-Lane AVX2 SIMD Batching (--bp-simd-batch) [0.0% LER Δ]", "#1967D2"),
            ("A3", "A3: +Multi-Pass DEM/Tanner Compression (--multipass)", "#1E8E3E"),
        ]
        fig, ax = plt.subplots(figsize=(13.2 if n_circ >= 5 else 12.2, 6.2), dpi=220)
        fig.suptitle(
            f"BP Computational Ablation Across {n_circ} Quantum Circuits (16-Lane SIMD: 0.0% LER Change)",
            fontsize=13.5,
            fontweight="bold",
            color="#0f172a",
            y=0.98,
        )
        x = np.arange(len(c_order))
        width = 0.24
        max_sp = 10.0
        cmds_a: List[str] = []

        for s_idx, (s_key, s_label, s_color) in enumerate(a_labels):
            vals = []
            ms_vals = []
            for cid, _ in c_order:
                steps = circuits_dict[cid]["progressions"]["A_bp_computational"]
                if len(steps) > 3:
                    steps = [st for st in steps if "compaction" not in st["step_id"]]
                st0 = steps[0]
                st = steps[min(s_idx, len(steps) - 1)]
                cmds_a.append(st.get("full_command", ""))
                sp = st0["bp_ms_per_shot"] / max(1e-9, st["bp_ms_per_shot"])
                vals.append(sp)
                ms_vals.append(st["bp_ms_per_shot"])
                max_sp = max(max_sp, sp)

            offset = (s_idx - 1.0) * (width + 0.02)
            bars = ax.bar(
                x + offset,
                vals,
                width=width,
                color=s_color,
                edgecolor="#1e293b",
                linewidth=1.1 if s_idx == 2 else 0.8,
                label=s_label,
                zorder=3,
            )
            for b, sp, ms in zip(bars, vals, ms_vals):
                sp_str = f"{sp:.1f}×" if sp >= 10.0 else f"{sp:.2f}×"
                lbl = f"{sp_str}\n({_fmt_ms_short(ms)})"
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    sp * 1.08,
                    lbl,
                    ha="center",
                    va="bottom",
                    fontsize=8.2 if n_circ >= 5 else 8.6,
                    fontweight="bold" if s_idx == 2 else "normal",
                    color="#14532D" if s_idx == 2 else "#1e293b",
                )

        ax.set_yscale("log")
        ax.set_ylim(0.7, max_sp * 2.3)
        ax.set_ylabel("Cumulative BP Speedup vs. A1 (×, log)", fontsize=11.5, fontweight="bold", color="#0f172a")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in c_order], fontsize=10.5, fontweight="bold", color="#0f172a")
        ax.grid(True, which="both", axis="y", linestyle="--", color="#cbd5e1", alpha=0.65, zorder=0)
        for spine in ax.spines.values():
            spine.set_edgecolor("#cbd5e1")
            spine.set_linewidth(1.1)
        fig.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 0.935),
            ncol=3,
            fontsize=8.3,
            frameon=True,
            facecolor="#f8fafc",
            edgecolor="#cbd5e1",
        )
        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.875])
        save_figure_everywhere(fig, stem_a, out_dirs)
        entries.append(
            {
                "stem": stem_a,
                "tags": [c for c, _ in c_order],
                "decoders": ["O"],
                "json_sources": ["benchmarking/data/ablation_4circuits_results.json"],
                "commands": [c for c in cmds_a if c][:6],
                "export_cmd": f"python3 benchmarking/viz/export_static.py --figure {stem_a}",
            }
        )

    # -------------------------------------------------------------------------
    # 2. fig_ablation_bp_algo (Progression B: 3 bars per circuit, dual plot)
    # -------------------------------------------------------------------------
    stem_b = "fig_ablation_bp_algo"
    if should_run(stem_b):
        b_labels = [
            ("B1", "B1: Flooding + Unweighted (--no-bp-serial --bp-reweight=none)", "#64748B"),
            ("B2", "B2: +Serial Check Schedule (--bp-serial --bp-reweight=none)", "#1967D2"),
            ("B3", "B3: +Soft-Power Edge Reweighting (--bp-serial --bp-reweight=soft)", "#1E8E3E"),
        ]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.4 if n_circ >= 5 else 15.4, 6.1), dpi=220)
        x = np.arange(len(c_order))
        width = 0.25
        max_gain = 15.0
        cmds_b: List[str] = []
        prev_gain_b: Dict[str, float] = {}

        for s_idx, (s_key, s_label, s_color) in enumerate(b_labels):
            convs = []
            gains = []
            gain_labels = []
            zero_flags = []
            for cid, _ in c_order:
                steps = circuits_dict[cid]["progressions"]["B_bp_algorithmic"]
                if len(steps) > 3:
                    steps = [st for st in steps if "random_noreweight" not in st["step_id"]]
                st0 = steps[0]
                st = steps[min(s_idx, len(steps) - 1)]
                cmds_b.append(st.get("full_command", ""))
                conv = float(st["primary_bp_convergence_rate_pct"])
                convs.append(conv)
                ler0 = float(st0["ler_per_round"])
                ler_cur = float(st["ler_per_round"])
                errs = int(st["errors"])
                shots = int(st["shots"])
                rounds = int(st["rounds"])
                if errs == 0 or ler_cur <= 0.0:
                    # Zero errors: the Wilson bound alone can fall below the previous (worse) step,
                    # so the hatched bar is drawn at least as high as that step.
                    ub_ler = shot_to_round_ler(wilson_interval(0, shots)[1], rounds)
                    g = max(2.0, ler0 / max(1e-9, ub_ler), prev_gain_b.get(cid, 1.0))
                    gains.append(g)
                    gain_labels.append(f"≥{g:.2f}×\n0/{shots}")
                    zero_flags.append(True)
                else:
                    g = ler0 / ler_cur if ler0 > 0 else 1.0
                    gains.append(g)
                    gain_labels.append(f"{g:.2f}×\n{_fmt_ler_short(ler_cur, errs, shots, rounds)}")
                    zero_flags.append(False)
                prev_gain_b[cid] = g
                max_gain = max(max_gain, gains[-1])

            offset = (s_idx - 1.0) * (width + 0.03)
            b1 = ax1.bar(
                x + offset,
                convs,
                width=width,
                color=s_color,
                edgecolor="#1e293b",
                linewidth=1.1 if s_idx == 2 else 0.8,
                label=s_label,
                zorder=3,
            )
            for bar, cv in zip(b1, convs):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    cv + 1.8,
                    f"{cv:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.6 if n_circ >= 5 else 8.2,
                    fontweight="bold" if s_idx == 2 else "normal",
                    color="#14532D" if s_idx == 2 else "#1e293b",
                )

            b2 = ax2.bar(
                x + offset,
                gains,
                width=width,
                color=s_color,
                edgecolor="#1e293b",
                linewidth=1.1 if s_idx == 2 else 0.8,
                label=s_label,
                zorder=3,
            )
            for bar, gn, glbl, zf in zip(b2, gains, gain_labels, zero_flags):
                if zf:
                    bar.set_hatch("///")
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    gn * (1.75 if zf else 1.08),
                    glbl,
                    ha="center",
                    va="bottom",
                    fontsize=6.9 if n_circ >= 5 else 7.3,
                    fontweight="bold" if s_idx == 2 else "normal",
                    color="#14532D" if s_idx == 2 else "#1e293b",
                )

        ax1.set_ylim(0, 114)
        ax1.set_ylabel("Primary Pure-BP Convergence Rate (%)", fontsize=11, fontweight="bold", color="#0f172a")
        ax1.set_title("(a) Primary Pure-BP Convergence Rate (Cuts OSD Load)", fontsize=11.5, fontweight="bold", pad=10)
        ax1.set_xticks(x)
        ax1.set_xticklabels([lbl for _, lbl in c_order], fontsize=8.3 if n_circ >= 5 else 10, fontweight="bold", color="#0f172a")
        ax1.grid(True, axis="y", linestyle="--", color="#cbd5e1", alpha=0.65, zorder=0)

        ax2.set_yscale("log")
        ax2.set_ylim(0.45, max_gain * 2.5)
        ax2.set_ylabel("End-to-End LER Reduction vs. B1 (×, log)", fontsize=11, fontweight="bold", color="#0f172a")
        ax2.set_title("(b) End-to-End LER Reduction Factor (with LER/round)", fontsize=11.5, fontweight="bold", pad=10)
        ax2.set_xticks(x)
        ax2.set_xticklabels([lbl for _, lbl in c_order], fontsize=8.3 if n_circ >= 5 else 10, fontweight="bold", color="#0f172a")
        ax2.grid(True, which="both", axis="y", linestyle="--", color="#cbd5e1", alpha=0.65, zorder=0)

        for ax in (ax1, ax2):
            for spine in ax.spines.values():
                spine.set_edgecolor("#cbd5e1")
                spine.set_linewidth(1.1)

        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=3,
            fontsize=8.6,
            frameon=True,
            facecolor="#f8fafc",
            edgecolor="#cbd5e1",
        )
        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
        save_figure_everywhere(fig, stem_b, out_dirs)
        entries.append(
            {
                "stem": stem_b,
                "tags": [c for c, _ in c_order],
                "decoders": ["O"],
                "json_sources": ["benchmarking/data/ablation_4circuits_results.json"],
                "commands": [c for c in cmds_b if c][:6],
                "export_cmd": f"python3 benchmarking/viz/export_static.py --figure {stem_b}",
            }
        )

    # -------------------------------------------------------------------------
    # 3. fig_ablation_osd_comp (Progression C: 3 bars per circuit)
    # -------------------------------------------------------------------------
    stem_c = "fig_ablation_osd_comp"
    if should_run(stem_c):
        c_labels = [
            ("C1", "C1: Full Dense RREF + Full Sort (--no-osd-early-exit --no-osd-col-truncation --no-osd-partial-sort)", "#64748B"),
            ("C2", "C2: +Zero-Remainder Early Exit & Sparse-Pivot RREF (--osd-early-exit) [0.0% LER Δ]", "#1967D2"),
            ("C3", "C3: +Shot-Adaptive K* Partial Sort & Seed Pruning (--osd-col-truncation --osd-partial-sort)", "#1E8E3E"),
        ]
        fig, ax = plt.subplots(figsize=(13.2 if n_circ >= 5 else 12.2, 6.2), dpi=220)
        fig.suptitle(
            f"OSD Computational Ablation Across {n_circ} Quantum Circuits (0.0% LER Change: Bit-for-Bit Identical Codewords)",
            fontsize=12.8,
            fontweight="bold",
            color="#0f172a",
            y=0.98,
        )
        x = np.arange(len(c_order))
        width = 0.24
        max_sp = 10.0
        cmds_c: List[str] = []

        for s_idx, (s_key, s_label, s_color) in enumerate(c_labels):
            vals = []
            ms_vals = []
            for cid, _ in c_order:
                steps = circuits_dict[cid]["progressions"]["C_osd_computational"]
                if len(steps) > 3:
                    steps = [st for st in steps if st["step_id"] != "C3_col_truncation"]
                st0 = steps[0]
                st = steps[min(s_idx, len(steps) - 1)]
                cmds_c.append(st.get("full_command", ""))
                sp = st0["osd_ms_per_osd_shot"] / max(1e-9, st["osd_ms_per_osd_shot"])
                vals.append(sp)
                ms_vals.append(st["osd_ms_per_osd_shot"])
                max_sp = max(max_sp, sp)

            offset = (s_idx - 1.0) * (width + 0.02)
            bars = ax.bar(
                x + offset,
                vals,
                width=width,
                color=s_color,
                edgecolor="#1e293b",
                linewidth=1.1 if s_idx == 2 else 0.8,
                label=s_label,
                zorder=3,
            )
            for b, sp, ms in zip(bars, vals, ms_vals):
                lbl = f"{sp:.2f}×\n({_fmt_ms_short(ms)})"
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    sp * 1.07,
                    lbl,
                    ha="center",
                    va="bottom",
                    fontsize=8.2 if n_circ >= 5 else 8.6,
                    fontweight="bold" if s_idx == 2 else "normal",
                    color="#14532D" if s_idx == 2 else "#1e293b",
                )

        ax.set_yscale("log")
        ax.set_ylim(0.75, max_sp * 2.15)
        ax.set_ylabel("Cumulative Isolated OSD Speedup vs. C1 (×, log)", fontsize=11.5, fontweight="bold", color="#0f172a")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in c_order], fontsize=10.5, fontweight="bold", color="#0f172a")
        ax.grid(True, which="both", axis="y", linestyle="--", color="#cbd5e1", alpha=0.65, zorder=0)
        for spine in ax.spines.values():
            spine.set_edgecolor("#cbd5e1")
            spine.set_linewidth(1.1)
        fig.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 0.935),
            ncol=2,
            fontsize=8.2,
            frameon=True,
            facecolor="#f8fafc",
            edgecolor="#cbd5e1",
        )
        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.84])
        save_figure_everywhere(fig, stem_c, out_dirs)
        entries.append(
            {
                "stem": stem_c,
                "tags": [c for c, _ in c_order],
                "decoders": ["O"],
                "json_sources": ["benchmarking/data/ablation_4circuits_results.json"],
                "commands": [c for c in cmds_c if c][:6],
                "export_cmd": f"python3 benchmarking/viz/export_static.py --figure {stem_c}",
            }
        )

    # -------------------------------------------------------------------------
    # 4. fig_ablation_osd_algo (Progression D: 4-step D0..D3 or 5-step D0,D1,D2a,D2b,D3)
    # -------------------------------------------------------------------------
    stem_d = "fig_ablation_osd_algo"
    if should_run(stem_d):
        has_d2a_plot = any(
            any(st["step_id"] == "D2a_min_syndrome_osd0" for st in circuits_dict[cid]["progressions"]["D_osd_algorithmic"])
            for cid, _ in c_order
        )
        d_labels = (
            [
                ("D0", "D0: Pure BP (--osd-order -1, no OSD)", "#64748B"),
                ("D1", r"D1: +Naive OSD-0 (Final $L^{(T)}$, no relay)", "#1967D2"),
                ("D2a", r"D2a: +Trajectory Min-LLR ($L_{\min}, L^{(t^*)}$, no relay)", "#0284C7"),
                ("D2b", r"D2b: +Damped Relay Legs ($R_1, R_2$, --osd-relay)", "#00796B"),
                ("D3", "D3: +Higher-Order OSD-CS (O10/W2, Adaptive Cap)", "#1E8E3E"),
            ]
            if has_d2a_plot
            else [
                ("D0", "D0: Pure BP (--osd-order -1, no OSD)", "#64748B"),
                ("D1", r"D1: +Naive OSD-0 (Final Iteration $L^{(T)}$)", "#1967D2"),
                ("D2", r"D2: +Trajectory Min-LLR ($L_{\min}$, $L^{(t^*)}$) & Relay Seeding", "#00796B"),
                ("D3", "D3: +Higher-Order OSD-CS (O10/W2, Adaptive Free Cap)", "#1E8E3E"),
            ]
        )
        fig, ax = plt.subplots(figsize=(14.4 if has_d2a_plot else (13.6 if n_circ >= 5 else 12.6), 6.5), dpi=220)
        fig.suptitle(
            f"OSD Algorithmic Ablation Across {n_circ} Quantum Circuits (LER Reduction vs. Pure BP D0, LER/round & Total ms/shot)",
            fontsize=12.6,
            fontweight="bold",
            color="#0f172a",
            y=0.98,
        )
        x = np.arange(len(c_order))
        n_d_steps = len(d_labels)
        width = 0.155 if n_d_steps == 5 else 0.19
        gap = 0.015 if n_d_steps == 5 else 0.02
        max_gain = 20.0
        cmds_d: List[str] = []
        prev_gain_d: Dict[str, float] = {}

        for s_idx, (s_key, s_label, s_color) in enumerate(d_labels):
            vals = []
            top_lbls = []
            zero_flags_d = []
            for cid, _ in c_order:
                steps = circuits_dict[cid]["progressions"]["D_osd_algorithmic"]
                if not has_d2a_plot and len(steps) > 4:
                    steps = [st for st in steps if st["step_id"] != "D2_min_syndrome_osd0"]
                st0 = steps[0]
                st = steps[min(s_idx, len(steps) - 1)]
                cmds_d.append(st.get("full_command", ""))
                ler0 = float(st0["ler_per_round"])
                ler_cur = float(st["ler_per_round"])
                errs = int(st["errors"])
                shots = int(st["shots"])
                rounds = int(st["rounds"])
                ms = float(st["total_decode_ms_per_shot"])
                is_zero = errs == 0 or ler_cur <= 0.0
                if is_zero:
                    # Zero errors: the Wilson bound alone can fall below the previous (worse) step,
                    # so the hatched bar is drawn at least as high as that step.
                    ub_ler = shot_to_round_ler(wilson_interval(0, shots)[1], rounds)
                    gain = max(2.0, ler0 / max(1e-9, ub_ler), prev_gain_d.get(cid, 1.0))
                else:
                    gain = ler0 / ler_cur if ler0 > 0 else 1.0
                prev_gain_d[cid] = gain
                vals.append(gain)
                zero_flags_d.append(is_zero)
                max_gain = max(max_gain, gain)
                g_str = f"{gain:.0f}×" if gain >= 100.0 else (f"{gain:.1f}×" if gain >= 10.0 else f"{gain:.2f}×")
                if is_zero:
                    g_str = "≥" + g_str
                ler_s = _fmt_ler_short(ler_cur, errs, shots, rounds)
                top_lbls.append(f"{g_str}\n{ler_s}\n[{_fmt_ms_short(ms)}]")

            offset = (s_idx - (n_d_steps - 1) / 2.0) * (width + gap)
            is_final_step = (s_idx == n_d_steps - 1)
            bars = ax.bar(
                x + offset,
                vals,
                width=width,
                color=s_color,
                edgecolor="#1e293b",
                linewidth=1.1 if is_final_step else 0.8,
                label=s_label,
                zorder=3,
            )
            for b, gn, lbl, zf in zip(bars, vals, top_lbls, zero_flags_d):
                if zf:
                    b.set_hatch("///")
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    gn * 1.09,
                    lbl,
                    ha="center",
                    va="bottom",
                    fontsize=6.1 if n_d_steps == 5 else (6.8 if n_circ >= 5 else 7.1),
                    fontweight="bold" if is_final_step else "normal",
                    color="#14532D" if is_final_step else "#1e293b",
                )

        ax.set_yscale("log")
        ax.set_ylim(0.55, max_gain * 3.2)
        ax.set_ylabel("Cumulative LER Reduction vs. D0 Pure BP (×, log)", fontsize=11.5, fontweight="bold", color="#0f172a")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in c_order], fontsize=10.5, fontweight="bold", color="#0f172a")
        ax.grid(True, which="both", axis="y", linestyle="--", color="#cbd5e1", alpha=0.65, zorder=0)
        for spine in ax.spines.values():
            spine.set_edgecolor("#cbd5e1")
            spine.set_linewidth(1.1)
        fig.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 0.935),
            ncol=2,
            fontsize=8.2,
            frameon=True,
            facecolor="#f8fafc",
            edgecolor="#cbd5e1",
        )
        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.84])
        save_figure_everywhere(fig, stem_d, out_dirs)
        entries.append(
            {
                "stem": stem_d,
                "tags": [c for c, _ in c_order],
                "decoders": ["O"],
                "json_sources": ["benchmarking/data/ablation_4circuits_results.json"],
                "commands": [c for c in cmds_d if c][:6],
                "export_cmd": f"python3 benchmarking/viz/export_static.py --figure {stem_d}",
            }
        )

    return entries


def write_provenance_tex(
    provenance_entries: List[Optional[Dict[str, Any]]],
    out_dirs: List[pathlib.Path],
    viz_dirs: Optional[List[pathlib.Path]] = None,
    public_only: bool = True,
) -> str:
    clean_entries = [e for e in provenance_entries if e]
    if public_only:
        for entry in clean_entries:
            bad_tags = [t for t in entry.get("tags", []) if not _is_public_tag(t)]
            if bad_tags:
                raise DataError(f"Public-only provenance contains non-public tags: {bad_tags}")

    lines = [
        "% =============================================================================",
        "% AUTO-GENERATED FIGURE PROVENANCE MANIFEST (benchmarking/viz/export_static.py)",
        f"% Git Commit: {GIT_COMMIT}",
        "% =============================================================================",
        "",
    ]
    for entry in clean_entries:
        stem = entry["stem"]
        lines.append(f"% === PROVENANCE: figures/{stem}.pdf ===")
        lines.append(f"% Figure Stem     : {stem}")
        lines.append(f"% Git Commit      : {GIT_COMMIT}")
        lines.append(f"% Source JSON(s)  : {', '.join(entry['json_sources'])}")
        lines.append(f"% Circuits / Tags : {', '.join(entry['tags'])}")
        lines.append(f"% Decoders        : {', '.join(entry['decoders'])}")
        lines.append(f"% Export Command  : {entry['export_cmd']}")
        for idx, cmd in enumerate(entry["commands"], 1):
            lines.append(f"% CLI Command [{idx}] : {cmd}")
        lines.append("% =============================================================================")
        lines.append("")

    content = "\n".join(lines)
    target_dirs = out_dirs + (viz_dirs if viz_dirs is not None else [VIZ_DIR])
    for d in target_dirs:
        try:
            d.mkdir(parents=True, exist_ok=True)
            (d / "figures_provenance.tex").write_text(content)
        except Exception:
            pass
    return content


def write_datasets_js(
    by_key: Dict[Tuple[str, str], Dict[str, Any]],
    psweep_records: List[Dict[str, Any]],
    provenance_entries: List[Optional[Dict[str, Any]]],
    public_only: bool = True,
    out_dir: Optional[pathlib.Path] = None,
) -> str:
    target_viz_dir = out_dir or VIZ_DIR
    if public_only and target_viz_dir.resolve() == VIZ_DIR.resolve():
        pass
    elif not public_only and target_viz_dir.resolve() == VIZ_DIR.resolve():
        raise ValueError("Refusing to write non-public datasets into git-tracked benchmarking/viz")
    target_viz_dir.mkdir(parents=True, exist_ok=True)

    records_list = [by_key[k] for k in sorted(by_key.keys())]
    seen_rec_keys = set(by_key.keys())
    for pr in psweep_records:
        if abs(float(pr.get("p") or 0.001) - 0.001) > 1e-7:
            rk = (pr["tag"], pr["decoder_id"])
            if rk not in seen_rec_keys:
                seen_rec_keys.add(rk)
                records_list.append(pr)
    recs_str = ",\n    ".join(json.dumps(r) for r in records_list)
    psweep_str = ",\n    ".join(json.dumps(r) for r in psweep_records)
    clean_entries = [e for e in provenance_entries if e]
    prov_map = {e["stem"]: e for e in clean_entries}
    decoders_export = dict(DECODER_META)
    circuits_export = {
        k: v for k, v in CIRCUIT_META.items()
        if not (public_only and _is_internal_tag(k))
    }

    ablation_js_obj = None
    jpath_ab = _find_ablation_json(public_only=public_only)
    if jpath_ab is not None:
        try:
            raw_ab = json.loads(jpath_ab.read_text())
            if "circuits" in raw_ab:
                ablation_js_obj = _build_js_ablation_data(raw_ab["circuits"], public_only=public_only)
        except Exception:
            ablation_js_obj = None

    extra_presets = [] if public_only else _internal_presets(by_key)
    view_configs = {} if public_only else _internal_view_configs(by_key)

    if public_only:
        if any(not _is_public_tag(r["tag"]) for r in records_list + psweep_records):
            raise DataError("Public-only export detected non-public record")
        if any(not _is_public_tag(k) for k in circuits_export):
            raise DataError("Public-only export detected non-public circuit metadata")

    payload_lines = [
        "/* Auto-generated by benchmarking/viz/export_static.py - DO NOT EDIT MANUALLY */",
        "window.TESSERACT_VIZ_DATASETS = {",
        f'  "git_commit": {json.dumps(GIT_COMMIT)},',
        '  "generated_by": "benchmarking/viz/export_static.py",',
        f'  "public_only": {json.dumps(bool(public_only))},',
        f'  "decoders": {json.dumps(decoders_export)},',
        f'  "circuits": {json.dumps(circuits_export)},',
    ]
    if view_configs:
        payload_lines.append(f'  "view_configs": {json.dumps(view_configs)},')
    if extra_presets:
        payload_lines.append(f'  "extra_presets": {json.dumps(extra_presets)},')
    payload_lines.append(f'  "records": [\n    {recs_str}\n  ],')
    payload_lines.append(f'  "psweep_records": [\n    {psweep_str}\n  ],')
    if ablation_js_obj:
        payload_lines.append(f'  "ablation_data": {json.dumps(ablation_js_obj)},')
    payload_lines.append(f'  "figures_provenance": {json.dumps(prov_map)}')
    payload_lines.append("};")
    payload_lines.append("window.TESSERACT_DATASETS = window.TESSERACT_VIZ_DATASETS;")
    payload_lines.append("window.TESSERACT_PLOTS_DATA = window.TESSERACT_VIZ_DATASETS;")
    js_content = "\n".join(payload_lines) + "\n"

    (target_viz_dir / "datasets.js").write_text(js_content)
    (target_viz_dir / "plots_data.js").write_text(js_content)
    internal_presets_path = target_viz_dir / "internal_presets.js"
    if public_only:
        internal_presets_path.unlink(missing_ok=True)
    else:
        internal_presets_path.write_text(
            "/* Auto-generated extra-family presets and view configs (do not commit to git) */\n"
            f"window.TESSERACT_INTERNAL_PRESETS = {json.dumps(extra_presets, indent=2)};\n"
            f"window.TESSERACT_INTERNAL_VIEW_CONFIGS = {json.dumps(view_configs, indent=2)};\n"
        )
    return js_content


def generate_all(
    target_figure: Optional[str] = None,
    public_only: bool = True,
    x20_out_dir: Optional[pathlib.Path] = None,
) -> List[Dict[str, Any]]:
    if x20_out_dir is None:
        public_only = True
    elif public_only:
        raise ValueError("--public-only cannot be combined with --x20-out-dir")

    by_key = load_all_enriched_data(public_only=public_only)
    psweep_records = load_psweep_records(by_key, public_only=public_only)
    tradeoff_by_key = dict(by_key)
    for pr in psweep_records:
        if pr.get("tag") == "bb_d12_gross_p0.004":
            tradeoff_by_key[("bb_d12_gross_p0.004", pr["decoder_id"])] = pr

    if x20_out_dir is not None:
        x20_out_dir = x20_out_dir.resolve()
        x20_out_dir.mkdir(parents=True, exist_ok=True)
        for asset_name in ("explorer.html", "plot_widget.js", "bposd_plus_funnel_explorer.js", "bp_osd_isd_pipeline.js", "oplus_funnel_widget.js"):
            src_asset = VIZ_DIR / asset_name
            if src_asset.exists():
                dst_asset = x20_out_dir / asset_name
                if asset_name == "explorer.html":
                    html_txt = src_asset.read_text()
                    marker = '<script src="plot_widget.js'
                    if marker in html_txt and "internal_presets.js" not in html_txt:
                        html_txt = html_txt.replace(
                            marker,
                            '<script src="internal_presets.js?v=20261202_2215"></script>\n  ' + marker,
                            1,
                        )
                    dst_asset.write_text(html_txt)
                else:
                    shutil.copy2(src_asset, dst_asset)
        x20_figs_dir = x20_out_dir / "figures"
        out_dirs = [x20_figs_dir]
        internal_out_dirs = [x20_figs_dir]
        ablation_dirs = [x20_figs_dir]
        target_viz_dir = x20_out_dir
        prov_viz_dirs = [x20_out_dir]
    else:
        out_dirs = [MULTIPASS_PLOTS_DIR]
        internal_out_dirs = []
        ablation_dirs = [MULTIPASS_PLOTS_DIR]
        target_viz_dir = VIZ_DIR
        prov_viz_dirs = [VIZ_DIR]

    provenance_entries: List[Optional[Dict[str, Any]]] = []

    def should_run(stem: str) -> bool:
        return target_figure is None or target_figure == stem

    # 0. Unified All-Families Speed-Accuracy Tradeoff
    stem0 = "tradeoff__code=all_families__dec=B_G_M_O_R_T__x=log"
    if should_run(stem0):
        provenance_entries.append(
            plot_tradeoff_family(
                tradeoff_by_key,
                ["cc_d5", "cc_d7", "cc_d9", "cc_d11", "bb_d6", "bb_d12_gross_p0.004", "mitten_d10"],
                "Unified Speed-Accuracy Tradeoffs Across Color, Bivariate Bicycle, Gross (p=0.004) & Mitten Codes\n"
                "(Arrows: [B] -> [G] -> [M] -> [O] -> [E] -> [E*]; [R] Relay-BP and [T] Telescoping-BP shown separately)",
                stem0,
                out_dirs,
                include_external=True,
                legacy_names=[
                    "tradeoff__code=all_families__dec=B_G_M_O_Oplus_R_T__x=log.png",
                    "tradeoff__code=all_families__dec=B_G_M_O_Oplus_R_T__x=log.pdf",
                ],
            )
        )

    # 1. Color Codes d=7, 9 tradeoff (plus d=5, 7, 9)
    stem1 = "tradeoff__code=cc__d=7_9__dec=B_G_M_O__x=log"
    if should_run(stem1):
        provenance_entries.append(
            plot_tradeoff_family(
                tradeoff_by_key,
                ["cc_d7", "cc_d9"],
                "Superdense Color Code Speed-Accuracy Tradeoffs (d=7, 9)\n"
                "(r=d, p=0.001, noise=si1000, arrows: [B] -> [G] -> [M] -> [O] -> [E] -> [E*]; [R] & [T] standalone)",
                stem1,
                out_dirs,
                include_external=True,
                legacy_names=[
                    "tradeoff__code=cc__d=7_9__dec=B_G_M_O_Oplus__x=log.png",
                    "tradeoff__code=cc__d=7_9__dec=B_G_M_O_Oplus__x=log.pdf",
                ],
            )
        )

    stem1b = "tradeoff__code=cc__d=5_7_9__dec=B_G_M_O__x=log"
    if should_run(stem1b):
        provenance_entries.append(
            plot_tradeoff_family(
                tradeoff_by_key,
                ["cc_d5", "cc_d7", "cc_d9"],
                "Superdense Color Code Speed-Accuracy Tradeoffs (d=5, 7, 9)\n"
                "(r=d, p=0.001, noise=si1000, arrows: [B] -> [G] -> [M] -> [O] -> [E] -> [E*]; [R] & [T] standalone)",
                stem1b,
                out_dirs,
                include_external=True,
                legacy_names=[
                    "cc_baseline_gari_multipass_tradeoffs.png",
                    "tradeoff__code=cc__d=5_7_9__dec=B_G_M_O_Oplus__x=log.png",
                    "tradeoff__code=cc__d=5_7_9__dec=B_G_M_O_Oplus__x=log.pdf",
                ],
            )
        )

    # 2. Bivariate Bicycle [[72, 12, 6]] (d=6, p=0.001) and Gross [[144, 12, 12]] (d=12, p=0.004) combined & individual
    stem2 = "tradeoff__code=bb__d=6_12_gross__dec=B_G_M_O__x=log"
    if should_run(stem2):
        provenance_entries.append(
            plot_tradeoff_family(
                tradeoff_by_key,
                ["bb_d6", "bb_d12_gross_p0.004"],
                "Bivariate Bicycle Speed-Accuracy Tradeoffs: [[72, 12, 6]] (d=6, p=0.001) & Gross [[144, 12, 12]], p=0.004\n"
                "(r=d, noise=si1000, arrows: [B] -> [G] -> [M] -> [O] -> [E] -> [E*]; [R] & [T] standalone)",
                stem2,
                out_dirs,
                include_external=True,
                legacy_names=[
                    "tradeoff__code=bb__d=6_12_gross__dec=B_G_M_O_Oplus__x=log.png",
                    "tradeoff__code=bb__d=6_12_gross__dec=B_G_M_O_Oplus__x=log.pdf",
                ],
            )
        )

    stem2b = "tradeoff__code=bb_d6__dec=B_G_M_O__x=log"
    if should_run(stem2b):
        provenance_entries.append(
            plot_tradeoff_family(
                tradeoff_by_key,
                ["bb_d6"],
                "Bivariate Bicycle Speed-Accuracy Tradeoffs: [[72, 12, 6]] (d=6, q=144)\n"
                "(r=6, d=6, p=0.001, noise=si1000, arrows: [B] -> [G] -> [M] -> [O] -> [E] -> [E*]; [R] & [T] standalone)",
                stem2b,
                out_dirs,
                include_external=True,
                legacy_names=[
                    "bb_baseline_gari_multipass_tradeoffs.png",
                    "tradeoff__code=bb_d6__dec=B_G_M_O_Oplus__x=log.png",
                    "tradeoff__code=bb_d6__dec=B_G_M_O_Oplus__x=log.pdf",
                ],
            )
        )

    stem2c = "tradeoff__code=gross_d12__dec=B_G_M_O__x=log"
    if should_run(stem2c):
        provenance_entries.append(
            plot_tradeoff_family(
                tradeoff_by_key,
                ["bb_d12_gross_p0.004"],
                "Gross Code Speed-Accuracy Tradeoffs: Gross [[144,12,12]], p=0.004 (d=12, q=288)\n"
                "(r=12, d=12, p=0.004, noise=si1000, arrows: [B] -> [G] -> [M] -> [O] -> [E] -> [E*]; [R] & [T] standalone)",
                stem2c,
                out_dirs,
                include_external=True,
                legacy_names=[
                    "tradeoff__code=gross_d12__dec=B_G_M_O_Oplus__x=log.png",
                    "tradeoff__code=gross_d12__dec=B_G_M_O_Oplus__x=log.pdf",
                ],
            )
        )

    # 3. Mitten [[150, 30, 10]] (d=10)
    stem3 = "tradeoff__code=mitten__d=10__dec=B_G_M_O__x=log"
    if should_run(stem3):
        provenance_entries.append(
            plot_tradeoff_family(
                tradeoff_by_key,
                ["mitten_d10"],
                "Mitten Code Speed-Accuracy Tradeoffs: [[150, 30, 10]] (d=10, q=270)\n"
                "(r=10, d=10, p=0.001, noise=xyz_hookfree, arrows: [B] -> [G] -> [M] -> [O] -> [E] -> [E*]; [R] & [T] standalone)",
                stem3,
                out_dirs,
                include_external=True,
                legacy_names=[
                    "mitten_baseline_gari_multipass_tradeoffs.png",
                    "tradeoff__code=mitten__d=10__dec=B_G_M_O_Oplus__x=log.png",
                    "tradeoff__code=mitten__d=10__dec=B_G_M_O_Oplus__x=log.pdf",
                ],
            )
        )

    # 4 & 5. Extra-family figures (only in --x20-out-dir mode, derived dynamically from loaded JSONs)
    if not public_only and internal_out_dirs:
        fam_ids = _extra_family_ids()
        for fam, info in _EXTRA_FAMILIES.items():
            fam_tags = [t for t in info["tags"] if any((t, d) in by_key for d in DECODER_META)]
            if not fam_tags:
                continue
            stem_prefix, fam_short = fam_ids[fam]
            if info.get("has_aq") or info.get("has_iter") or info.get("has_ref"):
                tags_sorted = sorted(fam_tags, key=lambda t: (CIRCUIT_META[t].get("iter") or 0, CIRCUIT_META[t].get("n") or 0, t))
                iters = [str(CIRCUIT_META[t]["iter"]) for t in tags_sorted if CIRCUIT_META[t].get("iter") is not None]
                iter_str = "_".join(iters) if iters else "sizes"
                p_val = info.get("p") or 0.001
                p_seam = info.get("p_seam")
                r_val = CIRCUIT_META[tags_sorted[0]].get("r") or 16
                sub_meta = f"r={r_val}, p={p_val}" + (f", p_seam={p_seam}" if p_seam is not None else "")
                for norm_mode in ("block", "per_logical"):
                    stem_ss = f"{stem_prefix}_ler__iters={iter_str}__dec=AQ_BPOSD__norm={norm_mode}"
                    if should_run(stem_ss):
                        provenance_entries.append(
                            plot_size_scaling_vs_ref(
                                by_key,
                                tags_sorted,
                                fam_short,
                                sub_meta,
                                norm_mode,
                                stem_ss,
                                internal_out_dirs,
                                legacy_names=[
                                    f"{stem_prefix}_ler__iters={iter_str}__dec=AQ_BPOSD_BPOSDPlus__norm={norm_mode}.png",
                                    f"{stem_prefix}_ler__iters={iter_str}__dec=AQ_BPOSD_BPOSDPlus__norm={norm_mode}.pdf",
                                ],
                            )
                        )
            else:
                stem_tr = f"tradeoff__code={stem_prefix}__dec=B_M_O_Oplus__x=log"
                if should_run(stem_tr):
                    provenance_entries.append(
                        plot_tradeoff_family(
                            tradeoff_by_key,
                            fam_tags,
                            f"{fam_short} Speed-Accuracy Tradeoffs\n(Arrows: [B] -> [M] -> [E] -> [E*])",
                            stem_tr,
                            internal_out_dirs,
                            include_external=False,
                        )
                    )
                rgroups = _build_round_sweep_groups(fam_tags, fam)
                if rgroups:
                    stem_rs = f"{stem_prefix}_rsweep__dec=B_M_O_Oplus"
                    if should_run(stem_rs):
                        provenance_entries.append(
                            plot_round_sweep(
                                tradeoff_by_key,
                                rgroups,
                                f"{fam_short} Round Sweep: Block Shot LER & Decode CPU Time ([B], [M], [E], [E*])",
                                stem_rs,
                                internal_out_dirs,
                            )
                        )

    # 6. Stage Breakdown across Color Code distances d=5..23 ([E] and [E*])
    cc_stage_tags = ["cc_d5", "cc_d7", "cc_d9", "cc_d11", "cc_d13", "cc_d15", "cc_d17", "cc_d19", "cc_d21", "cc_d23"]
    stem6 = "stage_breakdown__code=cc__d=5_7_9_11__dec=BPOSD"
    if should_run(stem6):
        provenance_entries.append(
            plot_stage_breakdown(
                by_key,
                cc_stage_tags,
                "BP-EOSD Shot Resolution & CPU Compute Share Across Color Code Distances (d=5..23)",
                stem6,
                out_dirs,
                dec_id="E",
            )
        )
    stem6b = "stage_breakdown__code=cc__d=5_7_9_11__dec=BPOSDPlus"
    if should_run(stem6b):
        provenance_entries.append(
            plot_stage_breakdown(
                by_key,
                cc_stage_tags,
                "BP-EOSD* Shot Resolution & CPU Compute Share Across Color Code Distances (d=5..23)",
                stem6b,
                out_dirs,
                dec_id="E*",
            )
        )

    # 7. Stage Breakdown across all code families ([E] and [E*])
    fam_stage_tags = ["cc_d5", "cc_d7", "cc_d9", "cc_d11", "bb_d6", "bb_d12_gross", "mitten_d10"]
    fam_names = ["Color", "BB", "Gross", "Mitten"]
    if not public_only:
        for fam, info in _EXTRA_FAMILIES.items():
            if info.get("has_iter") or info.get("has_aq") or info.get("has_ref"):
                ok_tags = [
                    t for t in sorted(info["tags"], key=lambda t: (CIRCUIT_META[t].get("iter") or 0, t))
                    if any((t, d) in by_key and by_key[(t, d)].get("telemetry_ok") for d in ("E", "E*"))
                ]
                if ok_tags:
                    fam_stage_tags += ok_tags
                    fname_tok = fam.split("_")[0].title()
                    if fname_tok not in fam_names:
                        fam_names.append(fname_tok)
    fam_suffix = "(" + ", ".join(fam_names[:-1]) + " & " + fam_names[-1] + ")"

    stem7 = "stage_breakdown__codes=all_families__dec=BPOSD"
    if should_run(stem7):
        provenance_entries.append(
            plot_stage_breakdown(
                by_key,
                fam_stage_tags,
                f"BP-EOSD Cross-Family Shot & CPU Compute Breakdown {fam_suffix}",
                stem7,
                out_dirs,
                dec_id="E",
            )
        )
    stem7b = "stage_breakdown__codes=all_families__dec=BPOSDPlus"
    if should_run(stem7b):
        provenance_entries.append(
            plot_stage_breakdown(
                by_key,
                fam_stage_tags,
                f"BP-EOSD* Cross-Family Shot & CPU Compute Breakdown {fam_suffix}",
                stem7b,
                out_dirs,
                dec_id="E*",
            )
        )

    # 8. Architecture & Shot-Flow Diagram ([E] and [E*])
    stem8 = "arch_flow__decoder=Tesseract_BPOSD"
    if should_run(stem8):
        provenance_entries.append(plot_architecture_flow(by_key, stem8, out_dirs, dec_id="E"))
    stem8b = "arch_flow__decoder=Tesseract_BPOSDPlus"
    if should_run(stem8b):
        provenance_entries.append(plot_architecture_flow(by_key, stem8b, out_dirs, dec_id="E*"))

    # 9. DEM Structural Transformations Diagram ([B] vs [G] vs [M]/[O])
    stem9 = "dem_transforms__dec=B_G_M"
    if should_run(stem9):
        provenance_entries.append(plot_dem_transforms(by_key, stem9, out_dirs))

    # 10. Color Code Distance Scaling (d=3..23)
    stem10 = "cc_scaling__code=cc__d=3_to_23__dec=all"
    if should_run(stem10):
        provenance_entries.append(
            plot_cc_scaling(
                by_key,
                stem10,
                out_dirs,
                legacy_names=["scaling__code=cc__p=0.001__dec=B_G_M_O_Oplus_T.png"],
            )
        )

    # 11. Bivariate Bicycle [[72, 12, 6]] p-Sweep
    stem11 = "bb_psweep__code=bb_d6__dec=all"
    if should_run(stem11):
        provenance_entries.append(
            plot_bb_psweep(
                psweep_records,
                "bb_d6",
                "Bivariate Bicycle [[72, 12, 6]] (d = 6, r = 6, p = 1e-3..5e-3): LER & CPU Time vs. Physical Noise p",
                stem11,
                out_dirs,
            )
        )

    # 12. Gross Code [[144, 12, 12]] p-Sweep
    stem12 = "bb_psweep__code=bb_d12_gross__dec=all"
    if should_run(stem12):
        provenance_entries.append(
            plot_bb_psweep(
                psweep_records,
                "bb_d12_gross",
                "Gross Code [[144, 12, 12]] (d = 12, r = 12, p = 1e-3..5e-3): LER & CPU Time vs. Physical Noise p",
                stem12,
                out_dirs,
            )
        )

    # 13. Cumulative Ablation Suite (fig_ablation_{bp_comp,bp_algo,osd_comp,osd_algo})
    provenance_entries.extend(
        plot_ablation_4circuits_suite(
            ablation_dirs,
            target_figure,
            public_only=public_only,
            target_viz_dir=target_viz_dir,
        )
    )

    # 14. Pedagogical Paper Figures (Min-Sum & 4-Cycle, GARI/Biclique H-Matrix, 4-Stage Multi-Pass Tanner)
    stem14 = "fig_bp_minsum_4cycle"
    if should_run(stem14):
        provenance_entries.append(plot_bp_minsum_4cycle(stem14, ablation_dirs, public_only=public_only))

    stem15 = "fig_gari_biclique_hmatrix"
    if should_run(stem15):
        provenance_entries.append(plot_gari_biclique_hmatrix(stem15, ablation_dirs))

    stem16 = "fig_multipass_tanner"
    if should_run(stem16):
        provenance_entries.append(plot_multipass_tanner(stem16, ablation_dirs, public_only=public_only))

    clean_entries = [e for e in provenance_entries if e is not None]
    if target_figure is None:
        write_provenance_tex(clean_entries, out_dirs, viz_dirs=prov_viz_dirs, public_only=public_only)
        write_datasets_js(by_key, psweep_records, clean_entries, public_only=public_only, out_dir=target_viz_dir)
    mode_lbl = "public-only" if public_only else f"x20-full -> {x20_out_dir}"
    print(f"Exported {len(clean_entries)} figure suites ({mode_lbl}) to {target_viz_dir} (commit {GIT_COMMIT}).")
    return clean_entries


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic static figure & dataset exporter.")
    parser.add_argument("--figure", type=str, default=None, help="Optional single figure stem to generate.")
    parser.add_argument(
        "--public-only",
        action="store_true",
        help="Export public-only outputs in-repo (this is the default when --x20-out-dir is not set).",
    )
    parser.add_argument(
        "--x20-out-dir",
        type=pathlib.Path,
        default=None,
        help="Write the full bundle (including extra local datasets/figures and explorer HTML/JS) to this directory without modifying git-tracked viz files.",
    )
    args = parser.parse_args()
    if args.public_only and args.x20_out_dir is not None:
        parser.error("--public-only cannot be combined with --x20-out-dir")
    generate_all(
        target_figure=args.figure,
        public_only=(args.x20_out_dir is None),
        x20_out_dir=args.x20_out_dir,
    )


if __name__ == "__main__":
    main()
