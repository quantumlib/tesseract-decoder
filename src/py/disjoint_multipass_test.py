# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""End-to-end tests for disjoint K-component multi-pass decoding and --split-flags."""

import json
import pathlib
import pickle
import subprocess

import numpy as np
import pytest
import sinter
import stim

import tesseract_decoder
from multi_pass_sinter_decoders import MultiPassSinterDecoder, classify_disjoint_components
from flagged_color_code import (
    classify_flagged_color_detector,
    generate_flagged_color_code_circuit,
)
from heavy_hex_code import (
    classify_heavy_hex_detector,
    generate_heavy_hex_circuit,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "examples" / "flagged_multipass"


def _binary(name: str) -> pathlib.Path:
    for candidate in (REPO_ROOT / "src" / name, REPO_ROOT / "bazel-bin" / "src" / name):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Could not locate {name} binary in runfiles.")


def test_flagged_color_distance_and_python_4class_decoding():
    circuit = generate_flagged_color_code_circuit(distance=3, rounds=3, p=0.001, basis="Z")
    assert circuit.without_noise().detector_error_model().num_detectors == circuit.num_detectors
    errs = circuit.search_for_undetectable_logical_errors(
        dont_explore_detection_event_sets_with_size_above=4,
        dont_explore_edges_with_degree_above=6,
        dont_explore_edges_increasing_symptom_degree=False,
    )
    assert len(errs) == 3

    dem = circuit.detector_error_model()
    cfg = tesseract_decoder.bp.MultiPassBpConfig(split_flags=True)
    dec = tesseract_decoder.bp.MultiPassBpDecoder(dem, cfg)
    assert dec.num_components == 4
    assert len(dec.pass_schedule) == 4

    dets, obs = circuit.compile_detector_sampler(seed=7).sample(shots=256, separate_observables=True)
    preds = dec.decode_batch(dets)
    assert preds.shape == obs.shape
    assert float(np.mean(np.any(preds != obs, axis=1))) < 0.05

    # Verify classify_disjoint_components maps tuple labels cleanly.
    comps, order, flags = classify_disjoint_components(
        dem,
        classify_flagged_color_detector,
        flag_components=[("X", True), ("Z", True)],
    )
    assert len(comps) == dem.num_detectors
    assert order == []
    assert len(flags) == 2


def test_heavy_hex_distance_and_python_3class_decoding():
    circuit = generate_heavy_hex_circuit(distance=3, rounds=3, noise=0.001, basis="Z")
    assert circuit.without_noise().detector_error_model().num_detectors == circuit.num_detectors
    errs = circuit.search_for_undetectable_logical_errors(
        dont_explore_detection_event_sets_with_size_above=4,
        dont_explore_edges_with_degree_above=9999,
        dont_explore_edges_increasing_symptom_degree=False,
    )
    assert len(errs) == 3

    dem = circuit.detector_error_model(
        decompose_errors=False,
        flatten_loops=True,
        allow_gauge_detectors=True,
        approximate_disjoint_errors=True,
    )
    cfg = tesseract_decoder.bp.MultiPassBpConfig(split_flags=True)
    dec = tesseract_decoder.bp.MultiPassBpDecoder(dem, cfg)
    assert dec.num_components == 3
    assert len(dec.pass_schedule) == 3

    dets, obs = circuit.compile_detector_sampler(seed=11).sample(
        shots=256, separate_observables=True
    )
    preds = dec.decode_batch(dets)
    assert preds.shape == obs.shape
    assert float(np.mean(np.any(preds != obs, axis=1))) < 0.05


def test_sinter_collect_multiprocessing_with_split_flags_and_custom_classifier():
    fc_circuit = generate_flagged_color_code_circuit(distance=3, rounds=3, p=0.001, basis="Z")
    hh_circuit = generate_heavy_hex_circuit(distance=3, rounds=3, noise=0.001, basis="Z")

    bp_auto = tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(split_flags=True)
    bp_custom_fc = tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(
        detector_classifier=classify_flagged_color_detector,
        flag_components=[("X", True), ("Z", True)],
    )
    bp_custom_hh = tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(
        detector_classifier=classify_heavy_hex_detector,
        flag_components=["Z_flag"],
    )
    tess_auto = MultiPassSinterDecoder(split_flags=True, det_beam=10, pqlimit=20_000)
    tess_custom_hh = MultiPassSinterDecoder(
        component_classifier=classify_heavy_hex_detector,
        flag_components=["Z_flag"],
        det_beam=10,
        pqlimit=20_000,
    )

    # Verify pickling explicitly before multiprocessing collection.
    for dec in (bp_auto, bp_custom_fc, bp_custom_hh, tess_auto, tess_custom_hh):
        assert pickle.loads(pickle.dumps(dec)) is not None

    tasks = [
        sinter.Task(circuit=fc_circuit, decoder="bp_auto"),
        sinter.Task(circuit=fc_circuit, decoder="bp_custom_fc"),
        sinter.Task(circuit=hh_circuit, decoder="bp_auto"),
        sinter.Task(circuit=hh_circuit, decoder="bp_custom_hh"),
        sinter.Task(circuit=hh_circuit, decoder="tess_auto"),
        sinter.Task(circuit=hh_circuit, decoder="tess_custom_hh"),
    ]
    results = sinter.collect(
        num_workers=2,
        tasks=tasks,
        max_shots=64,
        custom_decoders={
            "bp_auto": bp_auto,
            "bp_custom_fc": bp_custom_fc,
            "bp_custom_hh": bp_custom_hh,
            "tess_auto": tess_auto,
            "tess_custom_hh": tess_custom_hh,
        },
    )
    assert len(results) == len(tasks)
    for r in results:
        assert r.shots == 64
        assert r.discards == 0
        assert r.errors <= 5


@pytest.mark.parametrize("circuit_file", ["flagged_color_d5.stim", "heavy_hex_d5.stim"])
def test_cli_split_flags_on_checked_in_d5_circuits(tmp_path, circuit_file):
    circuit_path = EXAMPLES_DIR / circuit_file
    assert circuit_path.is_file()

    bp_stats = tmp_path / f"{circuit_file}_bp.json"
    subprocess.run(
        [
            str(_binary("bp")),
            "--circuit",
            str(circuit_path),
            "--split-flags",
            "--sample-num-shots",
            "128",
            "--sample-seed",
            "42",
            "--threads",
            "1",
            "--stats-out",
            str(bp_stats),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    st = json.loads(bp_stats.read_text())
    assert st["num_shots"] == 128
    assert st["num_discards"] == 0
    assert st["config"]["multipass"] is True
    assert st["config"]["split_flags"] is True
    assert st["num_errors"] <= 10

    tess_stats = tmp_path / f"{circuit_file}_tess.json"
    subprocess.run(
        [
            str(_binary("tesseract")),
            "--circuit",
            str(circuit_path),
            "--split-flags",
            "--beam",
            "12",
            "--pqlimit",
            "20000",
            "--sample-num-shots",
            "16",
            "--sample-seed",
            "42",
            "--threads",
            "1",
            "--stats-out",
            str(tess_stats),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    tst = json.loads(tess_stats.read_text())
    assert tst["num_shots"] == 16
    assert tst["num_errors"] <= 3


def test_bp_cli_and_sinter_multipass_default_matches_tesseract(tmp_path):
    circuit_path = EXAMPLES_DIR / "heavy_hex_d5.stim"

    default_stats = tmp_path / "bp_default.json"
    subprocess.run(
        [
            str(_binary("bp")),
            "--circuit",
            str(circuit_path),
            "--sample-num-shots",
            "16",
            "--sample-seed",
            "7",
            "--threads",
            "1",
            "--stats-out",
            str(default_stats),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    dst = json.loads(default_stats.read_text())
    assert dst["config"]["multipass"] is False
    assert dst["config"]["split_flags"] is False

    mp_stats = tmp_path / "bp_mp.json"
    subprocess.run(
        [
            str(_binary("bp")),
            "--circuit",
            str(circuit_path),
            "--multipass",
            "--sample-num-shots",
            "16",
            "--sample-seed",
            "7",
            "--threads",
            "1",
            "--stats-out",
            str(mp_stats),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    mst = json.loads(mp_stats.read_text())
    assert mst["config"]["multipass"] is True
    assert mst["config"]["split_flags"] is False

    for bad_flags in (["--split-flags", "--no-multipass"], ["--no-multipass", "--split-flags"]):
        proc = subprocess.run(
            [
                str(_binary("bp")),
                "--circuit",
                str(circuit_path),
                *bad_flags,
                "--sample-num-shots",
                "4",
                "--threads",
                "1",
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0

    default_dec = tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder()
    assert default_dec.use_multipass is False
    assert tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(
        split_flags=True
    ).use_multipass is True
    assert tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(
        detector_classifier=classify_heavy_hex_detector,
        flag_components=["Z_flag"],
    ).use_multipass is True
    with pytest.raises(ValueError):
        tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(
            use_multipass=False, split_flags=True
        )
