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

"""End-to-end tests for disjoint K-component multi-pass decoding and --multipass-decomposition."""

import json
import pathlib
import pickle
import subprocess

import numpy as np
import pytest
import sinter
import stim

import tesseract_decoder
from multi_pass_sinter_decoders import (
    MultiPassSinterDecoder,
    classify_disjoint_components,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "examples" / "flagged_multipass"


def _binary(name: str) -> pathlib.Path:
    for candidate in (REPO_ROOT / "src" / name, REPO_ROOT / "bazel-bin" / "src" / name):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Could not locate {name} binary in runfiles.")


def classify_bell_flagged_coord3(det_id: int, coords: tuple, tag: str) -> str:
    """Picklable custom classifier for Chromobius PR #10 4th-coordinate encoding."""
    del det_id, tag
    code = int(coords[3])
    if code <= 2:
        return "X_stab"
    if code <= 5:
        return "Z_stab"
    if code <= 8:
        return "Z_flag"
    return "X_flag"


@pytest.mark.parametrize("distance", [3, 5])
def test_bell_flagged_color_distance_and_python_4class_decoding(distance):
    circuit = stim.Circuit.from_file(
        str(EXAMPLES_DIR / f"bell_flagged_color_d{distance}.stim")
    )
    assert circuit.count_determined_measurements() == (
        circuit.num_detectors + circuit.num_observables
    )
    errs = circuit.search_for_undetectable_logical_errors(
        dont_explore_detection_event_sets_with_size_above=4,
        dont_explore_edges_with_degree_above=3,
        dont_explore_edges_increasing_symptom_degree=False,
    )
    assert len(errs) == distance

    dem = circuit.detector_error_model()
    for mode in ("basis-and-flag", tesseract_decoder.MultipassDecomposition.BasisAndFlag):
        cfg = tesseract_decoder.bp.MultiPassBpConfig(multipass_decomposition=mode)
        assert (
            cfg.multipass_decomposition
            == tesseract_decoder.MultipassDecomposition.BasisAndFlag
        )
        dec = tesseract_decoder.bp.MultiPassBpDecoder(dem, cfg)
        assert dec.num_components == 4
        assert len(dec.pass_schedule) == 4

        dets, obs = circuit.compile_detector_sampler(seed=7 + distance).sample(
            shots=256, separate_observables=True
        )
        preds = dec.decode_batch(dets)
        assert preds.shape == obs.shape
        assert float(np.mean(np.any(preds != obs, axis=1))) < 0.05

    comps, order, flags = classify_disjoint_components(
        dem,
        classify_bell_flagged_coord3,
        flag_components=["X_flag", "Z_flag"],
    )
    assert len(comps) == dem.num_detectors
    assert order == []
    assert len(flags) == 2


def test_sinter_collect_multiprocessing_with_basis_and_flag_and_custom_classifier():
    d3_circuit = stim.Circuit.from_file(str(EXAMPLES_DIR / "bell_flagged_color_d3.stim"))
    d5_circuit = stim.Circuit.from_file(str(EXAMPLES_DIR / "bell_flagged_color_d5.stim"))

    bp_auto_str = tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(
        multipass_decomposition="basis-and-flag"
    )
    bp_auto_enum = tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(
        multipass_decomposition=tesseract_decoder.MultipassDecomposition.BasisAndFlag
    )
    bp_custom = tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(
        detector_classifier=classify_bell_flagged_coord3,
        flag_components=["X_flag", "Z_flag"],
    )
    tess_auto = MultiPassSinterDecoder(
        multipass_decomposition="basis-and-flag",
        det_beam=10,
        pqlimit=20_000,
    )
    tess_custom = MultiPassSinterDecoder(
        component_classifier=classify_bell_flagged_coord3,
        flag_components=["X_flag", "Z_flag"],
        det_beam=10,
        pqlimit=20_000,
    )

    for dec in (bp_auto_str, bp_auto_enum, bp_custom, tess_auto, tess_custom):
        restored = pickle.loads(pickle.dumps(dec))
        assert restored is not None

    tasks = [
        sinter.Task(circuit=d3_circuit, decoder="bp_auto_str"),
        sinter.Task(circuit=d3_circuit, decoder="bp_auto_enum"),
        sinter.Task(circuit=d3_circuit, decoder="bp_custom"),
        sinter.Task(circuit=d5_circuit, decoder="bp_auto_str"),
        sinter.Task(circuit=d3_circuit, decoder="tess_auto"),
        sinter.Task(circuit=d3_circuit, decoder="tess_custom"),
    ]
    results = sinter.collect(
        num_workers=2,
        tasks=tasks,
        max_shots=64,
        custom_decoders={
            "bp_auto_str": bp_auto_str,
            "bp_auto_enum": bp_auto_enum,
            "bp_custom": bp_custom,
            "tess_auto": tess_auto,
            "tess_custom": tess_custom,
        },
    )
    assert len(results) == len(tasks)
    for r in results:
        assert r.shots == 64
        assert r.discards == 0
        assert r.errors <= 5


@pytest.mark.parametrize(
    "circuit_file",
    ["bell_flagged_color_d3.stim", "bell_flagged_color_d5.stim"],
)
def test_cli_multipass_decomposition_on_checked_in_bell_flagged_circuits(
    tmp_path, circuit_file
):
    circuit_path = EXAMPLES_DIR / circuit_file
    assert circuit_path.is_file()

    bp_stats = tmp_path / f"{circuit_file}_bp.json"
    subprocess.run(
        [
            str(_binary("bp")),
            "--circuit",
            str(circuit_path),
            "--multipass-decomposition",
            "basis-and-flag",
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
    assert st["config"]["multipass_decomposition"] == "basis-and-flag"
    assert st["num_errors"] <= 10

    tess_stats = tmp_path / f"{circuit_file}_tess.json"
    subprocess.run(
        [
            str(_binary("tesseract")),
            "--circuit",
            str(circuit_path),
            "--multipass-decomposition",
            "basis-and-flag",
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
    assert tst["multipass"] is True
    assert tst["multipass_decomposition"] == "basis-and-flag"
    assert tst["num_errors"] <= 3


def test_bp_cli_and_sinter_multipass_default_and_decomposition_validation(tmp_path):
    circuit_path = EXAMPLES_DIR / "bell_flagged_color_d5.stim"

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
    assert dst["config"]["multipass_decomposition"] == "basis"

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
    assert mst["config"]["multipass_decomposition"] == "basis"

    for bad_flags in (
        ["--multipass-decomposition", "basis-and-flag", "--no-multipass"],
        ["--no-multipass", "--multipass-decomposition", "basis-and-flag"],
        ["--multipass-decomposition", "invalid"],
    ):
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
    assert (
        default_dec.multipass_decomposition
        == tesseract_decoder.MultipassDecomposition.Basis
    )
    assert tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(
        multipass_decomposition="basis-and-flag"
    ).use_multipass is True
    assert tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(
        multipass_decomposition="basis_and_flag"
    ).use_multipass is True
    assert tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(
        detector_classifier=classify_bell_flagged_coord3,
        flag_components=["X_flag", "Z_flag"],
    ).use_multipass is True
    with pytest.raises(ValueError):
        tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(
            use_multipass=False, multipass_decomposition="basis-and-flag"
        )
    with pytest.raises(ValueError):
        tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(
            multipass_decomposition="bad-mode"
        )
    with pytest.raises(ValueError):
        MultiPassSinterDecoder(multipass_decomposition="bad-mode")
    with pytest.raises(ValueError):
        MultiPassSinterDecoder(
            multipass_decomposition="basis-and-flag",
            detector_basis_classifier=lambda i, c, t: "X",
        )
    with pytest.raises(ValueError):
        MultiPassSinterDecoder(
            multipass_decomposition="basis-and-flag",
            detector_classifier=lambda i, c, t: 0,
        )
    with pytest.raises(ValueError):
        MultiPassSinterDecoder(
            multipass_decomposition="basis-and-flag",
            strategy=tesseract_decoder.SchedulingStrategy.Static,
        )
    with pytest.raises(ValueError):
        tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(
            multipass_decomposition="basis-and-flag",
            detector_classifier=classify_bell_flagged_coord3,
        )

    # Verify default basis mode (--multipass) splits Bell-flagged d=5 into K=2 X/Z components.
    d5_dem = stim.Circuit.from_file(
        str(EXAMPLES_DIR / "bell_flagged_color_d5.stim")
    ).detector_error_model()
    k2_dec = tesseract_decoder.bp.MultiPassBpDecoder(
        d5_dem,
        tesseract_decoder.bp.MultiPassBpConfig(
            params=tesseract_decoder.bp.BPParams.Osd(20, 10, 2),
            multipass_decomposition="basis",
        ),
    )
    assert k2_dec.num_components == 2
    assert len(k2_dec.pass_schedule) == 2
    assert len(set(k2_dec.global_det_to_comp_id)) == 2
