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

"""Flagged 2D triangular 6.6.6 color code example for K-component multi-pass decoding.

Implements fault-tolerant flag-qubit syndrome extraction for the odd-distance
triangular 6.6.6 color code (two flag qubits per weight-6 interior plaquette and
one flag qubit per weight-4 boundary plaquette), following Chamberland, Kubica,
Yoder, and Zhu, New J. Phys. 22, 023019 (2020) (arXiv:1911.00355).

Every DETECTOR carries JSON metadata {"measure_basis": "X"|"Z", "is_flag": true|false,
"color": 0|1|2}, enabling 4-component disjoint multi-pass decoding
(X_flag -> Z_flag -> X_stab -> Z_stab) with two-sided flag conditioning via
`--split-flags` on the C++ CLI or `split_flags=True` / `detector_classifier` in Python.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from dataclasses import dataclass
from typing import Dict, List, Tuple

import stim

_HEX_OFFSETS: Tuple[Tuple[int, int, int], ...] = (
    (1, -1, 0),
    (1, 0, -1),
    (0, 1, -1),
    (-1, 1, 0),
    (-1, 0, 1),
    (0, -1, 1),
)


@dataclass(frozen=True)
class Plaquette:
    """A single color-code stabilizer plaquette (weight 6 interior or weight 4 boundary)."""

    index: int
    bary: Tuple[int, int, int]
    color: int  # 0=Red, 1=Green, 2=Blue
    data_slots: Tuple[Tuple[int, int], ...]
    xy: Tuple[float, float]

    @property
    def weight(self) -> int:
        return len(self.data_slots)

    @property
    def num_flags(self) -> int:
        return 2 if self.weight == 6 else 1


def _bary_to_xy(x: int, y: int, z: int) -> Tuple[float, float]:
    px = float(x) + 0.5 * float(y)
    py = (math.sqrt(3.0) / 2.0) * float(y)
    return (round(px, 4), round(py, 4))


def build_triangular_666_geometry(distance: int) -> Tuple[
    Dict[Tuple[int, int, int], int],
    List[Tuple[int, int, int]],
    List[Plaquette],
    List[int],
]:
    """Builds the 2D triangular 6.6.6 color code geometry for odd distance d >= 3."""
    if distance < 3 or distance % 2 == 0:
        raise ValueError(f"distance must be an odd integer >= 3, got {distance}")

    k = (distance - 1) // 2
    m = 3 * k
    data_coords: List[Tuple[int, int, int]] = []
    face_coords: List[Tuple[int, int, int]] = []
    for x in range(m + 1):
        for y in range(m + 1 - x):
            z = m - x - y
            if (x - y) % 3 == 1:
                face_coords.append((x, y, z))
            else:
                data_coords.append((x, y, z))

    data_coord_to_id = {c: i for i, c in enumerate(data_coords)}
    plaquettes: List[Plaquette] = []
    for idx, (fx, fy, fz) in enumerate(face_coords):
        color = fx % 3
        slots = [
            (slot_idx, data_coord_to_id[nb])
            for slot_idx, (dx, dy, dz) in enumerate(_HEX_OFFSETS)
            if (nb := (fx + dx, fy + dy, fz + dz)) in data_coord_to_id
        ]
        if len(slots) not in (4, 6):
            raise RuntimeError(f"Unexpected plaquette weight {len(slots)} at {(fx, fy, fz)}")
        plaquettes.append(
            Plaquette(
                index=idx,
                bary=(fx, fy, fz),
                color=color,
                data_slots=tuple(slots),
                xy=_bary_to_xy(fx, fy, fz),
            )
        )

    logical_data_qubits = [
        data_coord_to_id[(x, y, z)] for (x, y, z) in data_coords if z == 0
    ]
    return data_coord_to_id, data_coords, plaquettes, logical_data_qubits


def _schedule_for_plaquette(plaq: Plaquette) -> List[Tuple[int, str, int]]:
    slot_to_tick = {0: 0, 1: 2, 2: 4, 3: 5, 4: 7, 5: 9}
    if plaq.weight == 6:
        slot_map = dict(plaq.data_slots)
        return [
            (0, "data", slot_map[0]),
            (1, "flag", 0),
            (2, "data", slot_map[1]),
            (3, "flag", 1),
            (4, "data", slot_map[2]),
            (5, "data", slot_map[3]),
            (6, "flag", 0),
            (7, "data", slot_map[4]),
            (8, "flag", 1),
            (9, "data", slot_map[5]),
        ]
    data_ticks = sorted((slot_to_tick[s], q) for s, q in plaq.data_slots)
    (t0, q0), (t1, q1), (t2, q2), (t3, q3) = data_ticks
    return [
        (t0, "data", q0),
        (t0 + 1, "flag", 0),
        (t1, "data", q1),
        (t2, "data", q2),
        (t3 - 1, "flag", 0),
        (t3, "data", q3),
    ]


def generate_flagged_color_code_circuit(
    distance: int,
    rounds: int | None = None,
    p: float = 0.001,
    basis: str = "Z",
) -> stim.Circuit:
    """Generates a Stim memory circuit for the flagged 2D triangular 6.6.6 color code."""
    basis = basis.upper()
    if basis not in ("X", "Z"):
        raise ValueError(f"basis must be 'X' or 'Z', got {basis!r}")
    if rounds is None:
        rounds = distance
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")

    _, data_coords, plaquettes, logical_data_qubits = build_triangular_666_geometry(distance)
    num_data = len(data_coords)

    next_q = num_data
    anc_qubit: Dict[int, int] = {}
    flag_qubits: Dict[int, List[int]] = {}
    for plaq in plaquettes:
        anc_qubit[plaq.index] = next_q
        next_q += 1
        flag_qubits[plaq.index] = [next_q + i for i in range(plaq.num_flags)]
        next_q += plaq.num_flags

    all_data = list(range(num_data))
    all_anc = [anc_qubit[pl.index] for pl in plaquettes]
    all_flags = [q for pl in plaquettes for q in flag_qubits[pl.index]]
    schedules = {pl.index: _schedule_for_plaquette(pl) for pl in plaquettes}

    circuit = stim.Circuit()
    for q, (x, y, z) in enumerate(data_coords):
        px, py = _bary_to_xy(x, y, z)
        circuit.append("QUBIT_COORDS", [q], [px, py])
    for pl in plaquettes:
        px, py = pl.xy
        circuit.append("QUBIT_COORDS", [anc_qubit[pl.index]], [px, py])
        for fi, fq in enumerate(flag_qubits[pl.index]):
            circuit.append(
                "QUBIT_COORDS", [fq], [round(px + 0.15 * (fi + 1), 4), round(py + 0.15, 4)]
            )

    circuit.append("R" if basis == "Z" else "RX", all_data)
    if p > 0:
        circuit.append("X_ERROR" if basis == "Z" else "Z_ERROR", all_data, p)
    circuit.append("TICK")

    meas_count = 0
    prev_stab_meas: Dict[Tuple[str, int], int] = {}

    def emit_subround(stab_basis: str, round_idx: int) -> None:
        nonlocal meas_count
        if stab_basis == "X":
            circuit.append("RX", all_anc)
            circuit.append("R", all_flags)
            if p > 0:
                circuit.append("Z_ERROR", all_anc, p)
                circuit.append("X_ERROR", all_flags, p)
        else:
            circuit.append("R", all_anc)
            circuit.append("RX", all_flags)
            if p > 0:
                circuit.append("X_ERROR", all_anc, p)
                circuit.append("Z_ERROR", all_flags, p)
        if p > 0:
            circuit.append("DEPOLARIZE1", all_data, p)
        circuit.append("TICK")

        active_set = set(all_data) | set(all_anc) | set(all_flags)
        for tick in range(10):
            cx_pairs: List[int] = []
            busy: set[int] = set()
            for pl in plaquettes:
                anc = anc_qubit[pl.index]
                fqs = flag_qubits[pl.index]
                for op_tick, kind, arg in schedules[pl.index]:
                    if op_tick != tick:
                        continue
                    if kind == "data":
                        c, t = (anc, arg) if stab_basis == "X" else (arg, anc)
                    else:
                        fq = fqs[arg]
                        c, t = (anc, fq) if stab_basis == "X" else (fq, anc)
                    busy.add(c)
                    busy.add(t)
                    cx_pairs.extend([c, t])
            if cx_pairs:
                circuit.append("CX", cx_pairs)
                if p > 0:
                    circuit.append("DEPOLARIZE2", cx_pairs, p)
            if p > 0:
                idle = sorted(active_set - busy)
                if idle:
                    circuit.append("DEPOLARIZE1", idle, p)
            circuit.append("TICK")

        if p > 0:
            if stab_basis == "X":
                circuit.append("Z_ERROR", all_anc, p)
                circuit.append("X_ERROR", all_flags, p)
            else:
                circuit.append("X_ERROR", all_anc, p)
                circuit.append("Z_ERROR", all_flags, p)
            circuit.append("DEPOLARIZE1", all_data, p)

        if stab_basis == "X":
            circuit.append("MX", all_anc)
            circuit.append("M", all_flags)
        else:
            circuit.append("M", all_anc)
            circuit.append("MX", all_flags)

        anc_meas_idx: Dict[int, int] = {}
        for pl in plaquettes:
            anc_meas_idx[pl.index] = meas_count
            meas_count += 1
        flag_meas_idx: Dict[int, List[int]] = {}
        for pl in plaquettes:
            flag_meas_idx[pl.index] = [meas_count + i for i in range(pl.num_flags)]
            meas_count += pl.num_flags

        # Flags during X-stabilizer extraction are measured in Z (catching X hooks),
        # and flags during Z-stabilizer extraction are measured in X (catching Z hooks).
        flag_basis = "Z" if stab_basis == "X" else "X"
        flag_color_offset = 6 if flag_basis == "X" else 9
        for pl in plaquettes:
            px, py = pl.xy
            tag = json.dumps(
                {"measure_basis": flag_basis, "is_flag": True, "color": pl.color},
                separators=(",", ":"),
            )
            for fi, m_idx in enumerate(flag_meas_idx[pl.index]):
                circuit.append(
                    "DETECTOR",
                    [stim.target_rec(m_idx - meas_count)],
                    [
                        round(px + 0.15 * (fi + 1), 4),
                        round(py + 0.15, 4),
                        float(round_idx),
                        float(flag_color_offset + pl.color),
                    ],
                    tag=tag,
                )

        stab_color_offset = 0 if stab_basis == "X" else 3
        for pl in plaquettes:
            px, py = pl.xy
            m_idx = anc_meas_idx[pl.index]
            tag = json.dumps(
                {"measure_basis": stab_basis, "is_flag": False, "color": pl.color},
                separators=(",", ":"),
            )
            key = (stab_basis, pl.index)
            if round_idx == 0:
                if stab_basis == basis:
                    circuit.append(
                        "DETECTOR",
                        [stim.target_rec(m_idx - meas_count)],
                        [px, py, float(round_idx), float(stab_color_offset + pl.color)],
                        tag=tag,
                    )
            else:
                prev_idx = prev_stab_meas[key]
                circuit.append(
                    "DETECTOR",
                    [
                        stim.target_rec(m_idx - meas_count),
                        stim.target_rec(prev_idx - meas_count),
                    ],
                    [px, py, float(round_idx), float(stab_color_offset + pl.color)],
                    tag=tag,
                )
            prev_stab_meas[key] = m_idx
        circuit.append("TICK")

    for r in range(rounds):
        emit_subround("X", r)
        emit_subround("Z", r)

    if p > 0:
        circuit.append("X_ERROR" if basis == "Z" else "Z_ERROR", all_data, p)
    circuit.append("M" if basis == "Z" else "MX", all_data)
    data_meas_idx = {q: meas_count + q for q in all_data}
    meas_count += num_data

    stab_color_offset = 0 if basis == "X" else 3
    for pl in plaquettes:
        px, py = pl.xy
        tag = json.dumps(
            {"measure_basis": basis, "is_flag": False, "color": pl.color},
            separators=(",", ":"),
        )
        targets = [stim.target_rec(data_meas_idx[dq] - meas_count) for _, dq in pl.data_slots]
        targets.append(stim.target_rec(prev_stab_meas[(basis, pl.index)] - meas_count))
        circuit.append(
            "DETECTOR",
            targets,
            [px, py, float(rounds), float(stab_color_offset + pl.color)],
            tag=tag,
        )

    obs_targets = [stim.target_rec(data_meas_idx[dq] - meas_count) for dq in logical_data_qubits]
    circuit.append("OBSERVABLE_INCLUDE", obs_targets, 0)
    return circuit


def classify_flagged_color_detector(det_id: int, coords: tuple, tag: str) -> tuple[str, bool]:
    """Top-level picklable classifier returning (measure_basis, is_flag)."""
    meta = json.loads(tag)
    return (meta["measure_basis"], bool(meta["is_flag"]))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a flagged 2D 6.6.6 color code Stim circuit."
    )
    parser.add_argument("--distance", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--p", type=float, default=0.001)
    parser.add_argument("--basis", type=str, default="Z", choices=["Z", "X"])
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    circuit = generate_flagged_color_code_circuit(
        distance=args.distance, rounds=args.rounds, p=args.p, basis=args.basis
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    circuit.to_file(str(args.out))
    print(f"Wrote {circuit.num_qubits} qubits, {circuit.num_detectors} detectors to {args.out}")


if __name__ == "__main__":
    main()
