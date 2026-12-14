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

"""IBM Heavy-Hex subsystem surface code example for K-component multi-pass decoding.

Implements the degree-<=3 Heavy-Hex subsystem surface code with flag qubits from
Chamberland, Zhu, Yoder, Hertzberg, and Cross, Phys. Rev. X 10, 011022 (2020),
under uniform circuit-level depolarizing noise.

Every DETECTOR carries JSON metadata {"measure_basis": "X"|"Z", "is_flag": true|false},
enabling 3-component disjoint multi-pass decoding (Z_flag -> X_stab -> Z_stab for
Z-memory) with two-sided flag conditioning via `--split-flags` on the C++ CLI or
`split_flags=True` / `detector_classifier` in Python.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Dict, List, Tuple

import stim


def _add_depol1(circuit: stim.Circuit, targets: List[int], p: float) -> None:
    if p > 0.0 and targets:
        circuit.append("DEPOLARIZE1", targets, p)


def _add_depol2(circuit: stim.Circuit, pairs: List[int], p: float) -> None:
    if p > 0.0 and pairs:
        circuit.append("DEPOLARIZE2", pairs, p)


def _add_basis_noise(circuit: stim.Circuit, targets: List[int], p: float, basis: str) -> None:
    if p > 0.0 and targets:
        circuit.append("X_ERROR" if basis == "Z" else "Z_ERROR", targets, p)


def generate_heavy_hex_circuit(
    distance: int,
    rounds: int | None = None,
    noise: float = 0.001,
    basis: str = "Z",
) -> stim.Circuit:
    """Generates a Heavy-Hex subsystem surface code memory circuit in Stim."""
    d = distance
    if d < 3 or d % 2 == 0:
        raise ValueError(f"distance must be an odd integer >= 3, got {d}")
    if rounds is None:
        rounds = d
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    basis = basis.upper()
    if basis not in ("Z", "X"):
        raise ValueError(f"basis must be 'Z' or 'X', got {basis!r}")

    p = float(noise)
    circuit = stim.Circuit()

    next_q = 0
    coords: Dict[int, Tuple[float, float]] = {}

    data: Dict[Tuple[int, int], int] = {}
    for r in range(d):
        for c in range(d):
            data[(r, c)] = next_q
            coords[next_q] = (float(2 * c), float(2 * r))
            next_q += 1

    flags: Dict[Tuple[int, int], int] = {}
    for r in range(d - 1):
        for c in range(d):
            flags[(r, c)] = next_q
            coords[next_q] = (float(2 * c), float(2 * r + 1))
            next_q += 1

    sx_bulk: Dict[Tuple[int, int], int] = {}
    for r in range(d - 1):
        for c in range(d - 1):
            if (r + c) % 2 == 0:
                sx_bulk[(r, c)] = next_q
                coords[next_q] = (float(2 * c + 1), float(2 * r + 1))
                next_q += 1

    sx_top: Dict[int, int] = {}
    for c in range(1, d - 1, 2):
        sx_top[c] = next_q
        coords[next_q] = (float(2 * c + 1), -0.5)
        next_q += 1

    sx_bot: Dict[int, int] = {}
    for c in range(0, d - 1, 2):
        sx_bot[c] = next_q
        coords[next_q] = (float(2 * c + 1), float(2 * (d - 1) + 0.5))
        next_q += 1

    for q in range(next_q):
        circuit.append("QUBIT_COORDS", [q], list(coords[q]))

    all_data = [data[(r, c)] for r in range(d) for c in range(d)]
    all_flags = [flags[(r, c)] for r in range(d - 1) for c in range(d)]
    all_sx = list(sx_bulk.values()) + list(sx_top.values()) + list(sx_bot.values())

    active_flag_keys = sorted({
        fk
        for (r, c) in sx_bulk
        for fk in ((r, c), (r, c + 1))
    })
    active_flags = [flags[k] for k in active_flag_keys]

    # Verify degree <= 3 hardware connectivity.
    adj: Dict[int, set[int]] = {q: set() for q in range(next_q)}
    for (r, c), fq in flags.items():
        for dq in (data[(r, c)], data[(r + 1, c)]):
            adj[fq].add(dq)
            adj[dq].add(fq)
    for (r, c), sq in sx_bulk.items():
        for fk in ((r, c), (r, c + 1)):
            adj[sq].add(flags[fk])
            adj[flags[fk]].add(sq)
    for c, sq in sx_top.items():
        for dc in (c, c + 1):
            adj[sq].add(data[(0, dc)])
            adj[data[(0, dc)]].add(sq)
    for c, sq in sx_bot.items():
        for dc in (c, c + 1):
            adj[sq].add(data[(d - 1, dc)])
            adj[data[(d - 1, dc)]].add(sq)
    if max(len(nbrs) for nbrs in adj.values()) > 3:
        raise RuntimeError("Heavy-Hex connectivity exceeded max degree 3.")

    z_stabs: List[Tuple[Tuple[float, float], List[Tuple[int, int]], List[Tuple[int, int]]]] = []
    for r in range(d - 1):
        for c in range(d - 1):
            if (r + c) % 2 == 1:
                z_stabs.append((
                    (float(2 * c + 1), float(2 * r + 1)),
                    [(r, c), (r, c + 1)],
                    [(r, c), (r + 1, c), (r, c + 1), (r + 1, c + 1)],
                ))
    for r in range(0, d - 1, 2):
        z_stabs.append(((-0.5, float(2 * r + 1)), [(r, 0)], [(r, 0), (r + 1, 0)]))
    for r in range(1, d - 1, 2):
        z_stabs.append((
            (float(2 * (d - 1) + 0.5), float(2 * r + 1)),
            [(r, d - 1)],
            [(r, d - 1), (r + 1, d - 1)],
        ))

    x_stabs: List[Tuple[Tuple[float, float], List[int], List[Tuple[int, int]]]] = []
    for c in range(d - 1):
        stripe_sx: List[int] = []
        if c % 2 == 1:
            stripe_sx.append(sx_top[c])
        for r in range(d - 1):
            if (r + c) % 2 == 0:
                stripe_sx.append(sx_bulk[(r, c)])
        if c % 2 == 0:
            stripe_sx.append(sx_bot[c])
        stripe_data = [(r, c) for r in range(d)] + [(r, c + 1) for r in range(d)]
        x_stabs.append(((float(2 * c + 1), float(d - 1)), stripe_sx, stripe_data))

    tag_z_stab = json.dumps({"measure_basis": "Z", "is_flag": False}, separators=(",", ":"))
    tag_z_flag = json.dumps({"measure_basis": "Z", "is_flag": True}, separators=(",", ":"))
    tag_x_stab = json.dumps({"measure_basis": "X", "is_flag": False}, separators=(",", ":"))

    meas_count = 0
    prev_z_gauge_rec: Dict[Tuple[int, int], int] = {}
    prev_x_gauge_rec: Dict[int, int] = {}

    def record_meas(qubits: List[int], meas_basis: str) -> Dict[int, int]:
        nonlocal meas_count
        _add_basis_noise(circuit, qubits, p, meas_basis)
        circuit.append("M" if meas_basis == "Z" else "MX", qubits)
        rec_map: Dict[int, int] = {}
        for q in qubits:
            rec_map[q] = meas_count
            meas_count += 1
        return rec_map

    def apply_cnot_layer(pairs: List[int]) -> None:
        if not pairs:
            return
        used = set(pairs)
        idle_data = [q for q in all_data if q not in used]
        circuit.append("CX", pairs)
        _add_depol2(circuit, pairs, p)
        _add_depol1(circuit, idle_data, p)
        circuit.append("TICK")

    circuit.append("R" if basis == "Z" else "RX", all_data)
    _add_basis_noise(circuit, all_data, p, basis)
    circuit.append("TICK")

    for t in range(rounds):
        circuit.append("R", all_flags)
        _add_basis_noise(circuit, all_flags, p, "Z")
        _add_depol1(circuit, all_data, p)
        circuit.append("TICK")

        z_layer1: List[int] = []
        z_layer2: List[int] = []
        for (r, c), fq in flags.items():
            z_layer1.extend([data[(r, c)], fq])
            z_layer2.extend([data[(r + 1, c)], fq])
        apply_cnot_layer(z_layer1)
        apply_cnot_layer(z_layer2)

        _add_depol1(circuit, all_data, p)
        z_rec_by_q = record_meas(all_flags, "Z")
        curr_z_gauge_rec = {k: z_rec_by_q[flags[k]] for k in flags}
        circuit.append("TICK")

        if t == 0:
            if basis == "Z":
                for (x, y), fkeys, _ in z_stabs:
                    targets = [stim.target_rec(curr_z_gauge_rec[k] - meas_count) for k in fkeys]
                    circuit.append("DETECTOR", targets, [x, y, float(t)], tag=tag_z_stab)
        else:
            for (x, y), fkeys, _ in z_stabs:
                targets = [stim.target_rec(curr_z_gauge_rec[k] - meas_count) for k in fkeys]
                targets += [stim.target_rec(prev_z_gauge_rec[k] - meas_count) for k in fkeys]
                circuit.append("DETECTOR", targets, [x, y, float(t)], tag=tag_z_stab)
        prev_z_gauge_rec = curr_z_gauge_rec

        circuit.append("RX", all_sx)
        _add_basis_noise(circuit, all_sx, p, "X")
        circuit.append("R", active_flags)
        _add_basis_noise(circuit, active_flags, p, "Z")
        _add_depol1(circuit, all_data, p)
        circuit.append("TICK")

        apply_cnot_layer([q for (r, c), sq in sx_bulk.items() for q in (sq, flags[(r, c)])])
        apply_cnot_layer([q for (r, c), sq in sx_bulk.items() for q in (sq, flags[(r, c + 1)])])

        x_layer3: List[int] = []
        for r, c in active_flag_keys:
            x_layer3.extend([flags[(r, c)], data[(r, c)]])
        for c, sq in sx_bot.items():
            x_layer3.extend([sq, data[(d - 1, c)]])
        apply_cnot_layer(x_layer3)

        x_layer4: List[int] = []
        for r, c in active_flag_keys:
            x_layer4.extend([flags[(r, c)], data[(r + 1, c)]])
        for c, sq in sx_top.items():
            x_layer4.extend([sq, data[(0, c)]])
        apply_cnot_layer(x_layer4)

        x_layer5: List[int] = []
        for (r, c), sq in sx_bulk.items():
            x_layer5.extend([sq, flags[(r, c)]])
        for c, sq in sx_bot.items():
            x_layer5.extend([sq, data[(d - 1, c + 1)]])
        for c, sq in sx_top.items():
            x_layer5.extend([sq, data[(0, c + 1)]])
        apply_cnot_layer(x_layer5)

        apply_cnot_layer([q for (r, c), sq in sx_bulk.items() for q in (sq, flags[(r, c + 1)])])

        _add_depol1(circuit, all_data, p)
        sx_rec_by_q = record_meas(all_sx, "X")
        flag_rec_by_q = record_meas(active_flags, "Z")
        circuit.append("TICK")

        for r, c in active_flag_keys:
            fq = flags[(r, c)]
            x, y = coords[fq]
            circuit.append(
                "DETECTOR",
                [stim.target_rec(flag_rec_by_q[fq] - meas_count)],
                [x, y, float(t) + 0.5],
                tag=tag_z_flag,
            )

        if t == 0:
            if basis == "X":
                for (x, y), stripe_sx, _ in x_stabs:
                    targets = [stim.target_rec(sx_rec_by_q[sq] - meas_count) for sq in stripe_sx]
                    circuit.append("DETECTOR", targets, [x, y, float(t) + 0.5], tag=tag_x_stab)
        else:
            for (x, y), stripe_sx, _ in x_stabs:
                targets = [stim.target_rec(sx_rec_by_q[sq] - meas_count) for sq in stripe_sx]
                targets += [stim.target_rec(prev_x_gauge_rec[sq] - meas_count) for sq in stripe_sx]
                circuit.append("DETECTOR", targets, [x, y, float(t) + 0.5], tag=tag_x_stab)
        prev_x_gauge_rec = sx_rec_by_q

    final_rec = record_meas(all_data, basis)
    if basis == "Z":
        for (x, y), fkeys, dkeys in z_stabs:
            targets = [stim.target_rec(final_rec[data[dk]] - meas_count) for dk in dkeys]
            targets += [stim.target_rec(prev_z_gauge_rec[fk] - meas_count) for fk in fkeys]
            circuit.append("DETECTOR", targets, [x, y, float(rounds)], tag=tag_z_stab)
        obs_targets = [stim.target_rec(final_rec[data[(0, c)]] - meas_count) for c in range(d)]
        circuit.append("OBSERVABLE_INCLUDE", obs_targets, 0)
    else:
        for (x, y), stripe_sx, dkeys in x_stabs:
            targets = [stim.target_rec(final_rec[data[dk]] - meas_count) for dk in dkeys]
            targets += [stim.target_rec(prev_x_gauge_rec[sq] - meas_count) for sq in stripe_sx]
            circuit.append("DETECTOR", targets, [x, y, float(rounds)], tag=tag_x_stab)
        obs_targets = [stim.target_rec(final_rec[data[(r, 0)]] - meas_count) for r in range(d)]
        circuit.append("OBSERVABLE_INCLUDE", obs_targets, 0)

    return circuit


def classify_heavy_hex_detector(det_id: int, coords: tuple, tag: str) -> str:
    """Top-level picklable classifier returning 'X_stab', 'Z_flag', or 'Z_stab'."""
    meta = json.loads(tag)
    if meta.get("is_flag"):
        return "Z_flag"
    return "X_stab" if meta["measure_basis"] == "X" else "Z_stab"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate an IBM Heavy-Hex subsystem surface code Stim circuit."
    )
    parser.add_argument("--distance", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--p", type=float, default=0.001)
    parser.add_argument("--basis", type=str, default="Z", choices=["Z", "X"])
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    circuit = generate_heavy_hex_circuit(
        distance=args.distance, rounds=args.rounds, noise=args.p, basis=args.basis
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    circuit.to_file(str(args.out))
    print(f"Wrote {circuit.num_qubits} qubits, {circuit.num_detectors} detectors to {args.out}")


if __name__ == "__main__":
    main()
