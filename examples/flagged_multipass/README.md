# Disjoint K-Component Multi-Pass Examples (`--split-flags`)

This directory contains two public flag-fault-tolerant QEC circuits whose detectors partition into more than two strictly disjoint classes by `(measure_basis, is_flag)`:

1. **Flagged 2D triangular 6.6.6 color code** (`flagged_color_code.py`, Chamberland, Kubica, Yoder, and Zhu, *New J. Phys.* 22, 023019, 2020): 4 disjoint classes (`X_flag`, `Z_flag`, `X_stab`, `Z_stab`).
2. **IBM Heavy-Hex subsystem surface code** (`heavy_hex_code.py`, Chamberland, Zhu, Yoder, Hertzberg, and Cross, *Phys. Rev. X* 10, 011022, 2020): 3 disjoint classes (`Z_flag`, `X_stab`, `Z_stab`).

Both `bp` and `tesseract` run single-pass decoding by default and accept `--multipass` for 2-component decoding. Passing `--split-flags` (CLI, implies `--multipass`) or `split_flags=True` / `detector_classifier` + `flag_components` (Python/Sinter, implies `use_multipass=True`) runs flag passes first, suppresses flag-guarded hook errors in downstream stabilizer sub-DEMs to `suppressed_prob=1e-6`, and unlocks them dynamically when flags fire.

## C++ CLI quick start

Build `bp` and `tesseract`:

```bash
bazel build --jobs=1 //src:bp //src:tesseract
```

Decode the included `d = 5` circuits with 4-class / 3-class disjoint multi-pass BP-OSD:

```bash
./bazel-bin/src/bp \
  --circuit examples/flagged_multipass/flagged_color_d5.stim \
  --split-flags --sample-num-shots 10000 --threads 8 --print-stats

./bazel-bin/src/bp \
  --circuit examples/flagged_multipass/heavy_hex_d5.stim \
  --split-flags --sample-num-shots 10000 --threads 8 --print-stats
```

The same `--split-flags` option works on `./bazel-bin/src/tesseract`.

## Python / Sinter usage

Zero-config flag splitting (reads standard Stim `measure_basis` + `is_flag` metadata):

```python
import sinter
import tesseract_decoder
from flagged_color_code import generate_flagged_color_code_circuit

circuit = generate_flagged_color_code_circuit(distance=5, rounds=5, p=0.001, basis="Z")
decoder = tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(split_flags=True)
```

Custom disjoint `K`-component classifier (any hashable component labels, optional `component_order`):

```python
import tesseract_decoder
from heavy_hex_code import classify_heavy_hex_detector

decoder = tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(
    detector_classifier=classify_heavy_hex_detector,
    flag_components=["Z_flag"],
)
```
