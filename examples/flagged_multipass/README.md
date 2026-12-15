# Disjoint K-Component Multi-Pass Examples (`--multipass-decomposition`)

This directory contains Bell-flagged 2D triangular 6.6.6 color code circuits (`bell_flagged_color_d3.stim`, `bell_flagged_color_d5.stim`) following Baireuther et al. (*New J. Phys.* 21, 013003, 2019), generated using Oscar Higgott's construction in `quantumlib/chromobius#10` (`bell_flagged_color_code_Z`, uniform depolarizing noise `p = 0.001`, `rounds = d`, `gates = all`).

Detectors in these circuits use the Chromobius fourth-coordinate convention (`coords[3]` in `0..11`), which partitions into 4 strictly disjoint components:
- `0, 1, 2`: `X_stab`
- `3, 4, 5`: `Z_stab`
- `6, 7, 8`: `Z_flag`
- `9, 10, 11`: `X_flag`

Both `bp` and `tesseract` run single-pass decoding by default and accept `--multipass` for 2-component decoding. Passing `--multipass-decomposition basis-and-flag` (CLI, implies `--multipass`) or `multipass_decomposition="basis-and-flag"` / `detector_classifier` + `flag_components` (Python/Sinter, implies `use_multipass=True`) runs flag passes first, suppresses flag-guarded hook errors in downstream stabilizer sub-DEMs to `suppressed_prob=1e-6`, and unlocks them dynamically when flags fire.

## C++ CLI quick start

Build `bp` and `tesseract`:

```bash
bazel build --jobs=1 //src:bp //src:tesseract
```

Decode the included `d = 5` circuit with 4-class disjoint multi-pass BP-OSD:

```bash
./bazel-bin/src/bp \
  --circuit examples/flagged_multipass/bell_flagged_color_d5.stim \
  --multipass-decomposition basis-and-flag \
  --sample-num-shots 10000 --threads 8 --print-stats
```

The same `--multipass-decomposition basis-and-flag` option works on `./bazel-bin/src/tesseract`.

## Python / Sinter usage

Zero-config flag+basis splitting (reads standard Stim `measure_basis` + `is_flag` metadata or Chromobius `coords[3]` in `0..11`):

```python
import stim
import tesseract_decoder

circuit = stim.Circuit.from_file("examples/flagged_multipass/bell_flagged_color_d5.stim")
decoder = tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(
    multipass_decomposition="basis-and-flag"
)
```

Custom disjoint `K`-component classifier (any hashable component labels, optional `component_order`):

```python
import tesseract_decoder

def classify_by_coord3(det_id, coords, tag):
    c3 = int(coords[3])
    if c3 <= 2:
        return "X_stab"
    if c3 <= 5:
        return "Z_stab"
    if c3 <= 8:
        return "Z_flag"
    return "X_flag"

decoder = tesseract_decoder.bp_sinter_compat.TesseractBpSinterDecoder(
    detector_classifier=classify_by_coord3,
    flag_components=["X_flag", "Z_flag"],
)
```
