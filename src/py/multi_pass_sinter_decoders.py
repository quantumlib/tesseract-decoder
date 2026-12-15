# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Sinter integration for Tesseract's two-component multi-pass decoder."""

from collections.abc import Callable, Hashable, Iterable, Sequence
from numbers import Integral

import sinter
import stim
import tesseract_decoder as _core

from _tesseract_py_util.detector_basis import (
    DetectorBasis,
    DetectorBasisClassifier,
    automatic_detector_basis_classifier,
    classify_detector_bases,
)


def _normalize_multipass_decomposition(
    value: _core.MultipassDecomposition | str,
) -> _core.MultipassDecomposition:
    if isinstance(value, _core.MultipassDecomposition):
        return value
    if isinstance(value, str):
        if value == "basis":
            return _core.MultipassDecomposition.Basis
        if value in ("basis-and-flag", "basis_and_flag"):
            return _core.MultipassDecomposition.BasisAndFlag
    raise ValueError(
        f"Invalid multipass_decomposition {value!r}; expected 'basis' or 'basis-and-flag'."
    )


LegacyDetectorClassifier = Callable[[int, Sequence[float], str], int]
DisjointComponentClassifier = Callable[[int, Sequence[float], str], Hashable]


def classify_disjoint_components(
    dem: stim.DetectorErrorModel,
    classifier: DisjointComponentClassifier | Sequence[Hashable],
    *,
    component_order: Sequence[Hashable] | None = None,
    flag_components: Iterable[Hashable] | None = None,
) -> tuple[list[int], list[int], list[int]]:
    """Classifies every detector in ``dem`` into integer labels for K-component multi-pass.

    Accepts either a callable ``(det_id, coords, tag) -> label`` or an explicit
    sequence of labels of length ``dem.num_detectors``. Labels may be any
    hashable values (such as strings or ``(basis, is_flag)`` tuples); if all
    labels are nonnegative integers they are preserved directly.

    Returns ``(detector_components, normalized_order, normalized_flags)``.
    """
    flattened = dem.flattened()
    num_dets = flattened.num_detectors
    coords: list[tuple[float, ...]] = [()] * num_dets
    tags: list[str] = [""] * num_dets
    for inst in flattened:
        if inst.type == "detector":
            c = tuple(inst.args_copy())
            for t in inst.targets_copy():
                coords[t.val] = c
                tags[t.val] = inst.tag

    if callable(classifier):
        raw = [classifier(d, coords[d], tags[d]) for d in range(num_dets)]
    else:
        raw = list(classifier)
        if len(raw) != num_dets:
            raise ValueError(
                f"classifier sequence has length {len(raw)}, expected {num_dets}."
            )

    all_nonneg_int = all(
        not isinstance(v, bool) and isinstance(v, Integral) and int(v) >= 0 for v in raw
    )
    label_to_id: dict[Hashable, int] = {}
    det_comps: list[int] = []
    for v in raw:
        if all_nonneg_int:
            iv = int(v)
            label_to_id[v] = iv
            det_comps.append(iv)
        else:
            if v not in label_to_id:
                label_to_id[v] = len(label_to_id)
            det_comps.append(label_to_id[v])

    def _map_seq(seq: Iterable[Hashable] | None, name: str) -> list[int]:
        if seq is None:
            return []
        out: list[int] = []
        for item in seq:
            if item not in label_to_id:
                raise ValueError(f"{name} contains unknown component label {item!r}.")
            out.append(label_to_id[item])
        return out

    return (
        det_comps,
        _map_seq(component_order, "component_order"),
        _map_seq(flag_components, "flag_components"),
    )


class MultiPassSinterDecoder(sinter.Decoder):
    """A Sinter decoder for one- or two-pass, two-component Tesseract.

    Detectors are classified once in Python and the resulting explicit X/Z
    component vector is passed into native code. By default, the shared
    automatic detector-basis classifier handles supported metadata and the
    Chromobius fourth-coordinate convention.

    Preferred ``detector_basis_classifier`` callables use the shared protocol
    and return ``"X"``, ``"Z"``, or ``None``. The compatibility keyword
    ``detector_classifier`` retains the old protocol of returning arbitrary
    nonnegative integer component labels; exactly two labels must occur.

    ``merge_errors=False`` is supported with one pass. Two-pass reweighting is
    defined on aggregate component symptoms and therefore requires merging.

    Detector orders may be supplied literally with ``det_orders`` or generated
    per component with ``num_det_orders``, ``det_order_method``, and ``seed``.
    The two forms are mutually exclusive.
    """

    def __init__(
        self,
        num_passes: int = 2,
        detector_basis_classifier: DetectorBasisClassifier | None = None,
        strategy=_core.SchedulingStrategy.Causal,
        *,
        detector_classifier: LegacyDetectorClassifier | None = None,
        multipass_decomposition: (
            _core.MultipassDecomposition | str
        ) = _core.MultipassDecomposition.Basis,
        component_classifier: DisjointComponentClassifier | None = None,
        component_order: Sequence[Hashable] | None = None,
        flag_components: Iterable[Hashable] | None = None,
        suppressed_prob: float = 1e-6,
        det_beam: int = 5,
        beam_climbing: bool = False,
        no_revisit_dets: bool = True,
        verbose: bool = False,
        merge_errors: bool = True,
        pqlimit: int = 200_000,
        det_penalty: float = 0.0,
        create_visualization: bool = False,
        sparsify_errors: bool = False,
        sparsify_base_degree: int = -1,
        sparsify_max_degree: int = -1,
        sparsify_reactivate_limit: int = -1,
        det_orders: Sequence[Sequence[int]] | None = None,
        num_det_orders: int | None = None,
        det_order_method=None,
        seed: int | None = None,
    ):
        if num_passes not in (1, 2):
            raise ValueError("num_passes must be 1 or 2.")
        if detector_basis_classifier is not None and detector_classifier is not None:
            raise ValueError(
                "Specify at most one of detector_basis_classifier and detector_classifier."
            )
        if component_classifier is not None and (
            detector_basis_classifier is not None or detector_classifier is not None
        ):
            raise ValueError(
                "component_classifier cannot be combined with detector_basis_classifier or "
                "detector_classifier."
            )
        if strategy not in (
            _core.SchedulingStrategy.Static,
            _core.SchedulingStrategy.Causal,
        ):
            raise ValueError("strategy must be SchedulingStrategy.Static or Causal.")

        self.num_passes = num_passes
        self.detector_basis_classifier = (
            detector_basis_classifier
            if detector_basis_classifier is not None
            else automatic_detector_basis_classifier
        )
        self._legacy_detector_classifier = detector_classifier
        self._multipass_decomposition = _normalize_multipass_decomposition(
            multipass_decomposition
        )
        if (
            self._multipass_decomposition
            == _core.MultipassDecomposition.BasisAndFlag
            and (
                detector_basis_classifier is not None
                or detector_classifier is not None
            )
        ):
            raise ValueError(
                "multipass_decomposition='basis-and-flag' cannot be combined with "
                "detector_basis_classifier or detector_classifier."
            )
        if strategy == _core.SchedulingStrategy.Static and (
            self._multipass_decomposition
            == _core.MultipassDecomposition.BasisAndFlag
            or component_classifier is not None
            or component_order is not None
            or flag_components is not None
        ):
            raise ValueError(
                "Disjoint K-component multi-pass decoding requires SchedulingStrategy.Causal."
            )
        self.component_classifier = component_classifier
        self.component_order = list(component_order) if component_order is not None else None
        self.flag_components = list(flag_components) if flag_components is not None else None
        self.suppressed_prob = suppressed_prob
        self.strategy = strategy

        self.det_beam = det_beam
        self.beam_climbing = beam_climbing
        self.no_revisit_dets = no_revisit_dets
        self.verbose = verbose
        self.merge_errors = merge_errors
        self.pqlimit = pqlimit
        self.det_penalty = det_penalty
        self.create_visualization = create_visualization
        self.sparsify_errors = sparsify_errors
        self.sparsify_base_degree = sparsify_base_degree
        self.sparsify_max_degree = sparsify_max_degree
        self.sparsify_reactivate_limit = sparsify_reactivate_limit
        literal_orders = (
            [list(order) for order in det_orders] if det_orders is not None else []
        )
        generation_was_configured = any(
            value is not None for value in (num_det_orders, det_order_method, seed)
        )
        if literal_orders and generation_was_configured:
            raise ValueError(
                "det_orders cannot be combined with num_det_orders, "
                "det_order_method, or seed."
            )

        self.det_orders = literal_orders
        if literal_orders:
            self.num_det_orders = len(literal_orders)
            self.det_order_method = _core.utils.DetectorOrderMethod.Literal
            self.seed = None
        else:
            self.num_det_orders = 1 if num_det_orders is None else num_det_orders
            self.det_order_method = (
                _core.utils.DetectorOrderMethod.Index
                if det_order_method is None
                else det_order_method
            )
            self.seed = 0 if seed is None else seed
            if (
                isinstance(self.num_det_orders, bool)
                or not isinstance(self.num_det_orders, Integral)
                or self.num_det_orders <= 0
            ):
                raise ValueError("num_det_orders must be a positive integer.")
            if self.det_order_method == _core.utils.DetectorOrderMethod.Literal:
                raise ValueError(
                    "DetectorOrderMethod.Literal requires nonempty det_orders."
                )
            if (
                isinstance(self.seed, bool)
                or not isinstance(self.seed, Integral)
                or self.seed < 0
            ):
                raise ValueError("seed must be a nonnegative integer.")

    @property
    def detector_classifier(
        self,
    ) -> DetectorBasisClassifier | LegacyDetectorClassifier:
        """Legacy integer-label classifier, or the preferred X/Z classifier."""

        return (
            self._legacy_detector_classifier
            if self._legacy_detector_classifier is not None
            else self.detector_basis_classifier
        )

    @detector_classifier.setter
    def detector_classifier(self, value: LegacyDetectorClassifier | None) -> None:
        self._legacy_detector_classifier = value

    @property
    def multipass_decomposition(self) -> _core.MultipassDecomposition:
        """Selected multi-pass decomposition mode (Basis or BasisAndFlag)."""
        return self._multipass_decomposition

    @multipass_decomposition.setter
    def multipass_decomposition(
        self, value: _core.MultipassDecomposition | str
    ) -> None:
        self._multipass_decomposition = _normalize_multipass_decomposition(value)

    def _classify_detector_components(self, dem: stim.DetectorErrorModel) -> list[int]:
        if self._legacy_detector_classifier is None:
            bases = classify_detector_bases(
                dem,
                detector_basis_classifier=self.detector_basis_classifier,
            )
            return [0 if basis == "X" else 1 for basis in bases]

        labels = [0] * dem.num_detectors
        label_to_basis: dict[int, DetectorBasis] = {}

        def legacy_adapter(index, coordinates, tag):
            label = self._legacy_detector_classifier(index, coordinates, tag)
            if isinstance(label, bool) or not isinstance(label, Integral) or label < 0:
                raise ValueError(
                    f"Detector D{index} could not be classified: detector_classifier "
                    f"returned {label!r}, expected a nonnegative integer label."
                )
            label = int(label)
            if label not in label_to_basis:
                if len(label_to_basis) == 2:
                    raise ValueError(
                        "Multi-pass decoding requires exactly 2 detector components; "
                        "detector_classifier produced more than 2 labels."
                    )
                label_to_basis[label] = "X" if not label_to_basis else "Z"
            labels[index] = label
            return label_to_basis[label]

        classify_detector_bases(dem, detector_basis_classifier=legacy_adapter)
        if len(label_to_basis) != 2:
            raise ValueError(
                "Multi-pass decoding requires exactly 2 detector components; "
                f"detector_classifier produced {len(label_to_basis)}."
            )
        return labels

    def compile_decoder_for_dem(
        self, *, dem: stim.DetectorErrorModel
    ) -> sinter.CompiledDecoder:
        component_order: list[int] = []
        flag_components: list[int] = []
        if self.component_classifier is not None:
            detector_components, component_order, flag_components = (
                classify_disjoint_components(
                    dem,
                    self.component_classifier,
                    component_order=self.component_order,
                    flag_components=self.flag_components,
                )
            )
        elif (
            self._multipass_decomposition
            == _core.MultipassDecomposition.BasisAndFlag
        ):
            flag_comps, _ = _core.bp.classify_detector_components_with_flags(dem)
            if flag_comps:
                detector_components = []
            else:
                detector_components = self._classify_detector_components(dem)
            if self.component_order is not None:
                component_order = [int(x) for x in self.component_order]
            if self.flag_components is not None:
                flag_components = [int(x) for x in self.flag_components]
        else:
            detector_components = self._classify_detector_components(dem)
            if self.component_order is not None:
                component_order = [int(x) for x in self.component_order]
            if self.flag_components is not None:
                flag_components = [int(x) for x in self.flag_components]

        config_kwargs = dict(
            det_beam=self.det_beam,
            beam_climbing=self.beam_climbing,
            no_revisit_dets=self.no_revisit_dets,
            verbose=self.verbose,
            merge_errors=self.merge_errors,
            pqlimit=self.pqlimit,
            det_penalty=self.det_penalty,
            create_visualization=self.create_visualization,
            sparsify_errors=self.sparsify_errors,
            sparsify_base_degree=self.sparsify_base_degree,
            sparsify_max_degree=self.sparsify_max_degree,
            sparsify_reactivate_limit=self.sparsify_reactivate_limit,
        )
        if self.det_orders:
            config_kwargs["det_orders"] = self.det_orders
        else:
            config_kwargs.update(
                num_det_orders=self.num_det_orders,
                det_order_method=self.det_order_method,
                seed=self.seed,
            )
        base_config = _core.tesseract.TesseractConfig(**config_kwargs)
        return _core._compile_multi_pass_decoder_for_dem(
            dem=dem,
            detector_components=detector_components,
            num_passes=self.num_passes,
            base_config=base_config,
            strategy=self.strategy,
            multipass_decomposition=self._multipass_decomposition,
            component_order=component_order,
            flag_components=flag_components,
            suppressed_prob=self.suppressed_prob,
        )


def get_sinter_decoders() -> dict[str, sinter.Decoder]:
    """Returns the stable long-beam monolithic and multi-pass registry."""

    common_kwargs = dict(
        det_beam=20,
        beam_climbing=True,
        no_revisit_dets=True,
        merge_errors=True,
        pqlimit=1_000_000,
        num_det_orders=21,
        det_order_method=_core.utils.DetectorOrderMethod.Index,
        seed=2_384_753,
    )
    return {
        "tesseract-long-beam-mono": _core.TesseractSinterDecoder(**common_kwargs),
        "tesseract-long-beam-multipass-1pass": MultiPassSinterDecoder(
            num_passes=1,
            strategy=_core.SchedulingStrategy.Causal,
            **common_kwargs,
        ),
        "tesseract-long-beam-multipass-2pass": MultiPassSinterDecoder(
            num_passes=2,
            strategy=_core.SchedulingStrategy.Causal,
            **common_kwargs,
        ),
    }


__all__ = ["MultiPassSinterDecoder", "classify_disjoint_components", "get_sinter_decoders"]
