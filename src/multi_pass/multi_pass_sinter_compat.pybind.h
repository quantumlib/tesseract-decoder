// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef MULTI_PASS_SINTER_COMPAT_PYBIND_H
#define MULTI_PASS_SINTER_COMPAT_PYBIND_H

#include <pybind11/iostream.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <stdexcept>
#include <vector>

#include "../sinter_compat.pybind.h"
#include "dem_decomposition.h"
#include "multi_pass_tesseract_decoder.h"

namespace py = pybind11;

namespace tesseract_decoder {

inline MultipassDecomposition parse_py_multipass_decomposition(const py::object& obj) {
  if (py::isinstance<MultipassDecomposition>(obj)) {
    return obj.cast<MultipassDecomposition>();
  }
  if (py::isinstance<py::str>(obj)) {
    return parse_multipass_decomposition(obj.cast<std::string>());
  }
  throw std::invalid_argument(
      "Invalid multipass_decomposition; expected MultipassDecomposition or 'basis' / "
      "'basis-and-flag'.");
}

struct MultiPassSinterCompiledDecoder {
  std::unique_ptr<MultiPassTesseractDecoder> decoder;
  uint64_t num_detectors;
  uint64_t num_observables;

  py::array_t<uint8_t> decode_shots_bit_packed(
      const py::array_t<uint8_t>& bit_packed_detection_event_data) {
    return decode_sinter_shots_bit_packed(*decoder, num_detectors, num_observables,
                                          bit_packed_detection_event_data,
                                          SinterOutputFormat::PredictionsAndDiscard);
  }
};

MultiPassSinterCompiledDecoder compile_multi_pass_decoder_for_dem(
    const py::object& dem, const std::vector<int>& detector_components, size_t num_passes,
    TesseractConfig base_config, SchedulingStrategy strategy,
    const py::object& multipass_decomposition = py::none(),
    const std::vector<int>& component_order = {}, const std::vector<int>& flag_components = {},
    double suppressed_prob = 1e-6) {
  stim::DetectorErrorModel stim_dem(py::cast<std::string>(py::str(dem)).c_str());
  base_config.dem = stim_dem;
  MultipassDecomposition decomp = multipass_decomposition.is_none()
                                      ? MultipassDecomposition::kBasis
                                      : parse_py_multipass_decomposition(multipass_decomposition);
  MultiPassTesseractConfig config{
      .component_config = std::move(base_config),
      .num_passes = num_passes,
      .detector_components = detector_components,
      .strategy = strategy,
      .multipass_decomposition = decomp,
      .component_order = component_order,
      .flag_components = flag_components,
      .suppressed_prob = suppressed_prob,
  };
  auto decoder = std::make_unique<MultiPassTesseractDecoder>(std::move(config));
  return MultiPassSinterCompiledDecoder{
      .decoder = std::move(decoder),
      .num_detectors = stim_dem.count_detectors(),
      .num_observables = stim_dem.count_observables(),
  };
}

void pybind_multi_pass_sinter_compat(py::module& m) {
  py::enum_<SchedulingStrategy>(m, "SchedulingStrategy")
      .value("Static", SchedulingStrategy::Static)
      .value("Causal", SchedulingStrategy::Causal)
      .export_values();

  py::enum_<MultipassDecomposition>(
      m, "MultipassDecomposition",
      "Multi-pass detector decomposition mode ('basis' or 'basis-and-flag').")
      .value("Basis", MultipassDecomposition::kBasis)
      .value("BasisAndFlag", MultipassDecomposition::kBasisAndFlag)
      .export_values();

  // This type and its factory are implementation details. The supported Sinter
  // decoder is the pure-Python `multi_pass_sinter_decoders.MultiPassSinterDecoder`.
  py::class_<MultiPassSinterCompiledDecoder>(m, "_MultiPassSinterCompiledDecoder")
      .def("decode_shots_bit_packed", &MultiPassSinterCompiledDecoder::decode_shots_bit_packed,
           py::kw_only(), py::arg("bit_packed_detection_event_data"),
           py::call_guard<py::scoped_ostream_redirect, py::scoped_estream_redirect>());

  m.def("_compile_multi_pass_decoder_for_dem", &compile_multi_pass_decoder_for_dem, py::kw_only(),
        py::arg("dem"), py::arg("detector_components"), py::arg("num_passes"),
        py::arg("base_config"), py::arg("strategy"),
        py::arg("multipass_decomposition") = MultipassDecomposition::kBasis,
        py::arg("component_order") = std::vector<int>(),
        py::arg("flag_components") = std::vector<int>(), py::arg("suppressed_prob") = 1e-6);
}

}  // namespace tesseract_decoder

#endif  // MULTI_PASS_SINTER_COMPAT_PYBIND_H
