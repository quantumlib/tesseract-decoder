#ifndef _BP_PYBIND_H
#define _BP_PYBIND_H

#include <pybind11/iostream.h>
#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "bp/bp_params.h"
#include "bp/multi_pass_bp_decoder.h"
#include "bp/osd_post_processor.h"
#include "bp/tesseract_bp_decoder.h"
#include "stim.h"
#include "stim_utils.pybind.h"

namespace py = pybind11;

namespace bp {

void add_bp_module(py::module& root) {
  auto m = root.def_submodule("bp", "Module containing the Belief Propagation decoder");

  m.attr("DEFAULT_MAX_ITER") = DEFAULT_MAX_ITER;
  m.attr("DEFAULT_NORMALIZATION_FACTOR") = DEFAULT_NORMALIZATION_FACTOR;
  m.attr("DEFAULT_OSD_ORDER") = DEFAULT_OSD_ORDER;
  m.attr("DEFAULT_OSD_WEIGHT") = DEFAULT_OSD_WEIGHT;
  m.attr("DEFAULT_OSD_TRUNCATION_FACTOR") = DEFAULT_OSD_TRUNCATION_FACTOR;
  m.attr("DEFAULT_MULTIPASS") = DEFAULT_MULTIPASS;
  m.attr("DEFAULT_NUM_PASSES") = DEFAULT_NUM_PASSES;

  py::enum_<BpMode>(m, "BpMode", "BP execution mode.")
      .value("Full", BpMode::kFull)
      .value("Wavefront", BpMode::kWavefront);

  py::enum_<BpReweightMode>(m, "BpReweightMode", "Cross-pass LLR reweighting mode for multi-pass.")
      .value("Soft", BpReweightMode::kSoft)
      .value("Hard", BpReweightMode::kHard)
      .value("NoReweight", BpReweightMode::kNone)
      .value("SoftLlr", BpReweightMode::kSoftLlr)
      .value("SoftLlrPure", BpReweightMode::kSoftLlrPure);

  m.attr("DEFAULT_BP_REWEIGHT_MODE") = DEFAULT_BP_REWEIGHT_MODE;

  py::class_<BPParams>(m, "BPParams", "Configuration for the Belief Propagation decoder.")
      .def(py::init<>())
      .def_static("Osd", &BPParams::Osd, py::arg("max_iter") = DEFAULT_MAX_ITER,
                  py::arg("osd_order") = DEFAULT_OSD_ORDER,
                  py::arg("osd_weight") = DEFAULT_OSD_WEIGHT)
      .def_static("Fast", &BPParams::Fast, py::arg("max_iter") = 10, py::arg("osd_order") = 10,
                  py::arg("osd_weight") = 0)
      .def_readwrite("max_iter", &BPParams::max_iter)
      .def_readwrite("stop_at_convergence", &BPParams::stop_at_convergence)
      .def_readwrite("normalization_factor", &BPParams::normalization_factor)
      .def_readwrite("random_schedule", &BPParams::random_schedule)
      .def_readwrite("random_seed", &BPParams::random_seed)
      .def_readwrite("osd_truncation_factor", &BPParams::osd_truncation_factor)
      .def_readwrite("osd_early_exit", &BPParams::osd_early_exit)
      .def_readwrite("osd_order", &BPParams::osd_order)
      .def_readwrite("osd_weight", &BPParams::osd_weight)
      .def_readwrite("use_soft_reweighting", &BPParams::use_soft_reweighting)
      .def_readwrite("bp_mode", &BPParams::bp_mode)
      .def_readwrite("bp_simd_batch", &BPParams::bp_simd_batch)
      .def_readwrite("bp_compaction", &BPParams::bp_compaction)
      .def_readwrite("bp_merge_duplicates", &BPParams::bp_merge_duplicates)
      .def_readwrite("bp_serial_schedule", &BPParams::bp_serial_schedule)
      .def_readwrite("bp_reweight_mode", &BPParams::bp_reweight_mode)
      .def_readwrite("osd_col_truncation", &BPParams::osd_col_truncation)
      .def_readwrite("osd_partial_sort", &BPParams::osd_partial_sort)
      .def_readwrite("osd_cluster_decompose", &BPParams::osd_cluster_decompose)
      .def_readwrite("osd_bitpack", &BPParams::osd_bitpack)
      .def(py::self == py::self)
      .def(py::self != py::self);

  py::class_<OsdPostProcessor, std::shared_ptr<OsdPostProcessor>>(m, "OsdPostProcessor")
      .def(py::init<const TannerGraph&, size_t, size_t>(), py::arg("graph"),
           py::arg("osd_order") = 0, py::arg("osd_weight") = 0);

  py::class_<TesseractBpDecoder>(m, "TesseractBpDecoder",
                                 "A top-level Belief Propagation orchestrator.")
      .def(py::init([](py::object dem, const BPParams& config) {
             return std::make_unique<TesseractBpDecoder>(
                 tesseract_decoder::parse_py_object<stim::DetectorErrorModel>(dem), config);
           }),
           py::arg("dem"), py::arg("config") = BPParams())
      .def("create_osd_post_processor", &TesseractBpDecoder::create_osd_post_processor,
           py::arg("osd_order") = 0, py::arg("osd_weight") = 0)
      .def("create_post_processor", &TesseractBpDecoder::create_post_processor)
      .def_property_readonly("num_detectors", &TesseractBpDecoder::num_detectors)
      .def_property_readonly("num_variables", &TesseractBpDecoder::num_variables)
      .def_property_readonly("num_observables", &TesseractBpDecoder::num_observables)
      .def(
          "decode",
          [](TesseractBpDecoder& self, const py::array_t<bool>& syndrome,
             const std::shared_ptr<OsdPostProcessor>& post_processor) {
            if (static_cast<size_t>(syndrome.size()) != self.num_detectors()) {
              throw std::invalid_argument("Syndrome size does not match decoder detector count.");
            }
            std::vector<uint64_t> detections;
            auto syndrome_unchecked = syndrome.unchecked<1>();
            for (size_t i = 0; i < static_cast<size_t>(syndrome_unchecked.size()); ++i) {
              if (syndrome_unchecked(i)) detections.push_back(i);
            }
            std::vector<uint8_t> predictions = self.decode(detections, post_processor);
            std::vector<char> result(self.num_observables(), 0);
            for (size_t i = 0; i < predictions.size(); ++i) {
              if (predictions[i]) result[i] = 1;
            }
            return py::array(py::dtype::of<bool>(), result.size(), result.data());
          },
          py::arg("syndrome"), py::arg("post_processor") = nullptr,
          py::call_guard<py::scoped_ostream_redirect, py::scoped_estream_redirect>(),
          "Decodes a single shot from a dense boolean array and returns predicted observables.")
      .def(
          "decode_to_errors",
          [](TesseractBpDecoder& self, const py::array_t<bool>& syndrome,
             const std::shared_ptr<OsdPostProcessor>& post_processor) {
            if (static_cast<size_t>(syndrome.size()) != self.num_detectors()) {
              throw std::invalid_argument("Syndrome size does not match decoder detector count.");
            }
            std::vector<std::vector<uint64_t>> batch(1);
            auto syndrome_unchecked = syndrome.unchecked<1>();
            for (size_t i = 0; i < static_cast<size_t>(syndrome_unchecked.size()); ++i) {
              if (syndrome_unchecked(i)) batch[0].push_back(i);
            }
            std::vector<std::vector<size_t>> errors_batch;
            std::vector<std::vector<uint8_t>> preds = self.decode_batch(
                batch, post_processor, /*custom_priors_per_shot=*/nullptr, &errors_batch);
            std::vector<char> obs(self.num_observables(), 0);
            if (!preds.empty()) {
              for (size_t i = 0; i < preds[0].size() && i < obs.size(); ++i) {
                if (preds[0][i]) obs[i] = 1;
              }
            }
            std::vector<size_t> errs =
                errors_batch.empty() ? std::vector<size_t>() : errors_batch[0];
            return py::make_tuple(py::array(py::dtype::of<bool>(), obs.size(), obs.data()), errs);
          },
          py::arg("syndrome"), py::arg("post_processor") = nullptr,
          py::call_guard<py::scoped_ostream_redirect, py::scoped_estream_redirect>(),
          "Decodes one shot; returns (predicted observables, predicted variable indices).")
      .def(
          "variable_symptom",
          [](const TesseractBpDecoder& self, size_t var_idx) {
            if (var_idx >= self.num_variables()) {
              throw std::out_of_range("variable index out of range");
            }
            auto s = self.variable_symptom(var_idx);
            return py::make_tuple(s.detectors, s.observables);
          },
          py::arg("var_idx"),
          "Returns (sorted detector indices, sorted observable indices) of a Tanner variable.")
      .def("cost_from_errors", &TesseractBpDecoder::cost_from_errors, py::arg("predicted_errors"));

  py::class_<MultiPassBpConfig>(m, "MultiPassBpConfig")
      .def(py::init<BPParams, size_t, std::vector<int>, bool>(), py::arg("params") = BPParams(),
           py::arg("num_passes") = DEFAULT_NUM_PASSES,
           py::arg("detector_components") = std::vector<int>(), py::arg("soft_reweight") = true)
      .def_readwrite("params", &MultiPassBpConfig::params)
      .def_readwrite("num_passes", &MultiPassBpConfig::num_passes)
      .def_readwrite("detector_components", &MultiPassBpConfig::detector_components)
      .def_readwrite("soft_reweight", &MultiPassBpConfig::soft_reweight);

  py::class_<MultiPassBpDecoder>(m, "MultiPassBpDecoder", "Multi-Pass Belief Propagation decoder.")
      .def(py::init([](py::object dem, const MultiPassBpConfig& config) {
             return std::make_unique<MultiPassBpDecoder>(
                 tesseract_decoder::parse_py_object<stim::DetectorErrorModel>(dem), config);
           }),
           py::arg("dem"), py::arg("config") = MultiPassBpConfig())
      .def(py::init([](py::object dem, const BPParams& params, size_t num_passes) {
             return std::make_unique<MultiPassBpDecoder>(
                 tesseract_decoder::parse_py_object<stim::DetectorErrorModel>(dem), params,
                 num_passes);
           }),
           py::arg("dem"), py::arg("params"), py::arg("num_passes") = DEFAULT_NUM_PASSES)
      .def_property_readonly("num_detectors", &MultiPassBpDecoder::total_detectors)
      .def_property_readonly("total_detectors", &MultiPassBpDecoder::total_detectors)
      .def_property_readonly("num_observables", &MultiPassBpDecoder::num_observables)
      .def_property_readonly("total_variables", &MultiPassBpDecoder::total_variables)
      .def(
          "decode",
          [](MultiPassBpDecoder& self, const py::array_t<bool>& syndrome) {
            if (static_cast<size_t>(syndrome.size()) != self.total_detectors()) {
              throw std::invalid_argument("Syndrome size does not match decoder detector count.");
            }
            std::vector<uint64_t> detections;
            auto syndrome_unchecked = syndrome.unchecked<1>();
            for (size_t i = 0; i < static_cast<size_t>(syndrome_unchecked.size()); ++i) {
              if (syndrome_unchecked(i)) detections.push_back(i);
            }
            std::vector<uint8_t> predictions = self.decode(detections);
            std::vector<char> result(self.num_observables(), 0);
            for (size_t i = 0; i < predictions.size(); ++i) {
              if (predictions[i]) result[i] = 1;
            }
            return py::array(py::dtype::of<bool>(), result.size(), result.data());
          },
          py::arg("syndrome"),
          py::call_guard<py::scoped_ostream_redirect, py::scoped_estream_redirect>(),
          "Decodes a single shot from a dense boolean array using Multi-Pass BP.");
}

}  // namespace bp

#endif
