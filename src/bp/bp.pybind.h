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
#include "multi_pass/multi_pass_sinter_compat.pybind.h"
#include "stim.h"
#include "stim_utils.pybind.h"

namespace py = pybind11;

namespace bp {

#define TESSERACT_BP_PARAMS_PLAIN_FIELDS(X) \
  X(max_iter)                               \
  X(stop_at_convergence)                    \
  X(normalization_factor)                   \
  X(random_schedule)                        \
  X(random_seed)                            \
  X(osd_truncation_factor)                  \
  X(osd_early_exit)                         \
  X(osd_order)                              \
  X(osd_weight)                             \
  X(use_soft_reweighting)                   \
  X(bp_simd_batch)                          \
  X(bp_compaction)                          \
  X(bp_merge_duplicates)                    \
  X(bp_serial_schedule)                     \
  X(osd_col_truncation)                     \
  X(osd_partial_sort)                       \
  X(osd_cluster_decompose)                  \
  X(osd_bitpack)

inline py::dict bp_params_to_dict(const BPParams& p) {
  py::dict d;
#define TESSERACT_BP_PARAMS_SAVE(field) d[#field] = p.field;
  TESSERACT_BP_PARAMS_PLAIN_FIELDS(TESSERACT_BP_PARAMS_SAVE)
#undef TESSERACT_BP_PARAMS_SAVE
  d["bp_mode"] = static_cast<int>(p.bp_mode);
  d["bp_reweight_mode"] = static_cast<int>(p.bp_reweight_mode);
  return d;
}

inline BPParams bp_params_from_dict(const py::dict& d) {
  BPParams p;
#define TESSERACT_BP_PARAMS_LOAD(field) \
  if (d.contains(#field)) p.field = d[#field].cast<decltype(p.field)>();
  TESSERACT_BP_PARAMS_PLAIN_FIELDS(TESSERACT_BP_PARAMS_LOAD)
#undef TESSERACT_BP_PARAMS_LOAD
  if (d.contains("bp_mode")) p.bp_mode = static_cast<BpMode>(d["bp_mode"].cast<int>());
  if (d.contains("bp_reweight_mode")) {
    p.bp_reweight_mode = static_cast<BpReweightMode>(d["bp_reweight_mode"].cast<int>());
  }
  return p;
}

#undef TESSERACT_BP_PARAMS_PLAIN_FIELDS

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
      .def(py::self != py::self)
      .def(py::pickle(&bp_params_to_dict, &bp_params_from_dict));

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
      .def(py::init([](BPParams params, size_t num_passes, std::vector<int> detector_components,
                       bool soft_reweight, const py::object& multipass_decomposition,
                       std::vector<int> component_order, std::vector<int> flag_components,
                       double suppressed_prob) {
             MultiPassBpConfig cfg;
             cfg.params = std::move(params);
             cfg.num_passes = num_passes;
             cfg.detector_components = std::move(detector_components);
             cfg.soft_reweight = soft_reweight;
             cfg.multipass_decomposition =
                 tesseract_decoder::parse_py_multipass_decomposition(multipass_decomposition);
             cfg.component_order = std::move(component_order);
             cfg.flag_components = std::move(flag_components);
             cfg.suppressed_prob = suppressed_prob;
             return cfg;
           }),
           py::arg("params") = BPParams(), py::arg("num_passes") = DEFAULT_NUM_PASSES,
           py::arg("detector_components") = std::vector<int>(), py::arg("soft_reweight") = true,
           py::arg("multipass_decomposition") =
               tesseract_decoder::MultipassDecomposition::kBasis,
           py::arg("component_order") = std::vector<int>(),
           py::arg("flag_components") = std::vector<int>(), py::arg("suppressed_prob") = 1e-6)
      .def_readwrite("params", &MultiPassBpConfig::params)
      .def_readwrite("num_passes", &MultiPassBpConfig::num_passes)
      .def_readwrite("detector_components", &MultiPassBpConfig::detector_components)
      .def_readwrite("soft_reweight", &MultiPassBpConfig::soft_reweight)
      .def_property(
          "multipass_decomposition",
          [](const MultiPassBpConfig& cfg) { return cfg.multipass_decomposition; },
          [](MultiPassBpConfig& cfg, const py::object& value) {
            cfg.multipass_decomposition =
                tesseract_decoder::parse_py_multipass_decomposition(value);
          })
      .def_readwrite("component_order", &MultiPassBpConfig::component_order)
      .def_readwrite("flag_components", &MultiPassBpConfig::flag_components)
      .def_readwrite("suppressed_prob", &MultiPassBpConfig::suppressed_prob);

  m.def(
      "classify_detector_components_with_flags",
      [](py::object dem) {
        auto fc = tesseract_decoder::classify_detector_components_with_flags(
            tesseract_decoder::parse_py_object<stim::DetectorErrorModel>(dem));
        return py::make_tuple(fc.detector_components, fc.flag_components);
      },
      py::arg("dem"),
      "Classifies detectors into disjoint (measure_basis, is_flag) components, returning "
      "(detector_components, flag_components).");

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
      .def_property_readonly("num_components", &MultiPassBpDecoder::num_components)
      .def_property_readonly("total_variables", &MultiPassBpDecoder::total_variables)
      .def_property_readonly("pass_schedule", &MultiPassBpDecoder::pass_schedule)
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
          "Decodes a single shot from a dense boolean array using Multi-Pass BP.")
      .def(
          "decode_batch",
          [](MultiPassBpDecoder& self, const py::array_t<bool>& syndromes) {
            if (syndromes.ndim() != 2) {
              throw std::invalid_argument("Syndromes must be a 2D boolean array.");
            }
            if (static_cast<size_t>(syndromes.shape(1)) != self.total_detectors()) {
              throw std::invalid_argument(
                  "Syndrome width does not match decoder detector count.");
            }
            const size_t num_shots = static_cast<size_t>(syndromes.shape(0));
            const size_t num_dets = self.total_detectors();
            const size_t num_obs = self.num_observables();
            auto buf = syndromes.unchecked<2>();
            std::vector<std::vector<uint64_t>> batch(num_shots);
            for (size_t s = 0; s < num_shots; ++s) {
              for (size_t d = 0; d < num_dets; ++d) {
                if (buf(s, d)) batch[s].push_back(d);
              }
            }
            auto preds = self.decode_batch(batch);
            py::array_t<bool> out({static_cast<py::ssize_t>(num_shots),
                                   static_cast<py::ssize_t>(num_obs)});
            auto out_mut = out.mutable_unchecked<2>();
            for (size_t s = 0; s < num_shots; ++s) {
              for (size_t o = 0; o < num_obs; ++o) {
                out_mut(s, o) = (o < preds[s].size()) ? (preds[s][o] != 0) : false;
              }
            }
            return out;
          },
          py::arg("syndromes"),
          py::call_guard<py::scoped_ostream_redirect, py::scoped_estream_redirect>(),
          "Decodes a batch of shots from a 2D boolean array using Multi-Pass BP.");
}

}  // namespace bp

#endif
