#ifndef _BP_SINTER_COMPAT_PYBIND_H
#define _BP_SINTER_COMPAT_PYBIND_H

#include <pybind11/iostream.h>
#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <optional>

#include "bp/multi_pass_bp_decoder.h"
#include "bp/osd_post_processor.h"
#include "bp/tesseract_bp_decoder.h"
#include "multi_pass/multi_pass_sinter_compat.pybind.h"
#include "stim.h"
#include "stim_utils.pybind.h"

namespace py = pybind11;

namespace bp {

struct TesseractBpSinterCompiledDecoder {
  std::unique_ptr<TesseractBpDecoder> decoder;
  std::shared_ptr<OsdPostProcessor> post_processor;
  std::unique_ptr<MultiPassBpDecoder> multipass_decoder;
  uint64_t num_detectors;
  uint64_t num_observables;
  bool use_batched_bp;
  bool use_multipass = false;
  size_t num_passes = 2;

  py::array_t<uint8_t> decode_shots_bit_packed(
      const py::array_t<uint8_t>& bit_packed_detection_event_data) {
    if (bit_packed_detection_event_data.ndim() != 2) {
      throw std::invalid_argument("Input must be a 2D array.");
    }

    const uint64_t num_detector_bytes = (num_detectors + 7) / 8;
    if (bit_packed_detection_event_data.shape(1) != static_cast<py::ssize_t>(num_detector_bytes)) {
      throw std::invalid_argument("Input array dimension does not match number of detector bytes.");
    }

    const size_t num_shots = bit_packed_detection_event_data.shape(0);
    const uint64_t num_observable_bytes = (num_observables + 7) / 8;

    auto result_array = py::array_t<uint8_t>(
        {static_cast<py::ssize_t>(num_shots), static_cast<py::ssize_t>(num_observable_bytes)});
    auto result_buffer = result_array.mutable_data();

    const uint8_t* detections_data = bit_packed_detection_event_data.data();
    const size_t detections_stride = bit_packed_detection_event_data.strides(0);

    std::vector<std::vector<uint64_t>> detection_events_batch;
    detection_events_batch.reserve(num_shots);
    for (size_t shot = 0; shot < num_shots; ++shot) {
      const uint8_t* single_shot_data = detections_data + shot * detections_stride;
      std::vector<uint64_t> detections;
      for (uint64_t i = 0; i < num_detectors; ++i) {
        if ((single_shot_data[i / 8] >> (i % 8)) & 1) {
          detections.push_back(i);
        }
      }
      detection_events_batch.push_back(std::move(detections));
    }

    std::vector<std::vector<uint8_t>> predictions_batch =
        (use_multipass && multipass_decoder)
            ? multipass_decoder->decode_batch(detection_events_batch)
            : decoder->decode_batch(detection_events_batch, post_processor);

    for (size_t shot = 0; shot < num_shots; ++shot) {
      uint8_t* single_result_buffer = result_buffer + shot * num_observable_bytes;
      std::fill(single_result_buffer, single_result_buffer + num_observable_bytes, 0);
      for (size_t i = 0; i < num_observables; ++i) {
        if (predictions_batch[shot][i]) {
          single_result_buffer[i / 8] ^= (1 << (i % 8));
        }
      }
    }

    return result_array;
  }
};

// Sinter decoder factory. A default-constructed instance runs single-pass BP-OSD with the unified
// BPParams defaults (matching Tesseract's default; opt into multi-pass via use_multipass=True or
// MultiPassBpOsd()). osd_order / osd_weight left unset fall back to params.osd_order /
// params.osd_weight. OSD is disabled when use_osd is false or the effective osd_order is negative.
struct TesseractBpSinterDecoder {
  BPParams params;
  std::optional<int> osd_order;
  std::optional<int> osd_weight;
  bool use_osd = true;
  bool use_batched_bp = true;
  bool use_multipass = DEFAULT_MULTIPASS;
  size_t num_passes = DEFAULT_NUM_PASSES;
  tesseract_decoder::MultipassDecomposition multipass_decomposition =
      tesseract_decoder::MultipassDecomposition::kBasis;
  py::object detector_classifier = py::none();
  py::object component_order = py::none();
  py::object flag_components = py::none();
  double suppressed_prob = 1e-6;

  static void validate_multipass_options(
      tesseract_decoder::MultipassDecomposition multipass_decomposition,
      const py::object& detector_classifier, const py::object& component_order,
      const py::object& flag_components, bool multipass_enabled) {
    if (multipass_decomposition == tesseract_decoder::MultipassDecomposition::kBasisAndFlag &&
        !detector_classifier.is_none()) {
      throw std::invalid_argument(
          "multipass_decomposition='basis-and-flag' cannot be combined with detector_classifier.");
    }
    const bool has_custom_disjoint =
        (multipass_decomposition == tesseract_decoder::MultipassDecomposition::kBasisAndFlag) ||
        !detector_classifier.is_none() || !component_order.is_none() ||
        !flag_components.is_none();
    if (!multipass_enabled && has_custom_disjoint) {
      throw std::invalid_argument(
          "multipass_decomposition='basis-and-flag', detector_classifier, component_order, and "
          "flag_components require use_multipass=True.");
    }
  }

  TesseractBpSinterDecoder() = default;
  TesseractBpSinterDecoder(const BPParams& p, std::optional<int> order = std::nullopt,
                           std::optional<int> weight = std::nullopt, bool osd = true,
                           bool batched = true, std::optional<bool> multipass = std::nullopt,
                           size_t passes = DEFAULT_NUM_PASSES,
                           tesseract_decoder::MultipassDecomposition multipass_decomposition_in =
                               tesseract_decoder::MultipassDecomposition::kBasis,
                           py::object detector_classifier_in = py::none(),
                           py::object component_order_in = py::none(),
                           py::object flag_components_in = py::none(),
                           double suppressed_prob_in = 1e-6)
      : params(p),
        osd_order(order),
        osd_weight(weight),
        use_osd(osd),
        use_batched_bp(batched),
        num_passes(passes),
        multipass_decomposition(multipass_decomposition_in),
        detector_classifier(std::move(detector_classifier_in)),
        component_order(std::move(component_order_in)),
        flag_components(std::move(flag_components_in)),
        suppressed_prob(suppressed_prob_in) {
    const bool has_custom_disjoint =
        (multipass_decomposition == tesseract_decoder::MultipassDecomposition::kBasisAndFlag) ||
        !detector_classifier.is_none() || !component_order.is_none() ||
        !flag_components.is_none();
    use_multipass = multipass.value_or(has_custom_disjoint ? true : DEFAULT_MULTIPASS);
    validate_multipass_options(multipass_decomposition, detector_classifier, component_order,
                               flag_components, use_multipass);
  }

  static TesseractBpSinterDecoder BpOsd(size_t max_iter = DEFAULT_MAX_ITER) {
    return TesseractBpSinterDecoder(BPParams::Osd(max_iter), std::nullopt, std::nullopt, true, true,
                                    false, DEFAULT_NUM_PASSES);
  }
  static TesseractBpSinterDecoder BpOsdFast(size_t max_iter = 10) {
    return TesseractBpSinterDecoder(BPParams::Fast(max_iter), std::nullopt, std::nullopt, true,
                                    true, false, DEFAULT_NUM_PASSES);
  }
  static TesseractBpSinterDecoder MultiPassBpOsd(size_t max_iter = DEFAULT_MAX_ITER) {
    return TesseractBpSinterDecoder(BPParams::Osd(max_iter), std::nullopt, std::nullopt, true, true,
                                    true, DEFAULT_NUM_PASSES);
  }
  static TesseractBpSinterDecoder MultiPassBpOsdFast(size_t max_iter = 10) {
    return TesseractBpSinterDecoder(BPParams::Fast(max_iter), std::nullopt, std::nullopt, true,
                                    true, true, DEFAULT_NUM_PASSES);
  }

  // The BPParams actually handed to the native decoders, with OSD settings resolved.
  BPParams effective_params() const {
    BPParams p = params;
    const int order = osd_order.value_or(params.osd_order);
    const int weight = osd_weight.value_or(params.osd_weight);
    if (use_osd && order >= 0) {
      p.osd_order = order;
      p.osd_weight = std::max(0, weight);
    } else {
      p.osd_order = -1;
    }
    return p;
  }

  TesseractBpSinterCompiledDecoder compile_decoder_for_dem(const py::object& dem) const {
    const stim::DetectorErrorModel stim_dem =
        tesseract_decoder::parse_py_object<stim::DetectorErrorModel>(dem);
    const BPParams eff = effective_params();

    validate_multipass_options(multipass_decomposition, detector_classifier, component_order,
                               flag_components, use_multipass);

    if (use_multipass) {
      MultiPassBpConfig mp_config;
      mp_config.params = eff;
      mp_config.num_passes = num_passes;
      mp_config.soft_reweight = eff.use_soft_reweighting;
      mp_config.multipass_decomposition = multipass_decomposition;
      mp_config.suppressed_prob = suppressed_prob;

      if (!detector_classifier.is_none()) {
        stim::DetectorErrorModel flattened = stim_dem.flattened();
        const size_t num_dets = flattened.count_detectors();
        std::vector<py::tuple> coords(num_dets, py::tuple());
        std::vector<std::string> tags(num_dets);
        for (const auto& inst : flattened.instructions) {
          if (inst.type != stim::DemInstructionType::DEM_DETECTOR) continue;
          py::tuple coord_tuple(inst.arg_data.size());
          for (size_t i = 0; i < inst.arg_data.size(); ++i) {
            coord_tuple[i] = py::float_(inst.arg_data[i]);
          }
          for (const auto& t : inst.target_data) {
            if (t.is_relative_detector_id() && t.val() < num_dets) {
              coords[t.val()] = coord_tuple;
              tags[t.val()] = inst.tag;
            }
          }
        }

        py::list raw_labels;
        if (py::isinstance<py::function>(detector_classifier) ||
            py::hasattr(detector_classifier, "__call__")) {
          for (size_t d = 0; d < num_dets; ++d) {
            raw_labels.append(detector_classifier(d, coords[d], tags[d]));
          }
        } else {
          for (auto item : detector_classifier) raw_labels.append(item);
          if (raw_labels.size() != num_dets) {
            throw std::invalid_argument(
                "detector_classifier sequence length does not match DEM detector count.");
          }
        }

        bool all_nonneg_int = true;
        for (auto item : raw_labels) {
          if (py::isinstance<py::bool_>(item) || !py::isinstance<py::int_>(item) ||
              item.cast<int64_t>() < 0) {
            all_nonneg_int = false;
            break;
          }
        }

        py::dict label_to_id;
        mp_config.detector_components.reserve(num_dets);
        int next_id = 0;
        for (auto item : raw_labels) {
          if (all_nonneg_int) {
            int val = item.cast<int>();
            label_to_id[item] = py::int_(val);
            mp_config.detector_components.push_back(val);
          } else {
            if (!label_to_id.contains(item)) {
              label_to_id[item] = py::int_(next_id++);
            }
            mp_config.detector_components.push_back(label_to_id[item].cast<int>());
          }
        }

        auto map_label_seq = [&](const py::object& obj, const char* name) -> std::vector<int> {
          std::vector<int> out;
          if (obj.is_none()) return out;
          for (auto item : obj) {
            if (!label_to_id.contains(item)) {
              throw std::invalid_argument(std::string(name) + " contains unknown component label.");
            }
            out.push_back(label_to_id[item].cast<int>());
          }
          return out;
        };
        mp_config.component_order = map_label_seq(component_order, "component_order");
        mp_config.flag_components = map_label_seq(flag_components, "flag_components");
      } else {
        if (!component_order.is_none()) {
          for (auto item : component_order) mp_config.component_order.push_back(item.cast<int>());
        }
        if (!flag_components.is_none()) {
          for (auto item : flag_components) mp_config.flag_components.push_back(item.cast<int>());
        }
      }

      auto mp_dec = std::make_unique<MultiPassBpDecoder>(stim_dem, mp_config);
      return TesseractBpSinterCompiledDecoder{
          .decoder = nullptr,
          .post_processor = nullptr,
          .multipass_decoder = std::move(mp_dec),
          .num_detectors = stim_dem.count_detectors(),
          .num_observables = stim_dem.count_observables(),
          .use_batched_bp = use_batched_bp,
          .use_multipass = true,
          .num_passes = num_passes,
      };
    }

    auto decoder = std::make_unique<TesseractBpDecoder>(stim_dem, eff);
    std::shared_ptr<OsdPostProcessor> pp = decoder->create_post_processor();

    return TesseractBpSinterCompiledDecoder{
        .decoder = std::move(decoder),
        .post_processor = pp,
        .multipass_decoder = nullptr,
        .num_detectors = stim_dem.count_detectors(),
        .num_observables = stim_dem.count_observables(),
        .use_batched_bp = use_batched_bp,
        .use_multipass = false,
        .num_passes = num_passes,
    };
  }
};

void pybind_bp_sinter_compat(py::module& root) {
  auto m = root.def_submodule("bp_sinter_compat",
                              "Sinter compatibility for the Belief Propagation decoder.");

  py::class_<TesseractBpSinterCompiledDecoder>(m, "TesseractBpSinterCompiledDecoder")
      .def_readwrite("use_multipass", &TesseractBpSinterCompiledDecoder::use_multipass)
      .def_readwrite("num_passes", &TesseractBpSinterCompiledDecoder::num_passes)
      .def("decode_shots_bit_packed", &TesseractBpSinterCompiledDecoder::decode_shots_bit_packed,
           py::kw_only(), py::arg("bit_packed_detection_event_data"));

  py::class_<TesseractBpSinterDecoder>(m, "TesseractBpSinterDecoder")
      .def(py::init([](const BPParams& p, std::optional<int> osd_order,
                       std::optional<int> osd_weight, bool use_osd, bool use_batched_bp,
                       std::optional<bool> use_multipass, size_t num_passes,
                       const py::object& multipass_decomposition, py::object detector_classifier,
                       py::object component_order, py::object flag_components,
                       double suppressed_prob) {
             return TesseractBpSinterDecoder(
                 p, osd_order, osd_weight, use_osd, use_batched_bp, use_multipass, num_passes,
                 tesseract_decoder::parse_py_multipass_decomposition(multipass_decomposition),
                 std::move(detector_classifier), std::move(component_order),
                 std::move(flag_components), suppressed_prob);
           }),
           py::arg("params") = BPParams(), py::arg("osd_order") = py::none(),
           py::arg("osd_weight") = py::none(), py::arg("use_osd") = true,
           py::arg("use_batched_bp") = true, py::arg("use_multipass") = py::none(),
           py::arg("num_passes") = DEFAULT_NUM_PASSES,
           py::arg("multipass_decomposition") =
               tesseract_decoder::MultipassDecomposition::kBasis,
           py::arg("detector_classifier") = py::none(), py::arg("component_order") = py::none(),
           py::arg("flag_components") = py::none(), py::arg("suppressed_prob") = 1e-6)
      .def_static("BpOsd", &TesseractBpSinterDecoder::BpOsd, py::arg("max_iter") = DEFAULT_MAX_ITER)
      .def_static("BpOsdFast", &TesseractBpSinterDecoder::BpOsdFast, py::arg("max_iter") = 10)
      .def_static("MultiPassBpOsd", &TesseractBpSinterDecoder::MultiPassBpOsd,
                  py::arg("max_iter") = DEFAULT_MAX_ITER)
      .def_static("MultiPassBpOsdFast", &TesseractBpSinterDecoder::MultiPassBpOsdFast,
                  py::arg("max_iter") = 10)
      .def_readwrite("params", &TesseractBpSinterDecoder::params)
      .def_readwrite("osd_order", &TesseractBpSinterDecoder::osd_order)
      .def_readwrite("osd_weight", &TesseractBpSinterDecoder::osd_weight)
      .def_readwrite("use_osd", &TesseractBpSinterDecoder::use_osd)
      .def_readwrite("use_batched_bp", &TesseractBpSinterDecoder::use_batched_bp)
      .def_readwrite("use_multipass", &TesseractBpSinterDecoder::use_multipass)
      .def_readwrite("num_passes", &TesseractBpSinterDecoder::num_passes)
      .def_property(
          "multipass_decomposition",
          [](const TesseractBpSinterDecoder& d) { return d.multipass_decomposition; },
          [](TesseractBpSinterDecoder& d, const py::object& value) {
            d.multipass_decomposition = tesseract_decoder::parse_py_multipass_decomposition(value);
          })
      .def_readwrite("detector_classifier", &TesseractBpSinterDecoder::detector_classifier)
      .def_readwrite("component_order", &TesseractBpSinterDecoder::component_order)
      .def_readwrite("flag_components", &TesseractBpSinterDecoder::flag_components)
      .def_readwrite("suppressed_prob", &TesseractBpSinterDecoder::suppressed_prob)
      .def("effective_params", &TesseractBpSinterDecoder::effective_params,
           "Returns the BPParams passed to the native decoder after resolving OSD settings.")
      .def("compile_decoder_for_dem", &TesseractBpSinterDecoder::compile_decoder_for_dem,
           py::kw_only(), py::arg("dem"))
      .def(py::pickle(
          [](const TesseractBpSinterDecoder& d) {
            return py::make_tuple(d.params, d.osd_order, d.osd_weight, d.use_osd, d.use_batched_bp,
                                  d.use_multipass, d.num_passes, d.multipass_decomposition,
                                  d.detector_classifier, d.component_order, d.flag_components,
                                  d.suppressed_prob);
          },
          [](const py::tuple& t) {
            if (t.size() != 12) {
              throw std::runtime_error("Invalid pickle state for TesseractBpSinterDecoder.");
            }
            return TesseractBpSinterDecoder(
                t[0].cast<BPParams>(), t[1].cast<std::optional<int>>(),
                t[2].cast<std::optional<int>>(), t[3].cast<bool>(), t[4].cast<bool>(),
                t[5].cast<bool>(), t[6].cast<size_t>(),
                tesseract_decoder::parse_py_multipass_decomposition(t[7]), t[8], t[9], t[10],
                t[11].cast<double>());
          }));
}

}  // namespace bp

#endif
