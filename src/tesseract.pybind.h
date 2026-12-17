// Copyright 2025 Google LLC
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

#ifndef _TESSERACT_PYBIND_H
#define _TESSERACT_PYBIND_H

#include <pybind11/iostream.h>
#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "stim_utils.pybind.h"
#include "tesseract.h"
#include "utils.h"

namespace py = pybind11;

namespace tesseract_decoder {
namespace {

// Helper function to compile the decoder.
std::unique_ptr<TesseractDecoder> _compile_tesseract_decoder_helper(const TesseractConfig& self) {
  return std::make_unique<TesseractDecoder>(self);
}

uint64_t parse_nonnegative_integer(const py::object& value, const char* name) {
  if (PyBool_Check(value.ptr()) || !PyLong_Check(value.ptr())) {
    throw std::invalid_argument(std::string(name) + " must be a nonnegative integer.");
  }
  unsigned long long result = PyLong_AsUnsignedLongLong(value.ptr());
  if (PyErr_Occurred()) {
    PyErr_Clear();
    throw std::invalid_argument(std::string(name) + " must be a nonnegative integer.");
  }
  return result;
}

TesseractConfig make_tesseract_config(stim::DetectorErrorModel dem, int det_beam,
                                      bool beam_climbing, bool no_revisit_dets, bool verbose,
                                      bool merge_errors, size_t pqlimit, py::object det_orders,
                                      double det_penalty, bool create_visualization,
                                      bool sparsify_errors, int sparsify_base_degree,
                                      int sparsify_max_degree, int sparsify_reactivate_limit,
                                      py::object num_det_orders, py::object det_order_method,
                                      py::object seed) {
  TesseractConfig config;
  config.dem = std::move(dem);
  config.det_beam = det_beam;
  config.beam_climbing = beam_climbing;
  config.no_revisit_dets = no_revisit_dets;
  config.verbose = verbose;
  config.merge_errors = merge_errors;
  config.pqlimit = pqlimit;
  std::vector<std::vector<size_t>> literal_orders;
  if (!det_orders.is_none()) {
    literal_orders = py::cast<std::vector<std::vector<size_t>>>(det_orders);
  }
  const bool generation_was_configured =
      !num_det_orders.is_none() || !det_order_method.is_none() || !seed.is_none();
  if (!literal_orders.empty() && generation_was_configured) {
    throw std::invalid_argument(
        "det_orders cannot be combined with num_det_orders, det_order_method, or seed.");
  }
  if (!literal_orders.empty()) {
    config.detector_orders = make_literal_detector_orders(std::move(literal_orders));
  } else {
    const uint64_t parsed_count =
        num_det_orders.is_none() ? 20 : parse_nonnegative_integer(num_det_orders, "num_det_orders");
    if (parsed_count == 0 || parsed_count > std::numeric_limits<size_t>::max()) {
      throw std::invalid_argument("num_det_orders must be at least 1 and fit in size_t.");
    }
    const size_t count = static_cast<size_t>(parsed_count);
    const DetectorOrder::Method method = det_order_method.is_none()
                                             ? DetectorOrder::Method::Index
                                             : py::cast<DetectorOrder::Method>(det_order_method);
    const uint64_t order_seed = seed.is_none() ? 2384753 : parse_nonnegative_integer(seed, "seed");
    config.detector_orders = make_detector_orders(count, method, order_seed);
  }
  config.det_penalty = det_penalty;
  config.create_visualization = create_visualization;
  config.sparsify_errors = sparsify_errors;
  config.sparsify_base_degree = sparsify_base_degree;
  config.sparsify_max_degree = sparsify_max_degree;
  config.sparsify_reactivate_limit = sparsify_reactivate_limit;
  return config;
}

std::vector<std::vector<size_t>> get_detector_orders(const TesseractConfig& config) {
  auto orders = config.detector_orders;
  resolve_detector_orders(orders, config.dem);

  std::vector<std::vector<size_t>> result;
  result.reserve(orders.size());
  for (const DetectorOrder& order : orders) {
    result.push_back(order.get_order());
  }
  return result;
}

void set_detector_orders(TesseractConfig& config,
                         std::vector<std::vector<size_t>> detector_orders) {
  config.detector_orders = detector_orders.empty()
                               ? make_detector_orders(20, DetectorOrder::Method::Index, 2384753)
                               : make_literal_detector_orders(std::move(detector_orders));
}

TesseractConfig tesseract_config_maker_no_dem(
    int det_beam = INF_DET_BEAM, bool beam_climbing = false, bool no_revisit_dets = false,
    bool verbose = false, bool merge_errors = true,
    size_t pqlimit = std::numeric_limits<size_t>::max(), py::object det_orders = py::none(),
    double det_penalty = 0.0, bool create_visualization = false, bool sparsify_errors = false,
    int sparsify_base_degree = -1, int sparsify_max_degree = -1, int sparsify_reactivate_limit = -1,
    py::object num_det_orders = py::none(), py::object det_order_method = py::none(),
    py::object seed = py::none()) {
  return make_tesseract_config(
      stim::DetectorErrorModel(), det_beam, beam_climbing, no_revisit_dets, verbose, merge_errors,
      pqlimit, std::move(det_orders), det_penalty, create_visualization, sparsify_errors,
      sparsify_base_degree, sparsify_max_degree, sparsify_reactivate_limit,
      std::move(num_det_orders), std::move(det_order_method), std::move(seed));
}

TesseractConfig tesseract_config_maker(
    py::object dem, int det_beam = INF_DET_BEAM, bool beam_climbing = false,
    bool no_revisit_dets = false, bool verbose = false, bool merge_errors = true,
    size_t pqlimit = std::numeric_limits<size_t>::max(), py::object det_orders = py::none(),
    double det_penalty = 0.0, bool create_visualization = false, bool sparsify_errors = false,
    int sparsify_base_degree = -1, int sparsify_max_degree = -1, int sparsify_reactivate_limit = -1,
    py::object num_det_orders = py::none(), py::object det_order_method = py::none(),
    py::object seed = py::none()) {
  return make_tesseract_config(
      parse_py_object<stim::DetectorErrorModel>(dem), det_beam, beam_climbing, no_revisit_dets,
      verbose, merge_errors, pqlimit, std::move(det_orders), det_penalty, create_visualization,
      sparsify_errors, sparsify_base_degree, sparsify_max_degree, sparsify_reactivate_limit,
      std::move(num_det_orders), std::move(det_order_method), std::move(seed));
}

};  // namespace
void add_tesseract_module(py::module& root) {
  auto m = root.def_submodule("tesseract", "Module containing the tesseract algorithm");

  m.attr("INF_DET_BEAM") = INF_DET_BEAM;
  m.doc() = "A sentinel value indicating an infinite beam size for the decoder.";
  m.def("suggest_sparsify_reactivate_limit", &suggest_sparsify_reactivate_limit,
        py::arg("num_detectors"), py::arg("sparsify_base_degree"),
        "Returns the suggested number of optional high-degree errors to reactivate per shot.");

  auto py_tesseract_config = py::class_<TesseractConfig>(m, "TesseractConfig", R"pbdoc(
        Configuration object for the `TesseractDecoder`.

        This class holds all the parameters needed to initialize and configure a
        Tesseract decoder instance.
    )pbdoc");
  auto py_tesseract_decoder = py::class_<TesseractDecoder>(m, "TesseractDecoder", R"pbdoc(
        A class that implements the Tesseract decoding algorithm.

        It can decode syndromes from a `stim.DetectorErrorModel` to predict
        which observables have been flipped.
  )pbdoc");

  // Both Python constructor overloads use the established Python defaults,
  // including 20 generated Index orders. The native C++ config has its own
  // single-order default.
  py_tesseract_config
      .def(py::init(&tesseract_config_maker_no_dem), py::arg("det_beam") = 5,
           py::arg("beam_climbing") = false, py::arg("no_revisit_dets") = true,
           py::arg("verbose") = false, py::arg("merge_errors") = true, py::arg("pqlimit") = 200000,
           py::arg("det_orders") = py::none(), py::arg("det_penalty") = 0.0,
           py::arg("create_visualization") = false, py::arg("sparsify_errors") = false,
           py::arg("sparsify_base_degree") = -1, py::arg("sparsify_max_degree") = -1,
           py::arg("sparsify_reactivate_limit") = -1, py::arg("num_det_orders") = py::none(),
           py::arg("det_order_method") = py::none(), py::arg("seed") = py::none(),
           R"pbdoc(
             The constructor for the `TesseractConfig` class without a `dem` argument.
             This creates an empty `DetectorErrorModel` by default.

             Parameters
             ----------
             det_beam : int, default=INF_DET_BEAM
                 Beam cutoff that specifies the maximum number of detection events a search state can have.
             beam_climbing : bool, default=False
                 If True, enables a beam climbing heuristic.
             no_revisit_dets : bool, default=False
                 If True, prevents the decoder from revisiting a syndrome pattern more than once.
             
             verbose : bool, default=False
                 If True, enables verbose logging from the decoder.
              merge_errors : bool, default=True
                 If True, merges error channels that have identical syndrome patterns.
              pqlimit : int, default=max_size_t
                 The maximum size of the priority queue.
              det_orders : list[list[int]] | None, default=None
                 Nonempty detector traversal permutations to use for decoding. Each inner list
                 gives detector IDs in traversal order and must contain every detector
                 exactly once. Nonempty literal orders cannot be combined with
                 generated-order options.
              det_penalty : float, default=0.0
                 A penalty value added to the cost of each detector visited.
              create_visualization: bool, default=False
                 Whether to record the information needed to create a visualization or not.
             sparsify_errors: bool, default=False
                 If True, enables per-shot sparse error activation.
             sparsify_base_degree: int, default=-1
                 Positive maximum detector degree for mandatory errors.
             sparsify_max_degree: int, default=-1
                 Maximum detector degree for optional errors.
             sparsify_reactivate_limit: int, default=-1
                 Maximum number of optional errors to reactivate per shot. Use -1 for heuristic default.
             num_det_orders: int | None, default=None
                 Number of generated orders. Defaults to 20 when no literal orders are supplied.
             det_order_method: DetectorOrderMethod | None, default=None
                 Method for generated orders. Defaults to Index.
             seed: int | None, default=None
                 Seed for generated orders. Defaults to 2384753.
             )pbdoc")
      .def(py::init(&tesseract_config_maker), py::arg("dem"), py::arg("det_beam") = 5,
           py::arg("beam_climbing") = false, py::arg("no_revisit_dets") = true,
           py::arg("verbose") = false, py::arg("merge_errors") = true, py::arg("pqlimit") = 200000,
           py::arg("det_orders") = py::none(), py::arg("det_penalty") = 0.0,
           py::arg("create_visualization") = false, py::arg("sparsify_errors") = false,
           py::arg("sparsify_base_degree") = -1, py::arg("sparsify_max_degree") = -1,
           py::arg("sparsify_reactivate_limit") = -1, py::arg("num_det_orders") = py::none(),
           py::arg("det_order_method") = py::none(), py::arg("seed") = py::none(),
           R"pbdoc(
            The constructor for the `TesseractConfig` class.

            Parameters
            ----------
            dem : stim.DetectorErrorModel
                The detector error model to be decoded.
            det_beam : int, default=INF_DET_BEAM
                Beam cutoff that specifies the maximum number of detection events a search state can have.
            beam_climbing : bool, default=False
                If True, enables a beam climbing heuristic.
            no_revisit_dets : bool, default=False
                If True, prevents the decoder from revisiting a syndrome pattern more than once.
            
            verbose : bool, default=False
                If True, enables verbose logging from the decoder.
             merge_errors : bool, default=True
                If True, merges error channels that have identical syndrome patterns.
            pqlimit : int, default=max_size_t
                The maximum size of the priority queue.
            det_orders : list[list[int]] | None, default=None
                Nonempty detector traversal permutations to use for decoding. Each inner list
                gives detector IDs in traversal order and must contain every detector
                exactly once. Nonempty literal orders cannot be combined with
                generated-order options.
            det_penalty : float, default=0.0
                A penalty value added to the cost of each detector visited.
            create_visualization: bool, default=False
                Whether to record the information needed to create a visualization or not.
            sparsify_errors: bool, default=False
                If True, enables per-shot sparse error activation.
            sparsify_base_degree: int, default=-1
                Positive maximum detector degree for mandatory errors.
            sparsify_max_degree: int, default=-1
                Maximum detector degree for optional errors.
            sparsify_reactivate_limit: int, default=-1
                Maximum number of optional errors to reactivate per shot. Use -1 for heuristic default.
            num_det_orders: int | None, default=None
                Number of generated orders. Defaults to 20 when no literal orders are supplied.
            det_order_method: DetectorOrderMethod | None, default=None
                Method for generated orders. Defaults to Index.
            seed: int | None, default=None
                Seed for generated orders. Defaults to 2384753.
           )pbdoc")
      .def_property("dem", &dem_getter<TesseractConfig>, &dem_setter<TesseractConfig>,
                    "The `stim.DetectorErrorModel` that defines the error channels and detectors.")
      .def_readwrite("det_beam", &TesseractConfig::det_beam,
                     "Beam cutoff argument for the beam search.")
      .def_readwrite("beam_climbing", &TesseractConfig::beam_climbing,
                     "Whether to use a beam climbing heuristic.")
      .def_readwrite("no_revisit_dets", &TesseractConfig::no_revisit_dets,
                     "Whether to prevent revisiting the same syndrome patterns during decoding.")

      .def_readwrite("verbose", &TesseractConfig::verbose,
                     "If True, the decoder will print verbose output.")
      .def_readwrite("merge_errors", &TesseractConfig::merge_errors,
                     "If True, merges error channels that have identical syndrome patterns.")
      .def_readwrite("pqlimit", &TesseractConfig::pqlimit,
                     "The maximum size of the priority queue.")
      .def_property("det_orders", &get_detector_orders, &set_detector_orders,
                    "Detector-ID permutations in traversal order: order[position] = detector_id.")
      .def_readwrite("det_penalty", &TesseractConfig::det_penalty,
                     "The penalty cost added for each detector.")
      .def_readwrite("create_visualization", &TesseractConfig::create_visualization,
                     "If True, records necessary information to create a visualization.")
      .def_readwrite("sparsify_errors", &TesseractConfig::sparsify_errors,
                     "If True, enables per-shot sparse error activation.")
      .def_readwrite("sparsify_base_degree", &TesseractConfig::sparsify_base_degree,
                     "Maximum detector degree for mandatory errors.")
      .def_readwrite("sparsify_max_degree", &TesseractConfig::sparsify_max_degree,
                     "Maximum detector degree for optional errors.")
      .def_readwrite("sparsify_reactivate_limit", &TesseractConfig::sparsify_reactivate_limit,
                     "Maximum number of optional errors to reactivate per shot. Use -1 for "
                     "heuristic default.")
      .def("__str__", &TesseractConfig::str)
      .def("compile_decoder", &_compile_tesseract_decoder_helper,
           py::return_value_policy::take_ownership,
           R"pbdoc(
          Compiles the configuration into a new `TesseractDecoder` instance.

          Returns
          -------
          TesseractDecoder
              A new `TesseractDecoder` instance configured with the current
              settings.
      )pbdoc")
      .def(
          "compile_decoder_for_dem",
          [](TesseractConfig& self, py::object dem) {
            self.dem = parse_py_object<stim::DetectorErrorModel>(dem);
            return std::make_unique<TesseractDecoder>(self);
          },
          py::arg("dem"), py::return_value_policy::take_ownership, R"pbdoc(
            Compiles the configuration into a new `TesseractDecoder` instance
            for a given `dem` object.

            Parameters
            ----------
            dem : stim.DetectorErrorModel
                The detector error model to use for the decoder.

            Returns
            -------
            TesseractDecoder
                A new `TesseractDecoder` instance configured with the
                provided `dem` and the other settings from this
                `TesseractConfig` object.
            )pbdoc");

  py_tesseract_decoder
      .def(py::init<TesseractConfig>(), py::arg("config"), R"pbdoc(
        The constructor for the `TesseractDecoder` class.

        Parameters
        ----------
        config : TesseractConfig
            The configuration object for the decoder.
      )pbdoc")
      .def(
          "decode_to_errors",
          [](TesseractDecoder& self, const py::array_t<bool>& syndrome) {
            if ((size_t)syndrome.size() != self.num_detectors) {
              std::string msg = "Syndrome array size (" + std::to_string(syndrome.size()) +
                                ") does not match the number of detectors in the decoder (" +
                                std::to_string(self.num_detectors) + ").";
              throw std::invalid_argument(msg);
            }

            std::vector<uint64_t> detections;
            auto syndrome_unchecked = syndrome.unchecked<1>();
            for (size_t i = 0; i < (size_t)syndrome_unchecked.size(); ++i) {
              if (syndrome_unchecked(i)) {
                detections.push_back(i);
              }
            }
            self.decode_to_errors(detections);
            return self.predicted_errors_buffer;
          },
          py::arg("syndrome"),
          py::call_guard<py::scoped_ostream_redirect, py::scoped_estream_redirect>(),
          R"pbdoc(
            Decodes a single shot to a list of error indices.

            Parameters
            ----------
            syndrome : np.ndarray
                A 1D NumPy array of booleans representing the detector outcomes for a single shot.
                The length of the array should match the number of detectors in the DEM.

            Returns
            -------
            list[int]
                A list of predicted error indices from the original flattened DEM.
          )pbdoc")
      .def(
          "decode_to_errors",
          [](TesseractDecoder& self, const py::array_t<bool>& syndrome, size_t det_order,
             size_t det_beam) {
            if ((size_t)syndrome.size() != self.num_detectors) {
              std::string msg = "Syndrome array size (" + std::to_string(syndrome.size()) +
                                ") does not match the number of detectors in the decoder (" +
                                std::to_string(self.num_detectors) + ").";
              throw std::invalid_argument(msg);
            }

            std::vector<uint64_t> detections;
            auto syndrome_unchecked = syndrome.unchecked<1>();
            for (size_t i = 0; i < (size_t)syndrome_unchecked.size(); ++i) {
              if (syndrome_unchecked(i)) {
                detections.push_back(i);
              }
            }
            self.decode_to_errors(detections, det_order, det_beam);
            return self.predicted_errors_buffer;
          },
          py::arg("syndrome"), py::arg("det_order"), py::arg("det_beam"),
          py::call_guard<py::scoped_ostream_redirect, py::scoped_estream_redirect>(),
          R"pbdoc(
            Decodes a single shot using a specific detector ordering and beam size.

            Parameters
            ----------
            syndrome : np.ndarray
                A 1D NumPy array of booleans representing the detector outcomes for a single shot.
                The length of the array should match the number of detectors in the DEM.
            det_order : int
                The index of the detector ordering to use.
            det_beam : int
                The beam size to use during the decoding.

            Returns
            -------
            list[int]
                A list of predicted error indices from the original flattened DEM.
          )pbdoc")
      .def(
          "get_observables_from_errors",
          [](TesseractDecoder& self, const std::vector<size_t>& predicted_errors) {
            std::vector<bool> result(self.num_observables, false);
            for (int obs_index : self.get_flipped_observables(predicted_errors)) {
              result[obs_index] = result[obs_index] ^ true;
            }
            return result;
          },
          py::arg("predicted_errors"), R"pbdoc(
            Converts a list of predicted error indices into a list of
            flipped logical observables.

            Parameters
            ----------
            predicted_errors : list[int]
                A list of integers representing error indices from the original flattened DEM.

            Returns
            -------
            list[bool]
                A list of booleans, where each boolean corresponds to a
                logical observable and is `True` if the observable was flipped.
           )pbdoc")
      .def("cost_from_errors", &TesseractDecoder::cost_from_errors, py::arg("predicted_errors"),
           R"pbdoc(
            Calculates the sum of the likelihood costs of the predicted errors.
            The likelihood cost of an error with probability p is log((1 - p) / p).

            Parameters
            ----------
            predicted_errors : list[int]
                A list of integers representing error indices from the original flattened DEM.

            Returns
            -------
            float
                A float representing the sum of the likelihood costs of the
                predicted errors.
           )pbdoc")
      .def(
          "decode_from_detection_events",
          [](TesseractDecoder& self, const std::vector<uint64_t>& detections) {
            std::vector<char> result(self.num_observables, false);
            self.decode(detections);
            for (int obs_index : self.get_flipped_observables(self.predicted_errors_buffer)) {
              result[obs_index] = result[obs_index] ^ true;
            }
            return py::array(py::dtype::of<bool>(), result.size(), result.data());
          },
          py::arg("detections"),
          py::call_guard<py::scoped_ostream_redirect, py::scoped_estream_redirect>(),
          R"pbdoc(
          Decodes a single shot from a list of detection events.

          Parameters
          ----------
          detections : list[int]
              A list of indices corresponding to the detectors that were
              fired. This input represents a single measurement shot.

          Returns
          -------
          np.ndarray
              A 1D NumPy array of booleans. Each boolean value indicates whether the
              decoder predicts that the corresponding logical observable has been flipped.
      )pbdoc")
      .def(
          "decode",
          [](TesseractDecoder& self, const py::array_t<bool>& syndrome) {
            if ((size_t)syndrome.size() != self.num_detectors) {
              std::string msg = "Syndrome array size (" + std::to_string(syndrome.size()) +
                                ") does not match the number of detectors in the decoder (" +
                                std::to_string(self.num_detectors) + ").";
              throw std::invalid_argument(msg);
            }

            std::vector<uint64_t> detections;
            auto syndrome_unchecked = syndrome.unchecked<1>();
            for (size_t i = 0; i < (size_t)syndrome_unchecked.size(); ++i) {
              if (syndrome_unchecked(i)) {
                detections.push_back(i);
              }
            }
            self.decode(detections);
            // Note: `std::vector<bool>` is a special C++ template that does not
            // provide a contiguous memory block, which is required by `pybind11`
            // for direct NumPy array creation. Therefore, I use `std::vector<char>`
            // instead to ensure compatibility with `py::array`.
            std::vector<char> result(self.num_observables, 0);
            for (int obs_index : self.get_flipped_observables(self.predicted_errors_buffer)) {
              result[obs_index] = result[obs_index] ^ true;
            }
            return py::array(py::dtype::of<bool>(), result.size(), result.data());
          },
          py::arg("syndrome"),
          py::call_guard<py::scoped_ostream_redirect, py::scoped_estream_redirect>(),
          R"pbdoc(
        Decodes a single shot.

        Parameters
        ----------
        syndrome : np.ndarray
            A 1D NumPy array of booleans representing the detector outcomes for a single shot.
            The length of the array should match the number of detectors in the DEM.

        Returns
        -------
        np.ndarray
            A 1D NumPy array of booleans indicating which observables are flipped.
            The length of the array matches the number of observables.
    )pbdoc")
      .def(
          "decode_batch",
          [](TesseractDecoder& self, const py::array_t<bool>& syndromes) {
            // Check the dimensions of the `syndromes` argument.
            if (syndromes.ndim() != 2) {
              throw std::runtime_error("Input syndromes must be a 2D NumPy array.");
            }

            // Retrieve the number of shots, detectors and the syndrome patterns.
            auto syndromes_unchecked = syndromes.unchecked<2>();
            size_t num_shots = syndromes_unchecked.shape(0);
            size_t num_detectors = syndromes_unchecked.shape(1);

            if (num_detectors != self.num_detectors) {
              std::string msg = "The number of detectors in the input array (" +
                                std::to_string(num_detectors) +
                                ") does not match the number of detectors in the decoder (" +
                                std::to_string(self.num_detectors) + ").";
              throw std::invalid_argument(msg);
            }

            // Allocate the result array.
            py::array_t<bool> result({num_shots, self.num_observables});
            result.attr("fill")(0);
            auto result_unchecked = result.mutable_unchecked<2>();

            // Process and decode each shot. This touches no Python objects, so release the GIL
            // meanwhile to let other Python threads run.
            {
              py::gil_scoped_release release;
              for (size_t i = 0; i < num_shots; ++i) {
                std::vector<uint64_t> detections;
                for (size_t j = 0; j < num_detectors; ++j) {
                  if (syndromes_unchecked(i, j)) {
                    detections.push_back(j);
                  }
                }
                self.decode(detections);

                // Collect results for the current shot being decoded.
                for (int obs_index : self.get_flipped_observables(self.predicted_errors_buffer)) {
                  result_unchecked(i, obs_index) ^= 1;
                }
              }
            }

            return result;
          },
          py::arg("syndromes"),
          R"pbdoc(
        Decodes a batch of shots.

        Releases the GIL while decoding, so that other Python threads can run meanwhile
        (they must not use this decoder).

        Parameters
        ----------
        syndromes : np.ndarray
            A 2D NumPy array of booleans where each row represents a single shot's
            detector outcomes. The shape should be (num_shots, num_detectors): each shot has
            a new array with num_detectors size.

        Returns
        -------
        np.ndarray
            A 2D NumPy array of booleans where each row corresponds to a shot and
            that shot specifies which logical observables are flipped. The shape is
            (num_shots, num_observables).
    )pbdoc")
      .def(
          "decode_batch_to_error_counts",
          [](TesseractDecoder& self, const py::array& syndromes, bool bit_packed) {
            if (syndromes.ndim() != 2) {
              throw std::invalid_argument("Input syndromes must be a 2D NumPy array.");
            }
            size_t row_size = syndromes.shape(1);
            size_t expected_row_size =
                bit_packed ? (self.num_detectors + 7) / 8 : self.num_detectors;
            if (row_size != expected_row_size) {
              throw std::invalid_argument("Each syndrome row must have " +
                                          std::to_string(expected_row_size) +
                                          (bit_packed ? " bytes" : " entries") + " for " +
                                          std::to_string(self.num_detectors) + " detectors, got " +
                                          std::to_string(row_size) + ".");
            }

            py::array_t<int64_t> error_counts(
                static_cast<py::ssize_t>(self.dem_error_to_error.size()));
            int64_t* counts = error_counts.mutable_data();
            std::fill(counts, counts + error_counts.size(), 0);
            int64_t num_low_confidence = 0;

            // Decodes every row; `fired(row, j)` reports whether detector `j` fired. Called
            // without the GIL, so it must not use the Python C API.
            auto count_errors = [&](size_t num_shots, auto fired) {
              std::vector<uint64_t> detections;
              for (size_t i = 0; i < num_shots; ++i) {
                detections.clear();
                for (size_t d = 0; d < self.num_detectors; ++d) {
                  if (fired(i, d)) {
                    detections.push_back(d);
                  }
                }
                self.decode_to_errors(detections);
                if (self.low_confidence_flag) {
                  ++num_low_confidence;
                  continue;
                }
                for (size_t dem_error_index : self.predicted_errors_buffer) {
                  ++counts[dem_error_index];
                }
              }
            };

            // Converting (if needed) and taking unchecked views happens with the GIL held; the
            // converted arrays stay alive until the end of the scope.
            if (bit_packed) {
              auto packed = py::array_t<uint8_t>(syndromes);
              auto rows = packed.unchecked<2>();
              py::gil_scoped_release release;
              count_errors(rows.shape(0),
                           [&](size_t i, size_t d) { return (rows(i, d / 8) >> (d % 8)) & 1; });
            } else {
              auto unpacked = py::array_t<bool>(syndromes);
              auto rows = unpacked.unchecked<2>();
              py::gil_scoped_release release;
              count_errors(rows.shape(0), [&](size_t i, size_t d) { return rows(i, d); });
            }
            return py::make_tuple(error_counts, num_low_confidence);
          },
          py::arg("syndromes"), py::arg("bit_packed") = false,
          R"pbdoc(
        Decodes a batch of shots and counts how often each error is predicted.

        This is equivalent to calling `decode_to_errors` on every shot and counting
        the predicted errors of the shots that are not low confidence, but runs the
        loop in C++ without holding the GIL. A single decoder must not be used from
        several threads at once; use one decoder per thread.

        Parameters
        ----------
        syndromes : np.ndarray
            Detection events of the shots. With `bit_packed=False`, a 2D array of
            booleans of shape (num_shots, num_detectors). With `bit_packed=True`, a
            2D uint8 array of shape (num_shots, ceil(num_detectors / 8)) with
            little-endian bit order within each byte, as produced by
            `stim.CompiledDetectorSampler.sample(bit_packed=True)`. Bits beyond
            num_detectors are ignored.
        bit_packed : bool
            Whether `syndromes` is bit-packed.

        Returns
        -------
        tuple[np.ndarray, int]
            `(error_counts, num_low_confidence)`. `error_counts` is an int64 array
            with one entry per error of the flattened DEM: the number of shots,
            excluding low-confidence shots, in which the decoder predicts that
            error. `num_low_confidence` is the number of low-confidence shots.
    )pbdoc")
      .def_readwrite("config", &TesseractDecoder::config,
                     "The configuration used to create this decoder.")
      .def_readwrite("low_confidence_flag", &TesseractDecoder::low_confidence_flag,
                     "A flag indicating if the decoder's prediction has low confidence.")
      .def_readwrite(
          "predicted_errors_buffer", &TesseractDecoder::predicted_errors_buffer,
          "A buffer containing the predicted errors from the most recent decode operation.")
      .def_readwrite("errors", &TesseractDecoder::errors,
                     "The list of all errors in the detector error model.")
      .def_readwrite("num_observables", &TesseractDecoder::num_observables,
                     "The total number of logical observables in the detector error model.")
      .def_readwrite("num_detectors", &TesseractDecoder::num_detectors,
                     "The total number of detectors in the detector error model.")
      .def_readonly("visualizer", &TesseractDecoder::visualizer,
                    "An object that can (if config.create_visualization=True) be used to generate "
                    "a visualization of the algorithm.");
}

}  // namespace tesseract_decoder

#endif
