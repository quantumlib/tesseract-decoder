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

#include "tesseract.h"

#include <algorithm>
#include <boost/functional/hash.hpp>  // For boost::hash_range
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <utility>

namespace {

template <typename Callback>
class ScopeExit {
 public:
  explicit ScopeExit(Callback callback) : callback(std::move(callback)) {}
  ScopeExit(const ScopeExit&) = delete;
  ScopeExit& operator=(const ScopeExit&) = delete;
  ~ScopeExit() noexcept {
    callback();
  }

 private:
  Callback callback;
};

template <typename T>
std::ostream& operator<<(std::ostream& os, const std::vector<T>& vec) {
  os << "[";
  bool is_first = true;
  for (const auto& x : vec) {
    if (!is_first) {
      os << ", ";
    }
    is_first = false;
    os << x;
  }
  return os << "]";
}

int suggest_sparsify_reactivate_limit_capped(size_t num_detectors, int sparsify_base_degree,
                                             int max_limit) {
  if (sparsify_base_degree < 0) {
    throw std::invalid_argument("sparsify_base_degree must be >= 0.");
  }
  if (num_detectors == 0 || max_limit <= 0) {
    return 0;
  }
  double exponent = static_cast<double>(sparsify_base_degree) - 2.0;
  double max_result = static_cast<double>(max_limit);
  double log_result =
      exponent * std::log(4.5) - std::log(3.0) + std::log(static_cast<double>(num_detectors));
  if (!std::isfinite(log_result) || log_result >= std::log(max_result)) {
    return max_limit;
  }
  double result = std::exp(log_result);
  if (!std::isfinite(result)) {
    return max_limit;
  }
  double rounded = std::round(result);
  if (rounded >= max_result) {
    return max_limit;
  }
  return static_cast<int>(rounded);
}

};  // namespace

namespace std {
template <>
struct hash<boost::dynamic_bitset<>> {
  size_t operator()(const boost::dynamic_bitset<>& bs) const {
    // Delegate to Boost's internal hash_value for dynamic_bitset
    // This is the correct and most efficient way.
    return boost::hash_value(bs);
  }
};
}  // namespace std

namespace tesseract_decoder {

std::string TesseractConfig::str() {
  auto& config = *this;
  std::stringstream ss;
  ss << "TesseractConfig(";
  ss << "dem=DetectorErrorModel_Object" << ", ";
  ss << "det_beam=" << config.det_beam << ", ";
  ss << "no_revisit_dets=" << config.no_revisit_dets << ", ";

  ss << "verbose=" << config.verbose << ", ";
  ss << "merge_errors=" << config.merge_errors << ", ";
  ss << "pqlimit=" << config.pqlimit << ", ";
  ss << "num_detector_orders=" << config.detector_orders.size() << ", ";
  ss << "det_penalty=" << config.det_penalty << ", ";
  ss << "create_visualization=" << config.create_visualization;
  ss << ")";
  return ss.str();
}

int suggest_sparsify_reactivate_limit(size_t num_detectors, int sparsify_base_degree) {
  return suggest_sparsify_reactivate_limit_capped(num_detectors, sparsify_base_degree,
                                                  std::numeric_limits<int>::max());
}

std::string Node::str() {
  std::stringstream ss;
  auto& self = *this;
  ss << "Node(";
  ss << "error_chain_idx=" << self.error_chain_idx << ", ";
  ss << "cost=" << self.cost << ", ";
  ss << "num_dets=" << self.num_dets << ", ";
  return ss.str();
}

bool Node::operator>(const Node& other) const {
  return cost > other.cost || (cost == other.cost && num_dets < other.num_dets);
}

double TesseractDecoder::get_detcost(
    size_t d, const std::vector<DetectorCostTuple>& detector_cost_tuples) const {
  return get_detcost(d, detector_cost_tuples, d2e);
}

double TesseractDecoder::get_detcost(size_t d,
                                     const std::vector<DetectorCostTuple>& detector_cost_tuples,
                                     const std::vector<std::vector<int>>& active_d2e) const {
  double min_cost = INF;
  uint32_t min_det_cost_det_count = std::numeric_limits<uint32_t>::max();
  double error_cost;
  ErrorCost ec;
  DetectorCostTuple dct;

  for (int ei : active_d2e[d]) {
    ec = error_costs[ei];
    if (ec.likelihood_cost * min_det_cost_det_count >= min_cost * ec.num_detectors) break;

    dct = detector_cost_tuples[ei];
    if (!dct.error_blocked) {
      error_cost = ec.likelihood_cost;
      if (error_cost * min_det_cost_det_count < min_cost * dct.detectors_count) {
        min_cost = error_cost;
        min_det_cost_det_count = dct.detectors_count;
      }
    }
  }

  return (min_cost / min_det_cost_det_count) + config.det_penalty;
}

TesseractDecoder::TesseractDecoder(TesseractConfig config_) : config(std::move(config_)) {
  if (config.detector_orders.empty()) {
    throw std::invalid_argument("At least one detector order is required.");
  }
  config.dem = common::flatten(config.dem);

  std::vector<size_t> dem_error_map(config.dem.count_errors());
  std::iota(dem_error_map.begin(), dem_error_map.end(), 0);

  if (config.merge_errors) {
    std::vector<size_t> merge_map;
    config.dem = common::merge_indistinguishable_errors(config.dem, merge_map);
    common::chain_error_maps(dem_error_map, merge_map);
  }

  std::vector<size_t> nonzero_map;
  config.dem = common::remove_zero_probability_errors(config.dem, nonzero_map);
  common::chain_error_maps(dem_error_map, nonzero_map);

  dem_error_to_error = std::move(dem_error_map);
  error_to_dem_error = common::invert_error_map(dem_error_to_error, config.dem.count_errors());

  resolve_detector_orders(config.detector_orders, config.dem);
  errors = get_errors_from_dem(config.dem);
  if (config.verbose) {
    for (auto& error : errors) {
      std::cout << error.str() << "\n";
    }
    std::cout << std::flush;
  }
  num_detectors = config.dem.count_detectors();
  num_errors = config.dem.count_errors();
  num_observables = config.dem.count_observables();
  initialize_structures(config.dem.count_detectors());
  if (config.create_visualization) {
    auto detectors = get_detector_coords(config.dem);
    visualizer.add_detector_coords(detectors);
    visualizer.add_errors(errors);
  }
}

TesseractDecoder::~TesseractDecoder() = default;

size_t TesseractDecoder::error_count() const {
  return errors.size();
}

const common::Symptom& TesseractDecoder::error_symptom(size_t error_index) const {
  return errors.at(error_index).symptom;
}

double TesseractDecoder::error_probability(size_t error_index) const {
  return errors.at(error_index).get_probability();
}

size_t TesseractDecoder::dem_error_index(size_t error_index) const {
  return error_to_dem_error.at(error_index);
}

size_t TesseractDecoder::retained_error_index(size_t dem_error_index) const {
  if (dem_error_index >= dem_error_to_error.size()) {
    throw std::out_of_range("DEM error index " + std::to_string(dem_error_index) +
                            " is out of range for " + std::to_string(dem_error_to_error.size()) +
                            " DEM errors.");
  }
  size_t error_index = dem_error_to_error[dem_error_index];
  if (error_index == std::numeric_limits<size_t>::max()) {
    throw std::invalid_argument("DEM error index " + std::to_string(dem_error_index) +
                                " was removed from the decoder.");
  }
  return error_index;
}

std::vector<size_t> TesseractDecoder::collect_affected_detectors(
    const std::vector<size_t>& modified_error_indices) const {
  for (size_t error_index : modified_error_indices) {
    if (error_index >= errors.size()) {
      throw std::out_of_range("Modified error index " + std::to_string(error_index) +
                              " is out of range for " + std::to_string(errors.size()) +
                              " decoder errors.");
    }
  }

  std::vector<uint8_t> affected(d2e.size());
  std::vector<size_t> affected_detectors;
  for (size_t error_index : modified_error_indices) {
    for (int detector : edets[error_index]) {
      if (!affected[detector]) {
        affected[detector] = true;
        affected_detectors.push_back(detector);
      }
    }
  }
  return affected_detectors;
}

void TesseractDecoder::update_internal_costs(const std::vector<size_t>& modified_error_indices,
                                             const std::vector<size_t>& affected_detectors) {
  for (size_t ei : modified_error_indices) {
    double min_cost = errors[ei].symptom.detectors.empty()
                          ? errors[ei].likelihood_cost
                          : errors[ei].likelihood_cost / errors[ei].symptom.detectors.size();
    error_costs[ei] = {errors[ei].likelihood_cost, min_cost, errors[ei].symptom.detectors.size()};
  }

  sparse_d2e_needs_full_rebuild = true;
  for (size_t detector : affected_detectors) {
    std::sort(d2e[detector].begin(), d2e[detector].end(), [this](size_t idx_a, size_t idx_b) {
      return error_costs[idx_a].min_cost < error_costs[idx_b].min_cost ||
             (error_costs[idx_a].min_cost == error_costs[idx_b].min_cost && idx_a < idx_b);
    });
  }
}

TesseractDecoder::ErrorProbabilityRollback TesseractDecoder::apply_error_probability_updates(
    const std::vector<ErrorProbabilityUpdate>& probability_updates) {
  std::vector<size_t> error_indices;
  error_indices.reserve(probability_updates.size());
  for (const auto& update : probability_updates) {
    if (!std::isfinite(update.probability) || update.probability <= 0 || update.probability >= 1) {
      throw std::invalid_argument("Error probability must be finite and between 0 and 1.");
    }
    error_indices.push_back(retained_error_index(update.dem_error_index));
  }

  ErrorProbabilityRollback rollback;
  rollback.previous_likelihood_costs.reserve(probability_updates.size());
  rollback.modified_error_indices.reserve(probability_updates.size());
  std::vector<uint8_t> modified(errors.size());
  for (size_t k = 0; k < probability_updates.size(); ++k) {
    size_t error_index = error_indices[k];
    if (!modified[error_index]) {
      rollback.previous_likelihood_costs.emplace_back(error_index,
                                                      errors[error_index].likelihood_cost);
      rollback.modified_error_indices.push_back(error_index);
      modified[error_index] = true;
    }
  }
  rollback.affected_detectors = collect_affected_detectors(rollback.modified_error_indices);

  for (size_t k = 0; k < probability_updates.size(); ++k) {
    errors[error_indices[k]].set_with_probability(probability_updates[k].probability);
  }
  update_internal_costs(rollback.modified_error_indices, rollback.affected_detectors);
  return rollback;
}

void TesseractDecoder::restore_error_probabilities(const ErrorProbabilityRollback& rollback) {
  for (const auto& [error_index, likelihood_cost] : rollback.previous_likelihood_costs) {
    errors[error_index].likelihood_cost = likelihood_cost;
  }
  update_internal_costs(rollback.modified_error_indices, rollback.affected_detectors);
}

void TesseractDecoder::initialize_structures(size_t num_detectors) {
  d2e.resize(num_detectors);
  edets.resize(num_errors);

  for (size_t ei = 0; ei < num_errors; ++ei) {
    edets[ei] = errors[ei].symptom.detectors;
    for (int d : edets[ei]) {
      d2e[d].push_back(ei);
    }
  }

  // Initial fill of error_costs and sorting of d2e for all errors
  error_costs.reserve(errors.size());
  for (size_t i = 0; i < errors.size(); ++i) {
    double min_cost = errors[i].symptom.detectors.empty()
                          ? errors[i].likelihood_cost
                          : errors[i].likelihood_cost / errors[i].symptom.detectors.size();
    error_costs.push_back(
        {errors[i].likelihood_cost, min_cost, errors[i].symptom.detectors.size()});
  }

  for (size_t d = 0; d < num_detectors; ++d) {
    std::sort(d2e[d].begin(), d2e[d].end(), [this](size_t idx_a, size_t idx_b) {
      return error_costs[idx_a].min_cost < error_costs[idx_b].min_cost ||
             (error_costs[idx_a].min_cost == error_costs[idx_b].min_cost && idx_a < idx_b);
    });
  }

  eneighbors.resize(num_errors);

  std::vector<boost::dynamic_bitset<>> edets_bitsets(num_errors,
                                                     boost::dynamic_bitset<>(num_detectors));
  for (size_t ei = 0; ei < num_errors; ++ei) {
    for (int d : edets[ei]) {
      edets_bitsets[ei][d] = 1;
    }
  }

  for (size_t ei = 0; ei < num_errors; ++ei) {
    boost::dynamic_bitset<> neighbor_set(num_detectors, false);
    for (int d : edets[ei]) {
      for (int oei : d2e[d]) {
        // Unify detectors from neighboring errors
        neighbor_set |= edets_bitsets[oei];
      }
    }
    // Remove detectors from error's own set
    neighbor_set &= ~edets_bitsets[ei];

    for (size_t d = neighbor_set.find_first(); d != boost::dynamic_bitset<>::npos;
         d = neighbor_set.find_next(d)) {
      eneighbors[ei].push_back(d);
    }
  }

  if (config.sparsify_errors) {
    if (config.sparsify_base_degree <= 0) {
      throw std::invalid_argument(
          "sparsify_base_degree must be > 0 when sparsify_errors is enabled.");
    }
    if (config.sparsify_max_degree < -1) {
      throw std::invalid_argument("sparsify_max_degree must be >= -1.");
    }
    if (config.sparsify_reactivate_limit < -1) {
      throw std::invalid_argument("sparsify_reactivate_limit must be >= -1.");
    }
    if (config.sparsify_max_degree >= 0 &&
        config.sparsify_max_degree < config.sparsify_base_degree) {
      throw std::invalid_argument("sparsify_max_degree must be >= sparsify_base_degree.");
    }

    if (config.sparsify_reactivate_limit == -1) {
      int error_count_limit = static_cast<int>(
          std::min(num_errors, static_cast<size_t>(std::numeric_limits<int>::max())));
      config.sparsify_reactivate_limit = suggest_sparsify_reactivate_limit_capped(
          config.dem.count_detectors(), config.sparsify_base_degree, error_count_limit);
    }

    sparsify_mandatory_errors.clear();
    sparsify_optional_errors.clear();
    for (size_t ei = 0; ei < num_errors; ++ei) {
      int degree = errors[ei].symptom.detectors.size();
      if (degree <= config.sparsify_base_degree) {
        sparsify_mandatory_errors.push_back(ei);
      } else if (degree > config.sparsify_base_degree &&
                 (config.sparsify_max_degree == -1 || degree <= config.sparsify_max_degree)) {
        sparsify_optional_errors.push_back(ei);
      }
    }
    sparse_error_active.assign(num_errors, 0);
    sparsify_is_optional.assign(num_errors, 0);
    for (int ei : sparsify_mandatory_errors) {
      sparse_error_active[ei] = 1;
    }
    for (int ei : sparsify_optional_errors) {
      sparsify_is_optional[ei] = 1;
    }
    sparse_overlap.assign(num_errors, 0);
    sparse_detector_fired.assign(num_detectors, 0);
    sparse_d2e.resize(num_detectors);
    sparse_mandatory_d2e.resize(num_detectors);
    sparse_reactivated_by_detector.resize(num_detectors);
    sparse_d2e_needs_full_rebuild = true;
  }
}

void TesseractDecoder::decode_to_errors(const std::vector<uint64_t>& detections) {
  predicted_errors_buffer.clear();
  low_confidence_flag = false;
  if (detections.empty()) {
    return;
  }
  if (config.sparsify_errors) {
    build_sparse_d2e(detections);
  }
  const auto& active_d2e = config.sparsify_errors ? sparse_d2e : d2e;

  std::vector<size_t> best_errors;
  double best_cost = std::numeric_limits<double>::max();
  if (config.detector_orders.empty()) {
    throw std::runtime_error("Detector orders list must not be empty before decoding.");
  }

  if (config.beam_climbing) {
    int beam = 0;
    int order_index = 0;
    for (int trial = 0; trial < std::max(config.det_beam + 1, int(config.detector_orders.size()));
         ++trial) {
      decode_to_errors_with_graph(detections, order_index, beam, active_d2e);
      double local_cost = cost_from_errors(predicted_errors_buffer);
      if (!low_confidence_flag && local_cost < best_cost) {
        best_errors = predicted_errors_buffer;
        best_cost = local_cost;
      }
      if (config.verbose) {
        std::cout << "for detector_order " << order_index << " beam " << beam
                  << " got low confidence " << low_confidence_flag << " and cost " << local_cost
                  << " and obs_mask " << get_flipped_observables(predicted_errors_buffer)
                  << ". Best cost so far: " << best_cost << std::endl;
      }
      beam += 1;
      order_index += 1;
      beam %= (config.det_beam + 1);
      order_index %= config.detector_orders.size();
    }
  } else {
    for (size_t order_index = 0; order_index < config.detector_orders.size(); ++order_index) {
      decode_to_errors_with_graph(detections, order_index, config.det_beam, active_d2e);
      double local_cost = cost_from_errors(predicted_errors_buffer);
      if (!low_confidence_flag && local_cost < best_cost) {
        best_errors = predicted_errors_buffer;
        best_cost = local_cost;
      }
      if (config.verbose) {
        std::cout << "for detector_order " << order_index << " beam " << config.det_beam
                  << " got low confidence " << low_confidence_flag << " and cost " << local_cost
                  << " and obs_mask " << get_flipped_observables(predicted_errors_buffer)
                  << ". Best cost so far: " << best_cost << std::endl;
      }
    }
  }
  predicted_errors_buffer = best_errors;
  low_confidence_flag = best_cost == std::numeric_limits<double>::max();
}

void TesseractDecoder::flip_detectors_and_block_errors(
    size_t detector_order_index, int64_t error_chain_idx, boost::dynamic_bitset<>& detectors,
    std::vector<DetectorCostTuple>& detector_cost_tuples,
    const std::vector<std::vector<int>>& active_d2e) const {
  int64_t walker_idx = error_chain_idx;
  while (walker_idx != -1) {
    const auto& node = error_chain_arena[walker_idx];
    size_t ei = node.error_index;
    size_t min_detector = node.min_detector;

    for (int oei : active_d2e[min_detector]) {
      detector_cost_tuples[oei].error_blocked = 1;
      if (oei == ei) break;
    }

    for (int d : edets[ei]) {
      detectors[d] = !detectors[d];
    }
    walker_idx = node.parent_idx;
  }
}

void TesseractDecoder::decode_to_errors(const std::vector<uint64_t>& detections,
                                        size_t detector_order_index, size_t detector_beam) {
  if (config.sparsify_errors) {
    build_sparse_d2e(detections);
  }
  const auto& active_d2e = config.sparsify_errors ? sparse_d2e : d2e;
  decode_to_errors_with_graph(detections, detector_order_index, detector_beam, active_d2e);
}

void TesseractDecoder::decode_to_errors_with_graph(
    const std::vector<uint64_t>& detections, size_t detector_order_index, size_t detector_beam,
    const std::vector<std::vector<int>>& active_d2e) {
  const std::vector<size_t>& detector_at_position =
      config.detector_orders.at(detector_order_index).get_order();

  predicted_errors_buffer.clear();
  low_confidence_flag = false;
  error_chain_arena.clear();
  // Can technically be larger than pqlimit, but we need an initial guess on how many nodes we
  // will process from the queue. Only reserve if pqlimit is a reasonable (finite) value;
  // reserving SIZE_MAX bytes would throw std::length_error.
  if (config.pqlimit != std::numeric_limits<size_t>::max()) {
    error_chain_arena.reserve(config.pqlimit);
  }

  std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;
  std::unordered_map<size_t, std::unordered_set<boost::dynamic_bitset<>>> visited_detectors;

  boost::dynamic_bitset<> initial_detectors(num_detectors, false);
  std::vector<DetectorCostTuple> initial_detector_cost_tuples(num_errors);

  for (size_t d : detections) {
    if (d >= num_detectors) {
      throw std::runtime_error(
          "Symptom " + std::to_string(d) +
          " references a detector >= num_detectors (= " + std::to_string(num_detectors) + ").");
    }
    initial_detectors[d] = true;
    for (int ei : active_d2e[d]) {
      ++initial_detector_cost_tuples[ei].detectors_count;
    }
  }

  double initial_cost = 0;
  for (size_t d : detections) {
    initial_cost += get_detcost(d, initial_detector_cost_tuples, active_d2e);
  }

  if (initial_cost == INF) {
    low_confidence_flag = true;
    return;
  }

  size_t min_num_dets = detections.size();
  size_t max_num_dets = min_num_dets + detector_beam;

  boost::dynamic_bitset<> next_detectors;
  std::vector<DetectorCostTuple> next_detector_cost_tuples;

  pq.push({initial_cost, min_num_dets, 0, -1});
  size_t num_pq_pushed = 1;

  while (!pq.empty()) {
    const Node node = pq.top();
    pq.pop();

    if (node.num_dets > max_num_dets) continue;

    boost::dynamic_bitset<> detectors = initial_detectors;
    std::vector<DetectorCostTuple> detector_cost_tuples(num_errors);
    flip_detectors_and_block_errors(detector_order_index, node.error_chain_idx, detectors,
                                    detector_cost_tuples, active_d2e);

    if (node.num_dets == 0) {
      if (config.create_visualization) {
        visualizer.add_activated_errors(node.error_chain_idx, error_chain_arena);
        visualizer.add_activated_detectors(detectors, num_detectors);
      }
      if (config.verbose) {
        std::cout << "activated_errors = ";
        int64_t walker_idx = node.error_chain_idx;
        while (walker_idx != -1) {
          std::cout << error_chain_arena[walker_idx].error_index << ", ";
          walker_idx = error_chain_arena[walker_idx].parent_idx;
        }
        std::cout << std::endl;
        std::cout << "activated_detectors = ";
        for (size_t d = 0; d < num_detectors; ++d) {
          if (detectors[d]) {
            std::cout << d << ", ";
          }
        }
        std::cout << std::endl;
        std::cout.precision(13);
        std::cout << "Decoding complete. Cost: " << node.cost
                  << " num_pq_pushed = " << num_pq_pushed << std::endl;
      }
      predicted_errors_buffer.resize(node.depth);
      int64_t walker_idx = node.error_chain_idx;
      for (size_t i = 0; i < node.depth; ++i) {
        predicted_errors_buffer[node.depth - 1 - i] =
            error_to_dem_error[error_chain_arena[walker_idx].error_index];
        walker_idx = error_chain_arena[walker_idx].parent_idx;
      }
      return;
    }

    if (config.no_revisit_dets && !visited_detectors[node.num_dets].insert(detectors).second)
      continue;

    if (config.create_visualization) {
      visualizer.add_activated_errors(node.error_chain_idx, error_chain_arena);
      visualizer.add_activated_detectors(detectors, num_detectors);
    }
    if (config.verbose) {
      std::cout.precision(13);
      std::cout << "len(pq) = " << pq.size() << " num_pq_pushed = " << num_pq_pushed << std::endl;
      std::cout << "num_dets = " << node.num_dets << " max_num_dets = " << max_num_dets
                << " cost = " << node.cost << std::endl;
      std::cout << "activated_errors = ";
      int64_t walker_idx = node.error_chain_idx;
      while (walker_idx != -1) {
        std::cout << error_chain_arena[walker_idx].error_index << ", ";
        walker_idx = error_chain_arena[walker_idx].parent_idx;
      }
      std::cout << std::endl;
      std::cout << "activated_detectors = ";
      for (size_t d = 0; d < num_detectors; ++d) {
        if (detectors[d]) {
          std::cout << d << ", ";
        }
      }
      std::cout << std::endl;
    }

    if (node.num_dets < min_num_dets) {
      min_num_dets = node.num_dets;
      if (config.no_revisit_dets) {
        for (size_t i = min_num_dets + detector_beam + 1; i <= max_num_dets; ++i) {
          visited_detectors[i].clear();
        }
      }
      max_num_dets = std::min(max_num_dets, min_num_dets + detector_beam);
    }

    for (size_t d = 0; d < num_detectors; ++d) {
      if (!detectors[d]) continue;
      for (int ei : active_d2e[d]) {
        ++detector_cost_tuples[ei].detectors_count;
      }
    }

    next_detector_cost_tuples = detector_cost_tuples;

    size_t min_detector = std::numeric_limits<size_t>::max();
    for (size_t position = 0; position < num_detectors; ++position) {
      const size_t detector = detector_at_position[position];
      if (detectors[detector]) {
        min_detector = detector;
        break;
      }
    }

    size_t prev_ei = std::numeric_limits<size_t>::max();
    std::vector<double> detector_cost_cache(num_detectors, -1);

    for (int ei : active_d2e[min_detector]) {
      if (detector_cost_tuples[ei].error_blocked) continue;

      if (prev_ei != std::numeric_limits<size_t>::max()) {
        for (int d : edets[prev_ei]) {
          int fired = detectors[d] ? 1 : -1;
          for (int oei : active_d2e[d]) {
            next_detector_cost_tuples[oei].detectors_count += fired;
          }
        }
      }
      prev_ei = ei;

      next_detectors = detectors;
      next_detector_cost_tuples[ei].error_blocked = 1;

      double next_cost = node.cost + errors[ei].likelihood_cost;
      size_t next_num_dets = node.num_dets;

      for (int d : edets[ei]) {
        next_detectors[d] = !next_detectors[d];
        int fired = next_detectors[d] ? 1 : -1;
        next_num_dets += fired;
        for (int oei : active_d2e[d]) {
          next_detector_cost_tuples[oei].detectors_count += fired;
        }
      }

      if (next_num_dets > max_num_dets) continue;

      if (config.no_revisit_dets && visited_detectors[next_num_dets].find(next_detectors) !=
                                        visited_detectors[next_num_dets].end())
        continue;

      for (int d : edets[ei]) {
        if (detectors[d]) {
          if (detector_cost_cache[d] == -1) {
            detector_cost_cache[d] = get_detcost(d, detector_cost_tuples, active_d2e);
          }
          next_cost -= detector_cost_cache[d];
        } else {
          next_cost += get_detcost(d, next_detector_cost_tuples, active_d2e);
        }
      }

      for (int od : eneighbors[ei]) {
        if (!detectors[od] || !next_detectors[od]) continue;
        if (detector_cost_cache[od] == -1) {
          detector_cost_cache[od] = get_detcost(od, detector_cost_tuples, active_d2e);
        }
        next_cost -= detector_cost_cache[od];
        next_cost += get_detcost(od, next_detector_cost_tuples, active_d2e);
      }

      if (next_cost == INF) continue;

      // Create the error chain node for this candidate.
      error_chain_arena.emplace_back();
      auto& next_node = error_chain_arena.back();
      next_node.error_index = ei;
      next_node.min_detector = min_detector;
      next_node.parent_idx = node.error_chain_idx;

      pq.push({next_cost, next_num_dets, node.depth + 1, (int64_t)(error_chain_arena.size() - 1)});
      ++num_pq_pushed;

      if (num_pq_pushed > config.pqlimit) {
        if (config.verbose) {
          std::cout << "setting low confidence flag" << std::endl;
        }
        low_confidence_flag = true;
        return;
      }
    }
  }

  if (!pq.empty()) {
    throw std::runtime_error("Priority queue should be empty after decoding failure.");
  }
  if (config.verbose) {
    std::cout << "Decoding failed to converge within beam limit." << std::endl;
  }
  low_confidence_flag = true;
}

double TesseractDecoder::cost_from_errors(const std::vector<size_t>& predicted_errors) const {
  double total_cost = 0;
  for (size_t dem_error_index : predicted_errors) {
    size_t error_index = dem_error_to_error.at(dem_error_index);
    if (error_index == std::numeric_limits<size_t>::max()) {
      throw std::invalid_argument("error index does not map to a retained decoder error");
    }
    total_cost += errors[error_index].likelihood_cost;
  }
  return total_cost;
}

std::vector<int> TesseractDecoder::get_flipped_observables(
    const std::vector<size_t>& predicted_errors) const {
  std::unordered_set<int> flipped_observables_set;

  // Iterate over all errors and compute the mask.
  // We use a set to perform an XOR-like sum.
  // If an observable is already in the set, we remove it (XORing with itself).
  // If it's not, we add it.
  for (size_t dem_error_index : predicted_errors) {
    size_t error_index = dem_error_to_error.at(dem_error_index);
    if (error_index == std::numeric_limits<size_t>::max()) {
      throw std::invalid_argument("error index does not map to a retained decoder error");
    }
    for (int obs_index : errors[error_index].symptom.observables) {
      if (flipped_observables_set.count(obs_index)) {
        flipped_observables_set.erase(obs_index);
      } else {
        flipped_observables_set.insert(obs_index);
      }
    }
  }

  // Convert the set to a vector and return it.
  std::vector<int> flipped_observables(flipped_observables_set.begin(),
                                       flipped_observables_set.end());
  // Sort observables
  std::sort(flipped_observables.begin(), flipped_observables.end());
  return flipped_observables;
}

std::vector<int> TesseractDecoder::decode(const std::vector<uint64_t>& detections) {
  decode_to_errors(detections);
  return get_flipped_observables(predicted_errors_buffer);
}

DecodeResult TesseractDecoder::decode_result(const std::vector<uint64_t>& detections) {
  decode_to_errors(detections);

  DecodeResult result;
  result.predictions = get_flipped_observables(predicted_errors_buffer);
  result.predicted_errors = predicted_errors_buffer;
  result.predicted_errors_populated = true;
  result.low_confidence = low_confidence_flag;
  result.total_cost = cost_from_errors(predicted_errors_buffer);
  return result;
}

DecodeResult TesseractDecoder::decode_result(
    const std::vector<uint64_t>& detections,
    const std::vector<ErrorProbabilityUpdate>& probability_updates) {
  if (probability_updates.empty()) {
    return decode_result(detections);
  }
  ErrorProbabilityRollback rollback = apply_error_probability_updates(probability_updates);
  ScopeExit restore_probabilities([&] { restore_error_probabilities(rollback); });
  return decode_result(detections);
}

void TesseractDecoder::decode_shots(std::vector<stim::SparseShot>& shots,
                                    std::vector<std::vector<int>>& obs_predicted) {
  obs_predicted.resize(shots.size());
  for (size_t i = 0; i < shots.size(); ++i) {
    obs_predicted[i] = decode(shots[i].hits);
  }
}

void TesseractDecoder::reactivate_sparse_error(int ei) {
  sparse_error_active[ei] = 1;
  sparse_activated_errors.push_back(ei);
  for (int d : edets[ei]) {
    if (sparse_reactivated_by_detector[d].empty()) {
      sparse_dirty_detectors.push_back(d);
    }
    sparse_reactivated_by_detector[d].push_back(ei);
  }
}

void TesseractDecoder::build_sparse_d2e(const std::vector<uint64_t>& detections) {
  // Deactivate the optional errors reactivated for the previous shot and restore the lists of
  // their detectors to the mandatory-only lists.
  for (int ei : sparse_activated_errors) {
    sparse_error_active[ei] = 0;
  }
  sparse_activated_errors.clear();
  if (sparse_d2e_needs_full_rebuild) {
    for (size_t d = 0; d < num_detectors; ++d) {
      sparse_mandatory_d2e[d].clear();
      for (int ei : d2e[d]) {
        if (sparse_error_active[ei]) {
          sparse_mandatory_d2e[d].push_back(ei);
        }
      }
      sparse_d2e[d] = sparse_mandatory_d2e[d];
    }
    sparse_d2e_needs_full_rebuild = false;
  } else {
    for (int d : sparse_dirty_detectors) {
      sparse_d2e[d] = sparse_mandatory_d2e[d];
    }
  }
  sparse_dirty_detectors.clear();

  // Count, for each optional error, how many of its detectors fired. Only errors adjacent to a
  // fired detector can have a positive overlap.
  sparse_touched_errors.clear();
  int max_overlap = 0;
  for (uint64_t d : detections) {
    if (d >= num_detectors || sparse_detector_fired[d]) {
      continue;
    }
    sparse_detector_fired[d] = 1;
    for (int ei : d2e[d]) {
      if (sparsify_is_optional[ei]) {
        int overlap = ++sparse_overlap[ei];
        if (overlap == 1) {
          sparse_touched_errors.push_back(ei);
        }
        max_overlap = std::max(max_overlap, overlap);
      }
    }
  }
  for (uint64_t d : detections) {
    if (d < num_detectors) {
      sparse_detector_fired[d] = 0;
    }
  }

  // Reactivate the `limit` touched errors that come first in the order (overlap descending,
  // degree, likelihood cost, error index): all errors whose overlap exceeds a threshold, plus the
  // first errors with the threshold overlap.
  size_t limit =
      std::min(static_cast<size_t>(config.sparsify_reactivate_limit), sparse_touched_errors.size());
  if (limit == sparse_touched_errors.size()) {
    for (int ei : sparse_touched_errors) {
      reactivate_sparse_error(ei);
    }
  } else if (limit > 0) {
    sparse_overlap_counts.assign(max_overlap + 1, 0);
    for (int ei : sparse_touched_errors) {
      ++sparse_overlap_counts[sparse_overlap[ei]];
    }
    int threshold = max_overlap;
    size_t num_above = 0;
    while (num_above + sparse_overlap_counts[threshold] < limit) {
      num_above += sparse_overlap_counts[threshold];
      --threshold;
    }
    sparse_threshold_errors.clear();
    for (int ei : sparse_touched_errors) {
      if (sparse_overlap[ei] > threshold) {
        reactivate_sparse_error(ei);
      } else if (sparse_overlap[ei] == threshold) {
        sparse_threshold_errors.push_back(ei);
      }
    }
    size_t num_needed = limit - num_above;
    // A strict total order, so the first `num_needed` errors after nth_element are the same as
    // after a full sort.
    auto reactivation_less = [this](int a, int b) {
      const ErrorCost& cost_a = error_costs[a];
      const ErrorCost& cost_b = error_costs[b];
      if (cost_a.num_detectors != cost_b.num_detectors) {
        return cost_a.num_detectors < cost_b.num_detectors;
      }
      if (cost_a.likelihood_cost != cost_b.likelihood_cost) {
        return cost_a.likelihood_cost < cost_b.likelihood_cost;
      }
      return a < b;
    };
    if (num_needed < sparse_threshold_errors.size()) {
      std::nth_element(sparse_threshold_errors.begin(),
                       sparse_threshold_errors.begin() + num_needed, sparse_threshold_errors.end(),
                       reactivation_less);
    }
    for (size_t i = 0; i < num_needed; ++i) {
      reactivate_sparse_error(sparse_threshold_errors[i]);
    }
  }
  for (int ei : sparse_touched_errors) {
    sparse_overlap[ei] = 0;
  }

  // `d2e[d]` is sorted by this strict total order, so merging the mandatory errors of `d` with its
  // reactivated errors yields `d2e[d]` filtered by `sparse_error_active`.
  auto d2e_less = [this](int a, int b) {
    return error_costs[a].min_cost < error_costs[b].min_cost ||
           (error_costs[a].min_cost == error_costs[b].min_cost && a < b);
  };
  for (int d : sparse_dirty_detectors) {
    std::vector<int>& reactivated = sparse_reactivated_by_detector[d];
    std::sort(reactivated.begin(), reactivated.end(), d2e_less);
    sparse_d2e[d].resize(sparse_mandatory_d2e[d].size() + reactivated.size());
    std::merge(sparse_mandatory_d2e[d].begin(), sparse_mandatory_d2e[d].end(), reactivated.begin(),
               reactivated.end(), sparse_d2e[d].begin(), d2e_less);
    reactivated.clear();
  }
}

}  // namespace tesseract_decoder
