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

#include "dem_decomposition.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tesseract_decoder {
namespace {

struct ErrorGroup {
  std::vector<stim::DemTarget> targets;
  std::vector<int> detectors;
  std::vector<int> observables;
  int component;
};

std::vector<int> reduce_symmetric_difference(const std::vector<int>& items) {
  std::set<int> unpaired;
  for (int item : items) {
    if (!unpaired.erase(item)) {
      unpaired.insert(item);
    }
  }
  return {unpaired.begin(), unpaired.end()};
}

struct NormalizedDetectorComponents {
  std::array<int, 2> assignment_labels;
  std::vector<int> detector_components;
};

NormalizedDetectorComponents normalize_detector_components(
    const stim::DetectorErrorModel& dem, const std::vector<int>& detector_components) {
  if (detector_components.size() != dem.count_detectors()) {
    throw std::invalid_argument(
        "Detector component assignment count does not match the DEM detector count.");
  }
  std::set<int> labels;
  for (size_t detector = 0; detector < detector_components.size(); ++detector) {
    if (detector_components[detector] < 0) {
      throw std::invalid_argument("Detector D" + std::to_string(detector) +
                                  " has an invalid negative component assignment.");
    }
    labels.insert(detector_components[detector]);
  }
  if (labels.size() != 2) {
    throw std::invalid_argument("Multi-pass decoding requires exactly 2 detector components; got " +
                                std::to_string(labels.size()) + ".");
  }

  NormalizedDetectorComponents result;
  auto label = labels.begin();
  result.assignment_labels[0] = *label++;
  result.assignment_labels[1] = *label;
  result.detector_components.reserve(detector_components.size());
  for (int component : detector_components) {
    result.detector_components.push_back(component == result.assignment_labels[0] ? 0 : 1);
  }
  return result;
}

int component_for_detector(int detector, const std::vector<int>& detector_components) {
  if (detector < 0 || static_cast<size_t>(detector) >= detector_components.size()) {
    throw std::invalid_argument("Detector D" + std::to_string(detector) + " is out of range.");
  }
  return detector_components[detector];
}

bool has_separator(const stim::DemInstruction& instruction) {
  return std::any_of(instruction.target_data.begin(), instruction.target_data.end(),
                     [](const stim::DemTarget& target) { return target.is_separator(); });
}

std::vector<ErrorGroup> parse_and_validate_groups(const stim::DemInstruction& instruction,
                                                  const std::vector<int>& detector_components,
                                                  bool allow_undecomposed_mixed_group) {
  if (instruction.type != stim::DemInstructionType::DEM_ERROR) {
    throw std::invalid_argument("DEM instruction must be an error.");
  }

  std::vector<ErrorGroup> groups;
  instruction.for_separated_targets([&](std::span<const stim::DemTarget> raw_targets) {
    ErrorGroup group;
    std::vector<int> raw_detectors;
    std::vector<int> raw_observables;
    for (const auto& target : raw_targets) {
      group.targets.push_back(target);
      if (target.is_relative_detector_id()) {
        raw_detectors.push_back(target.val());
      } else if (target.is_observable_id()) {
        raw_observables.push_back(target.val());
      }
    }
    group.detectors = reduce_symmetric_difference(raw_detectors);
    group.observables = reduce_symmetric_difference(raw_observables);

    if (group.detectors.empty()) {
      throw std::invalid_argument("Error instruction `" + instruction.str() +
                                  "` contains a detectorless decomposition group, which cannot "
                                  "be assigned to a component.");
    }
    std::set<int> components;
    for (int detector : group.detectors) {
      components.insert(component_for_detector(detector, detector_components));
    }
    if (components.size() != 1 && !allow_undecomposed_mixed_group) {
      throw std::invalid_argument("Error instruction `" + instruction.str() +
                                  "` contains a decomposition group with detectors from multiple "
                                  "components.");
    }
    group.component = components.size() == 1 ? *components.begin() : -1;
    groups.push_back(std::move(group));
  });
  return groups;
}

struct ObservableAssignmentSearchResult {
  std::array<std::vector<int>, 2> assignment;
  size_t solution_count = 0;
};

ObservableAssignmentSearchResult find_component_obs_matching_undecomposed_obs(
    const std::array<const std::set<std::vector<int>>*, 2>& obs_options_by_component,
    const std::vector<int>& error_obs) {
  ObservableAssignmentSearchResult search_result;
  if (obs_options_by_component[0] == nullptr && obs_options_by_component[1] == nullptr) {
    search_result.solution_count = 2;
    return search_result;
  }

  std::vector<int> reduced_error_obs = reduce_symmetric_difference(error_obs);
  auto record_solution = [&](const std::vector<int>& component_0_obs,
                             const std::vector<int>& component_1_obs) {
    ++search_result.solution_count;
    if (search_result.solution_count == 1) {
      search_result.assignment = {component_0_obs, component_1_obs};
    }
  };

  if (obs_options_by_component[0] == nullptr || obs_options_by_component[1] == nullptr) {
    size_t known_component = obs_options_by_component[0] == nullptr ? 1 : 0;
    size_t missing_component = 1 - known_component;
    for (const auto& known_obs : *obs_options_by_component[known_component]) {
      std::vector<int> residual_input = reduced_error_obs;
      residual_input.insert(residual_input.end(), known_obs.begin(), known_obs.end());
      std::array<std::vector<int>, 2> candidate;
      candidate[known_component] = known_obs;
      candidate[missing_component] = reduce_symmetric_difference(residual_input);
      record_solution(candidate[0], candidate[1]);
      if (search_result.solution_count > 1) break;
    }
    return search_result;
  }

  for (const auto& component_0_obs : *obs_options_by_component[0]) {
    for (const auto& component_1_obs : *obs_options_by_component[1]) {
      std::vector<int> combined_obs = component_0_obs;
      combined_obs.insert(combined_obs.end(), component_1_obs.begin(), component_1_obs.end());
      if (reduce_symmetric_difference(combined_obs) != reduced_error_obs) continue;
      record_solution(component_0_obs, component_1_obs);
      if (search_result.solution_count > 1) return search_result;
    }
  }
  return search_result;
}

stim::DetectorErrorModel decompose_flattened_dem(const stim::DetectorErrorModel& flattened,
                                                 const std::vector<int>& detector_components) {
  std::map<std::vector<int>, std::set<std::vector<int>>> single_component_dets_to_obs;
  for (const auto& instruction : flattened.instructions) {
    if (instruction.type != stim::DemInstructionType::DEM_ERROR) {
      continue;
    }
    bool decomposed = has_separator(instruction);
    auto groups = parse_and_validate_groups(instruction, detector_components, !decomposed);
    if (decomposed) {
      for (const auto& group : groups) {
        single_component_dets_to_obs[group.detectors].insert(group.observables);
      }
    } else if (groups[0].component >= 0) {
      single_component_dets_to_obs[groups[0].detectors].insert(groups[0].observables);
    }
  }

  stim::DetectorErrorModel output_dem;
  for (const auto& instruction : flattened.instructions) {
    if (instruction.type != stim::DemInstructionType::DEM_ERROR) {
      output_dem.append_dem_instruction(instruction);
      continue;
    }

    bool decomposed = has_separator(instruction);
    auto groups = parse_and_validate_groups(instruction, detector_components, !decomposed);
    if (decomposed) {
      output_dem.append_dem_instruction(instruction);
      continue;
    }

    const auto& undecomposed = groups[0];
    std::array<std::vector<int>, 2> dets_by_component;
    for (int detector : undecomposed.detectors) {
      dets_by_component[component_for_detector(detector, detector_components)].push_back(detector);
    }
    if (dets_by_component[0].empty() || dets_by_component[1].empty()) {
      output_dem.append_dem_instruction(instruction);
      continue;
    }

    std::array<const std::set<std::vector<int>>*, 2> component_obs_options{};
    for (size_t component = 0; component < 2; ++component) {
      std::sort(dets_by_component[component].begin(), dets_by_component[component].end());
      auto known = single_component_dets_to_obs.find(dets_by_component[component]);
      if (known != single_component_dets_to_obs.end()) {
        component_obs_options[component] = &known->second;
      }
    }

    auto observable_assignment = find_component_obs_matching_undecomposed_obs(
        component_obs_options, undecomposed.observables);
    if (observable_assignment.solution_count == 0) {
      throw std::invalid_argument("Error instruction `" + instruction.str() +
                                  "` has no consistent observable decomposition.");
    }
    if (observable_assignment.solution_count > 1) {
      throw std::invalid_argument(
          "Error instruction `" + instruction.str() +
          "` has multiple consistent observable decompositions; logical observable ownership "
          "is ambiguous.");
    }
    std::vector<stim::DemTarget> targets;
    for (size_t component = 0; component < 2; ++component) {
      for (int detector : dets_by_component[component]) {
        targets.push_back(stim::DemTarget::relative_detector_id(detector));
      }
      for (int observable : observable_assignment.assignment[component]) {
        targets.push_back(stim::DemTarget::observable_id(observable));
      }
      if (component == 0) {
        targets.push_back(stim::DemTarget::separator());
      }
    }
    output_dem.append_error_instruction(instruction.arg_data[0], targets, instruction.tag);
  }
  return output_dem;
}

std::array<stim::DetectorErrorModel, 2> split_flattened_dem_by_component(
    const stim::DetectorErrorModel& dem, const std::vector<int>& detector_components) {
  std::array<stim::DetectorErrorModel, 2> component_dems;
  for (const auto& instruction : dem.instructions) {
    if (instruction.type != stim::DemInstructionType::DEM_ERROR) {
      for (auto& component_dem : component_dems) {
        component_dem.append_dem_instruction(instruction);
      }
      continue;
    }

    auto groups = parse_and_validate_groups(instruction, detector_components, false);
    std::array<std::vector<std::vector<stim::DemTarget>>, 2> groups_by_component;
    for (auto& group : groups) {
      groups_by_component[group.component].push_back(std::move(group.targets));
    }

    for (size_t component = 0; component < 2; ++component) {
      const auto& component_groups = groups_by_component[component];
      if (component_groups.empty()) continue;
      std::vector<stim::DemTarget> targets;
      std::vector<int> combined_detectors;
      for (size_t k = 0; k < component_groups.size(); ++k) {
        targets.insert(targets.end(), component_groups[k].begin(), component_groups[k].end());
        for (const auto& target : component_groups[k]) {
          if (target.is_relative_detector_id()) {
            combined_detectors.push_back(target.val());
          }
        }
        if (k + 1 < component_groups.size()) {
          targets.push_back(stim::DemTarget::separator());
        }
      }
      if (reduce_symmetric_difference(combined_detectors).empty()) {
        throw std::invalid_argument("Error instruction `" + instruction.str() +
                                    "` has a detectorless component symptom after combining its "
                                    "decomposition groups.");
      }
      component_dems[component].append_error_instruction(instruction.arg_data[0], targets,
                                                         instruction.tag);
    }
  }
  return component_dems;
}

}  // namespace

TwoComponentDem prepare_two_component_dem(const stim::DetectorErrorModel& dem,
                                          const std::vector<int>& detector_components) {
  stim::DetectorErrorModel flattened = dem.flattened();
  auto normalized = normalize_detector_components(flattened, detector_components);
  stim::DetectorErrorModel decomposed =
      decompose_flattened_dem(flattened, normalized.detector_components);
  auto component_dems =
      split_flattened_dem_by_component(decomposed, normalized.detector_components);
  return {normalized.assignment_labels, std::move(normalized.detector_components),
          std::move(decomposed), std::move(component_dems)};
}

stim::DetectorErrorModel decompose_errors_using_detector_assignment(
    const stim::DetectorErrorModel& dem, const std::vector<int>& detector_components) {
  stim::DetectorErrorModel flattened = dem.flattened();
  auto normalized = normalize_detector_components(flattened, detector_components);
  return decompose_flattened_dem(flattened, normalized.detector_components);
}

MultipassDecomposition parse_multipass_decomposition(std::string_view value) {
  if (value == "basis") {
    return MultipassDecomposition::kBasis;
  }
  if (value == "basis-and-flag" || value == "basis_and_flag") {
    return MultipassDecomposition::kBasisAndFlag;
  }
  throw std::invalid_argument("Invalid multipass decomposition '" + std::string(value) +
                              "'; expected 'basis' or 'basis-and-flag'.");
}

const char* multipass_decomposition_name(MultipassDecomposition mode) {
  switch (mode) {
    case MultipassDecomposition::kBasis:
      return "basis";
    case MultipassDecomposition::kBasisAndFlag:
      return "basis-and-flag";
  }
  throw std::invalid_argument("Invalid multipass decomposition.");
}

namespace {

constexpr double kMinProjectedProb = 1e-12;
constexpr double kMaxProjectedProb = 0.499999;
constexpr double kMaxConditionalProb = 0.499;

bool pick_basis_field(const nlohmann::json& obj, const char* key, ParsedDetectorTag& out) {
  if (out.has_basis || !obj.contains(key) || !obj[key].is_string()) return false;
  const std::string basis = obj[key].get<std::string>();
  if (basis != "X" && basis != "Z") return false;
  out.has_basis = true;
  out.is_x_basis = (basis == "X");
  return true;
}

int chromobius_coord_component(const std::vector<double>& coords) {
  if (coords.size() < 4) return -1;
  const double c3 = coords[3];
  if (!std::isfinite(c3) || std::floor(c3) != c3 || c3 < 0.0 || c3 > 11.0) return -1;
  const int code = static_cast<int>(c3);
  if (code <= 2) return 2;  // X_stab
  if (code <= 5) return 3;  // Z_stab
  if (code <= 8) return 1;  // Z_flag
  return 0;                 // X_flag
}

bool has_nonzero_fifth_coord(const std::vector<double>& coords) {
  return coords.size() >= 5 && std::isfinite(coords[4]) && std::lround(coords[4]) != 0;
}

FlagClassification finalize_flag_classification(std::vector<int> comps) {
  if (comps.empty()) return {};
  bool has_x_flag = false;
  bool has_z_flag = false;
  std::set<int> unique_labels;
  for (int label : comps) {
    if (label < 0) return {};
    if (label == 0) has_x_flag = true;
    if (label == 1) has_z_flag = true;
    unique_labels.insert(label);
  }
  if ((!has_x_flag && !has_z_flag) || unique_labels.size() < 2) return {};
  FlagClassification out;
  out.detector_components = std::move(comps);
  if (has_x_flag) out.flag_components.push_back(0);
  if (has_z_flag) out.flag_components.push_back(1);
  return out;
}

double prob_xor_disjoint(double p1, double p2) {
  return p1 + p2 - 2.0 * p1 * p2;
}

double clamp_projected_prob(double p) {
  return std::min(std::max(p, kMinProjectedProb), kMaxProjectedProb);
}

std::vector<uint32_t> reduce_sorted_xor(std::vector<uint32_t> items) {
  std::sort(items.begin(), items.end());
  size_t w = 0;
  for (size_t r = 0; r < items.size();) {
    size_t r2 = r + 1;
    while (r2 < items.size() && items[r2] == items[r]) ++r2;
    if ((r2 - r) & 1) items[w++] = items[r];
    r = r2;
  }
  items.resize(w);
  return items;
}

}  // namespace

ParsedDetectorTag parse_detector_tag(std::string_view tag) {
  ParsedDetectorTag out;
  if (tag.empty()) return out;
  nlohmann::json meta = nlohmann::json::parse(tag.begin(), tag.end(), nullptr, false);
  if (meta.is_discarded() || !meta.is_object()) return out;
  const nlohmann::json* md =
      (meta.contains("md") && meta["md"].is_object()) ? &meta["md"] : nullptr;
  if (!pick_basis_field(meta, "measure_basis", out) && md) {
    pick_basis_field(*md, "measure_basis", out);
  }
  if (!out.has_basis && !pick_basis_field(meta, "basis", out) && md) {
    pick_basis_field(*md, "basis", out);
  }
  if (meta.contains("is_flag") && meta["is_flag"].is_boolean()) {
    out.has_is_flag = true;
    out.is_flag = meta["is_flag"].get<bool>();
  } else if (md && md->contains("is_flag") && md->at("is_flag").is_boolean()) {
    out.has_is_flag = true;
    out.is_flag = md->at("is_flag").get<bool>();
  }
  return out;
}

FlagClassification classify_detector_components_with_flags(const stim::DetectorErrorModel& dem) {
  stim::DetectorErrorModel flattened = dem.flattened();
  size_t num_detectors = flattened.count_detectors();
  if (num_detectors == 0) return {};

  std::set<uint64_t> all_dets;
  for (size_t d = 0; d < num_detectors; ++d) all_dets.insert(d);
  auto coords_map = dem.get_detector_coordinates(all_dets);

  std::vector<bool> has_det_inst(num_detectors, false);
  std::vector<std::string> det_tags(num_detectors);
  for (const stim::DemInstruction& inst : flattened.instructions) {
    if (inst.type != stim::DemInstructionType::DEM_DETECTOR) continue;
    if (inst.target_data.size() != 1 || !inst.target_data[0].is_relative_detector_id() ||
        inst.target_data[0].val() >= num_detectors) {
      return {};
    }
    size_t det = inst.target_data[0].val();
    has_det_inst[det] = true;
    det_tags[det] = inst.tag;
  }

  std::vector<ParsedDetectorTag> parsed(num_detectors);
  bool all_have_json_basis = true;
  bool any_explicit_is_flag = false;
  for (size_t d = 0; d < num_detectors; ++d) {
    if (!has_det_inst[d]) {
      all_have_json_basis = false;
      continue;
    }
    parsed[d] = parse_detector_tag(det_tags[d]);
    if (!parsed[d].has_basis) all_have_json_basis = false;
    if (parsed[d].has_is_flag) any_explicit_is_flag = true;
  }

  // 1. JSON tags + optional 5th-coordinate flag convention take top precedence.
  if (all_have_json_basis) {
    std::vector<int> comps(num_detectors, -1);
    for (size_t d = 0; d < num_detectors; ++d) {
      auto it = coords_map.find(d);
      const bool has_5th_flag = (it != coords_map.end()) && has_nonzero_fifth_coord(it->second);
      const bool is_flag = parsed[d].has_is_flag ? parsed[d].is_flag : has_5th_flag;
      comps[d] = is_flag ? (parsed[d].is_x_basis ? 0 : 1) : (parsed[d].is_x_basis ? 2 : 3);
    }
    auto res = finalize_flag_classification(std::move(comps));
    if (!res.detector_components.empty() || any_explicit_is_flag) return res;
  }

  // 2. Fallback to Chromobius 4th-coordinate encoding (0..11) when JSON flag tags are absent.
  std::vector<int> comps(num_detectors, -1);
  for (size_t d = 0; d < num_detectors; ++d) {
    auto it = coords_map.find(d);
    const std::vector<double> empty_coords;
    const auto& coords = (it != coords_map.end()) ? it->second : empty_coords;
    if (parsed[d].has_basis && (parsed[d].has_is_flag || has_nonzero_fifth_coord(coords))) {
      const bool is_flag = parsed[d].has_is_flag ? parsed[d].is_flag : true;
      comps[d] = is_flag ? (parsed[d].is_x_basis ? 0 : 1) : (parsed[d].is_x_basis ? 2 : 3);
      continue;
    }
    const int coord_comp = chromobius_coord_component(coords);
    if (coord_comp < 0) return {};
    if (parsed[d].has_basis) {
      const bool is_flag = (coord_comp == 0 || coord_comp == 1);
      comps[d] = is_flag ? (parsed[d].is_x_basis ? 0 : 1) : (parsed[d].is_x_basis ? 2 : 3);
    } else {
      comps[d] = coord_comp;
    }
  }
  return finalize_flag_classification(std::move(comps));
}

DisjointComponentDem prepare_disjoint_component_dem(
    const stim::DetectorErrorModel& dem, const std::vector<int>& detector_components,
    const std::vector<int>& component_order, const std::vector<int>& flag_components,
    double suppressed_prob, bool compact_local_ids) {
  stim::DetectorErrorModel flattened = dem.flattened();
  size_t num_detectors = flattened.count_detectors();
  if (detector_components.size() != num_detectors) {
    throw std::invalid_argument(
        "Detector component assignment count does not match the DEM detector count.");
  }
  if (!std::isfinite(suppressed_prob) || suppressed_prob <= 0.0 || suppressed_prob >= 0.5) {
    throw std::invalid_argument("suppressed_prob must be in (0, 0.5).");
  }

  std::set<int> unique_labels;
  for (size_t d = 0; d < num_detectors; ++d) {
    if (detector_components[d] < 0) {
      throw std::invalid_argument("Detector D" + std::to_string(d) +
                                  " has an invalid negative component assignment.");
    }
    unique_labels.insert(detector_components[d]);
  }
  const size_t num_components = unique_labels.size();
  if (num_components < 2) {
    throw std::invalid_argument("Disjoint multi-pass decoding requires at least 2 components; got " +
                                std::to_string(num_components) + ".");
  }

  std::set<int> flag_label_set;
  for (int fl : flag_components) {
    if (!unique_labels.count(fl)) {
      throw std::invalid_argument("flag_components references unknown component label " +
                                  std::to_string(fl) + ".");
    }
    if (!flag_label_set.insert(fl).second) {
      throw std::invalid_argument("flag_components contains duplicate label " +
                                  std::to_string(fl) + ".");
    }
  }

  if (!component_order.empty()) {
    if (component_order.size() != num_components) {
      throw std::invalid_argument("component_order must list each of the " +
                                  std::to_string(num_components) + " unique component labels once.");
    }
    std::set<int> seen_order;
    for (int lbl : component_order) {
      if (!unique_labels.count(lbl) || !seen_order.insert(lbl).second) {
        throw std::invalid_argument("component_order must be a permutation of the component labels.");
      }
    }
  }

  // Extract positive-probability DEM errors (cancelling repeated targets across '^').
  struct ErrorRec {
    double p;
    std::vector<uint32_t> dets;
    std::vector<uint32_t> obs;
  };
  std::vector<ErrorRec> errors;
  std::set<uint32_t> all_observables;
  for (const auto& inst : flattened.instructions) {
    if (inst.type != stim::DemInstructionType::DEM_ERROR) continue;
    if (inst.arg_data.empty() || inst.arg_data[0] <= 0.0) continue;
    std::vector<uint32_t> raw_dets;
    std::vector<uint32_t> raw_obs;
    for (const auto& t : inst.target_data) {
      if (t.is_relative_detector_id()) {
        raw_dets.push_back(static_cast<uint32_t>(t.val()));
      } else if (t.is_observable_id()) {
        raw_obs.push_back(static_cast<uint32_t>(t.val()));
      }
    }
    ErrorRec rec;
    rec.p = inst.arg_data[0];
    rec.dets = reduce_sorted_xor(std::move(raw_dets));
    rec.obs = reduce_sorted_xor(std::move(raw_obs));
    for (uint32_t o : rec.obs) all_observables.insert(o);
    if (!rec.dets.empty()) errors.push_back(std::move(rec));
  }

  // Assign each logical observable to a single owning non-flag component so
  // observables are never double-counted across passes.
  std::map<uint32_t, std::map<int, double>> pure_obs_weight;
  std::map<uint32_t, std::map<int, double>> any_obs_weight;
  for (const auto& e : errors) {
    if (e.obs.empty()) continue;
    std::set<int> non_flag_lbls;
    std::set<int> all_lbls;
    for (uint32_t d : e.dets) {
      int lbl = detector_components[d];
      all_lbls.insert(lbl);
      if (!flag_label_set.count(lbl)) non_flag_lbls.insert(lbl);
    }
    for (uint32_t o : e.obs) {
      if (all_lbls.size() == 1 && non_flag_lbls.size() == 1) {
        pure_obs_weight[o][*non_flag_lbls.begin()] += e.p;
      }
      const auto& targets = non_flag_lbls.empty() ? all_lbls : non_flag_lbls;
      for (int lbl : targets) any_obs_weight[o][lbl] += e.p;
    }
  }

  std::map<int, std::set<uint32_t>> owned_obs_by_label;
  for (uint32_t o : all_observables) {
    const auto& weights =
        !pure_obs_weight[o].empty() ? pure_obs_weight[o] : any_obs_weight[o];
    int best_lbl = *unique_labels.rbegin();
    double best_w = -1.0;
    for (const auto& [lbl, w] : weights) {
      if (w > best_w || (w == best_w && lbl > best_lbl)) {
        best_w = w;
        best_lbl = lbl;
      }
    }
    owned_obs_by_label[best_lbl].insert(o);
  }

  // Determine execution order (explicit caller order or automatic causal order).
  std::vector<int> ordered_labels;
  if (!component_order.empty()) {
    ordered_labels = component_order;
  } else {
    for (int lbl : unique_labels) {
      if (flag_label_set.count(lbl)) ordered_labels.push_back(lbl);
    }
    for (int lbl : unique_labels) {
      if (!flag_label_set.count(lbl) && owned_obs_by_label[lbl].empty()) {
        ordered_labels.push_back(lbl);
      }
    }
    for (int lbl : unique_labels) {
      if (!flag_label_set.count(lbl) && !owned_obs_by_label[lbl].empty()) {
        ordered_labels.push_back(lbl);
      }
    }
  }

  DisjointComponentDem result;
  result.num_components = num_components;
  result.assignment_labels = ordered_labels;
  result.is_flag.assign(num_components, false);
  result.affects_observable.assign(num_components, false);
  result.local_to_global.assign(num_components, {});
  result.component_dems.resize(num_components);

  std::map<int, size_t> label_to_exec;
  for (size_t c = 0; c < num_components; ++c) {
    int lbl = ordered_labels[c];
    label_to_exec[lbl] = c;
    result.is_flag[c] = flag_label_set.count(lbl) > 0;
    result.affects_observable[c] = !owned_obs_by_label[lbl].empty();
  }

  result.detector_components.assign(num_detectors, 0);
  std::vector<uint32_t> global_to_local(num_detectors, 0);
  for (size_t d = 0; d < num_detectors; ++d) {
    size_t c = label_to_exec.at(detector_components[d]);
    result.detector_components[d] = static_cast<int>(c);
    global_to_local[d] = static_cast<uint32_t>(result.local_to_global[c].size());
    result.local_to_global[c].push_back(static_cast<uint32_t>(d));
  }

  // Extract detector coordinates and tags for metadata preservation.
  std::vector<std::vector<double>> det_coords(num_detectors);
  std::vector<std::string> det_tags(num_detectors);
  for (const auto& inst : flattened.instructions) {
    if (inst.type != stim::DemInstructionType::DEM_DETECTOR) continue;
    for (const auto& t : inst.target_data) {
      if (t.is_relative_detector_id() && t.val() < num_detectors) {
        det_coords[t.val()].assign(inst.arg_data.begin(), inst.arg_data.end());
        det_tags[t.val()] = inst.tag;
      }
    }
  }

  // Project each component's sub-DEM with universal two-sided flag conditioning,
  // keying by (global_detectors, owned_observables) so distinct observable cosets
  // sharing a stabilizer symptom remain disambiguated by upstream flags.
  using SymptomKey = std::pair<std::vector<uint32_t>, std::vector<uint32_t>>;
  std::vector<std::map<SymptomKey, double>> base_probs(num_components);
  for (size_t c = 0; c < num_components; ++c) {
    std::vector<uint8_t> preceding_flag_det(num_detectors, 0);
    if (!result.is_flag[c]) {
      for (size_t s = 0; s < c; ++s) {
        if (!result.is_flag[s]) continue;
        for (uint32_t g : result.local_to_global[s]) preceding_flag_det[g] = 1;
      }
    }
    const auto& owned_obs = owned_obs_by_label[ordered_labels[c]];

    std::map<SymptomKey, double> base_bucket;
    std::vector<SymptomKey> seen_order;
    std::set<SymptomKey> seen_set;

    for (const auto& e : errors) {
      std::vector<uint32_t> proj_global;
      bool touches_flag = false;
      for (uint32_t d : e.dets) {
        if (static_cast<size_t>(result.detector_components[d]) == c) {
          proj_global.push_back(d);
        } else if (preceding_flag_det[d]) {
          touches_flag = true;
        }
      }
      if (proj_global.empty()) continue;

      std::vector<uint32_t> proj_obs;
      if (!owned_obs.empty()) {
        for (uint32_t o : e.obs) {
          if (owned_obs.count(o)) proj_obs.push_back(o);
        }
      }
      SymptomKey key{std::move(proj_global), std::move(proj_obs)};
      if (seen_set.insert(key).second) seen_order.push_back(key);
      if (touches_flag) continue;

      double& slot = base_bucket[key];
      slot = prob_xor_disjoint(slot, e.p);
    }

    stim::DetectorErrorModel& out_dem = result.component_dems[c];
    for (const auto& key : seen_order) {
      double emitted_p = suppressed_prob;
      auto it_base = base_bucket.find(key);
      if (it_base != base_bucket.end()) {
        emitted_p = clamp_projected_prob(it_base->second);
      }

      std::vector<stim::DemTarget> targets;
      targets.reserve(key.first.size() + key.second.size());
      for (uint32_t g : key.first) {
        uint32_t id = compact_local_ids ? global_to_local[g] : g;
        targets.push_back(stim::DemTarget::relative_detector_id(id));
      }
      for (uint32_t o : key.second) {
        targets.push_back(stim::DemTarget::observable_id(o));
      }
      out_dem.append_error_instruction(emitted_p, targets, "");
      base_probs[c][key] = emitted_p;
    }

    if (compact_local_ids) {
      for (size_t local = 0; local < result.local_to_global[c].size(); ++local) {
        uint32_t g = result.local_to_global[c][local];
        out_dem.append_detector_instruction(
            det_coords[g], stim::DemTarget::relative_detector_id(local), det_tags[g]);
      }
    } else {
      for (const auto& inst : flattened.instructions) {
        if (inst.type == stim::DemInstructionType::DEM_DETECTOR) {
          out_dem.append_dem_instruction(inst);
        }
      }
    }
    for (const auto& inst : flattened.instructions) {
      if (inst.type == stim::DemInstructionType::DEM_LOGICAL_OBSERVABLE) {
        out_dem.append_dem_instruction(inst);
      }
    }
  }

  // Precompute exact forward conditional-probability transfers (s < t).
  for (size_t s = 0; s < num_components; ++s) {
    const auto& src_owned_obs = owned_obs_by_label[ordered_labels[s]];
    for (size_t t = s + 1; t < num_components; ++t) {
      const auto& tgt_owned_obs = owned_obs_by_label[ordered_labels[t]];
      // Non-flag -> non-flag edges exclude mechanisms touching flags preceding t
      // so only flag passes can unlock flag-guarded hook errors in t.
      std::vector<uint8_t> exclude_det(num_detectors, 0);
      if (!result.is_flag[s] && !result.is_flag[t]) {
        for (size_t f = 0; f < t; ++f) {
          if (!result.is_flag[f]) continue;
          for (uint32_t g : result.local_to_global[f]) exclude_det[g] = 1;
        }
      }

      std::map<std::pair<SymptomKey, SymptomKey>, double> joint;
      for (const auto& e : errors) {
        std::vector<uint32_t> src_dets;
        std::vector<uint32_t> tgt_dets;
        bool excluded = false;
        for (uint32_t d : e.dets) {
          if (exclude_det[d]) {
            excluded = true;
            break;
          }
          size_t cid = static_cast<size_t>(result.detector_components[d]);
          if (cid == s) {
            src_dets.push_back(d);
          } else if (cid == t) {
            tgt_dets.push_back(d);
          }
        }
        if (excluded || src_dets.empty() || tgt_dets.empty()) continue;

        std::vector<uint32_t> src_obs;
        if (!src_owned_obs.empty()) {
          for (uint32_t o : e.obs) {
            if (src_owned_obs.count(o)) src_obs.push_back(o);
          }
        }
        std::vector<uint32_t> tgt_obs;
        if (!tgt_owned_obs.empty()) {
          for (uint32_t o : e.obs) {
            if (tgt_owned_obs.count(o)) tgt_obs.push_back(o);
          }
        }
        SymptomKey src_key{std::move(src_dets), std::move(src_obs)};
        SymptomKey tgt_key{std::move(tgt_dets), std::move(tgt_obs)};
        double& jp = joint[{std::move(src_key), std::move(tgt_key)}];
        jp = prob_xor_disjoint(jp, e.p);
      }

      DisjointReweightEdge edge;
      edge.source_component = s;
      edge.target_component = t;
      for (const auto& [st_pair, p_joint] : joint) {
        auto it_src = base_probs[s].find(st_pair.first);
        if (it_src == base_probs[s].end() || it_src->second <= kMinProjectedProb) continue;
        auto it_tgt = base_probs[t].find(st_pair.second);
        if (it_tgt == base_probs[t].end()) continue;
        double p_cond = std::min(kMaxConditionalProb, p_joint / it_src->second);
        if (p_cond > it_tgt->second) {
          edge.transfers.push_back({st_pair.first.first, st_pair.first.second,
                                    st_pair.second.first, st_pair.second.second, p_cond});
        }
      }
      if (!edge.transfers.empty()) {
        result.reweight_edges.push_back(std::move(edge));
      }
    }
  }

  return result;
}

}  // namespace tesseract_decoder
