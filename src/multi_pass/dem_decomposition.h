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

#ifndef DEM_DECOMPOSITION_H
#define DEM_DECOMPOSITION_H

#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

#include "stim.h"

namespace tesseract_decoder {

enum class MultipassDecomposition {
  kBasis = 0,         // Two-component basis decomposition (X vs Z).
  kBasisAndFlag = 1,  // Disjoint K-component (basis, is_flag) decomposition with flag conditioning.
};

MultipassDecomposition parse_multipass_decomposition(std::string_view value);
const char* multipass_decomposition_name(MultipassDecomposition mode);

struct TwoComponentDem {
  // Component IDs are normalized to 0 and 1. assignment_labels preserves the
  // two caller-supplied labels in ascending order.
  std::array<int, 2> assignment_labels;
  std::vector<int> detector_components;
  stim::DetectorErrorModel decomposed_dem;
  std::array<stim::DetectorErrorModel, 2> component_dems;
};

struct ParsedDetectorTag {
  bool has_basis = false;
  bool is_x_basis = false;
  bool has_is_flag = false;
  bool is_flag = false;
};

// Parses JSON detector tags using canonical precedence:
// measure_basis > md.measure_basis > basis > md.basis, and is_flag > md.is_flag.
ParsedDetectorTag parse_detector_tag(std::string_view tag);

struct FlagClassification {
  // Empty when the DEM lacks basis tags or has no flag detectors.
  std::vector<int> detector_components;
  std::vector<int> flag_components;
};

struct DisjointReweightTransfer {
  std::vector<uint32_t> source_global_detectors;
  std::vector<uint32_t> source_observables;
  std::vector<uint32_t> target_global_detectors;
  std::vector<uint32_t> target_observables;
  double conditional_probability = 0.0;
};

struct DisjointReweightEdge {
  size_t source_component = 0;
  size_t target_component = 0;
  std::vector<DisjointReweightTransfer> transfers;
};

struct DisjointComponentDem {
  // Components are ordered in execution order 0 .. K-1.
  size_t num_components = 0;
  std::vector<int> assignment_labels;
  std::vector<bool> is_flag;
  std::vector<bool> affects_observable;
  // Maps each global detector to its execution-order component index in [0, K).
  std::vector<int> detector_components;
  std::vector<std::vector<uint32_t>> local_to_global;
  std::vector<stim::DetectorErrorModel> component_dems;
  std::vector<DisjointReweightEdge> reweight_edges;
};

/**
 * Classifies detectors into up to 4 disjoint (measure_basis, is_flag) components:
 *   0 = X_flag, 1 = Z_flag, 2 = X_stab, 3 = Z_stab.
 *
 * JSON detector tags ("measure_basis" or "basis", including under a nested "md"
 * object) and JSON "is_flag" booleans take top precedence. When "is_flag" is
 * absent in JSON, a non-zero 5th coordinate (coords[4] != 0) marks a flag.
 * When JSON flag tags are absent or incomplete, falls back to the Chromobius
 * 4th-coordinate convention if every detector has a finite integer coords[3] in
 * {0..11} (0..2 -> X_stab, 3..5 -> Z_stab, 6..8 -> Z_flag, 9..11 -> X_flag).
 * Returns empty vectors if classification is incomplete, no flag detectors are
 * present, or fewer than 2 distinct components exist.
 */
FlagClassification classify_detector_components_with_flags(const stim::DetectorErrorModel& dem);

/**
 * Splits a DEM into K >= 2 strictly disjoint components in execution order,
 * applying universal two-sided flag conditioning: any non-flag component
 * suppresses mechanisms that also touch preceding flag components to
 * `suppressed_prob`, and only preceding flag components unlock those
 * mechanisms via forward conditional-probability transfers.
 *
 * When `component_order` is empty, an automatic causal order is chosen:
 * flag components first, non-observable components next, and observable-bearing
 * components last.
 */
DisjointComponentDem prepare_disjoint_component_dem(
    const stim::DetectorErrorModel& dem, const std::vector<int>& detector_components,
    const std::vector<int>& component_order = {}, const std::vector<int>& flag_components = {},
    double suppressed_prob = 1e-6, bool compact_local_ids = true);

/**
 * Validates, decomposes, and splits a DEM assigned to exactly two components.
 *
 * The DEM is flattened and the assignment is validated once. This is the
 * normal preprocessing entry point for native multipass decoding.
 */
TwoComponentDem prepare_two_component_dem(const stim::DetectorErrorModel& dem,
                                          const std::vector<int>& detector_components);

/**
 * Decomposes undecomposed errors using an explicit detector-to-component assignment.
 *
 * Existing Stim `^` decomposition groups are preserved after validation. Every
 * existing group must contain detectors from exactly one component. Detectorless
 * groups are rejected because they cannot be assigned unambiguously.
 */
stim::DetectorErrorModel decompose_errors_using_detector_assignment(
    const stim::DetectorErrorModel& dem, const std::vector<int>& detector_components);

}  // namespace tesseract_decoder

#endif  // DEM_DECOMPOSITION_H
