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

#include <array>
#include <limits>
#include <string>
#include <vector>

#include "gtest/gtest.h"

namespace tesseract_decoder {
namespace {

TEST(DemDecompositionTest, PreservesExistingGroupsAndTags) {
  stim::DetectorErrorModel dem(R"DEM(
        error[physical mechanism](0.1) D0 L0 ^ D1 L1
        detector[x detector](1, 2) D0
        detector[z detector](3, 4) D1
        logical_observable L0
        logical_observable L1
    )DEM");

  EXPECT_EQ(decompose_errors_using_detector_assignment(dem, {0, 1}).str(), dem.str());
}

TEST(DemDecompositionTest, DecomposesUniqueObservableAssignmentAndPreservesTag) {
  stim::DetectorErrorModel dem(R"DEM(
        error[x evidence](0.01) D0 L0
        error[z evidence](0.02) D1 L1
        error[correlated](0.1) D0 D1 L0 L1
        detector D0
        detector D1
        logical_observable L0
        logical_observable L1
    )DEM");
  stim::DetectorErrorModel expected(R"DEM(
        error[x evidence](0.01) D0 L0
        error[z evidence](0.02) D1 L1
        error[correlated](0.1) D0 L0 ^ D1 L1
        detector D0
        detector D1
        logical_observable L0
        logical_observable L1
    )DEM");

  EXPECT_EQ(decompose_errors_using_detector_assignment(dem, {0, 1}).str(), expected.str());
}

TEST(DemDecompositionTest, DecomposesUniqueAssignmentWithOneMissingComponent) {
  stim::DetectorErrorModel dem(R"DEM(
        error[x evidence](0.01) D0 L0
        error[correlated](0.1) D0 D1 L0 L1
        detector D0
        detector D1
        logical_observable L0
        logical_observable L1
    )DEM");
  stim::DetectorErrorModel expected(R"DEM(
        error[x evidence](0.01) D0 L0
        error[correlated](0.1) D0 L0 ^ D1 L1
        detector D0
        detector D1
        logical_observable L0
        logical_observable L1
    )DEM");

  EXPECT_EQ(decompose_errors_using_detector_assignment(dem, {0, 1}), expected);
}

TEST(DemDecompositionTest, RejectsImpossibleObservableAssignment) {
  stim::DetectorErrorModel dem(R"DEM(
        error[x evidence](0.01) D0 L0
        error[z evidence](0.02) D1 L1
        error[impossible assignment](0.1) D0 D1 L0
        detector D0
        detector D1
        logical_observable L0
        logical_observable L1
    )DEM");

  try {
    (void)decompose_errors_using_detector_assignment(dem, {0, 1});
    FAIL() << "Expected an impossible observable assignment to be rejected.";
  } catch (const std::invalid_argument& ex) {
    std::string message = ex.what();
    EXPECT_NE(message.find("no consistent observable decomposition"), std::string::npos);
    EXPECT_NE(message.find("error[impossible assignment](0.1) D0 D1 L0"), std::string::npos);
  }
}

TEST(DemDecompositionTest, RejectsAmbiguousObservableAssignment) {
  stim::DetectorErrorModel dem(R"DEM(
        error[x no logical](0.01) D0
        error[x logical](0.02) D0 L0
        error[z no logical](0.03) D1
        error[z logical](0.04) D1 L0
        error[ambiguous assignment](0.1) D0 D1 L0
        detector D0
        detector D1
        logical_observable L0
    )DEM");

  try {
    (void)decompose_errors_using_detector_assignment(dem, {0, 1});
    FAIL() << "Expected an ambiguous observable assignment to be rejected.";
  } catch (const std::invalid_argument& ex) {
    std::string message = ex.what();
    EXPECT_NE(message.find("multiple consistent observable decompositions"), std::string::npos);
    EXPECT_NE(message.find("error[ambiguous assignment](0.1) D0 D1 L0"), std::string::npos);
  }
}

TEST(DemDecompositionTest, RejectsMultipleMissingComponentsAsAmbiguous) {
  stim::DetectorErrorModel dem(R"DEM(
        error[missing evidence](0.1) D0 D1 L0
        detector D0
        detector D1
        logical_observable L0
    )DEM");

  try {
    (void)decompose_errors_using_detector_assignment(dem, {0, 1});
    FAIL() << "Expected missing evidence for both components to be rejected as ambiguous.";
  } catch (const std::invalid_argument& ex) {
    std::string message = ex.what();
    EXPECT_NE(message.find("multiple consistent observable decompositions"), std::string::npos);
    EXPECT_NE(message.find("error[missing evidence](0.1) D0 D1 L0"), std::string::npos);
  }
}

TEST(DemDecompositionTest, RejectsMixedAndDetectorlessExistingGroups) {
  stim::DetectorErrorModel mixed(R"DEM(
        error[mixed group](0.1) D0 D1 ^ D0
        detector D0
        detector D1
    )DEM");
  EXPECT_THROW(decompose_errors_using_detector_assignment(mixed, {0, 1}), std::invalid_argument);

  stim::DetectorErrorModel logical_only_group(R"DEM(
        error[logical only group](0.1) L0 ^ D0
        detector D0
        detector D1
        logical_observable L0
    )DEM");
  EXPECT_THROW(decompose_errors_using_detector_assignment(logical_only_group, {0, 1}),
               std::invalid_argument);

  stim::DetectorErrorModel logical_only_error(R"DEM(
        error[logical only](0.1) L0
        detector D0
        detector D1
        logical_observable L0
    )DEM");
  EXPECT_THROW(decompose_errors_using_detector_assignment(logical_only_error, {0, 1}),
               std::invalid_argument);
}

TEST(DemDecompositionTest, SplitKeepsSameComponentGroupsInOneTaggedMechanism) {
  stim::DetectorErrorModel dem(R"DEM(
        error[physical mechanism](0.1) D0 L0 ^ D1 L1 ^ D2
        detector[x0](1) D0
        detector[x1](2) D1
        detector[z](3) D2
        logical_observable L0
        logical_observable L1
  )DEM");

  TwoComponentDem components = prepare_two_component_dem(dem, {7, 7, 9});
  stim::DetectorErrorModel expected_7(R"DEM(
        error[physical mechanism](0.1) D0 L0 ^ D1 L1
        detector[x0](1) D0
        detector[x1](2) D1
        detector[z](3) D2
        logical_observable L0
        logical_observable L1
    )DEM");
  stim::DetectorErrorModel expected_9(R"DEM(
        error[physical mechanism](0.1) D2
        detector[x0](1) D0
        detector[x1](2) D1
        detector[z](3) D2
        logical_observable L0
        logical_observable L1
    )DEM");

  EXPECT_EQ(components.assignment_labels, (std::array<int, 2>{7, 9}));
  EXPECT_EQ(components.component_dems[0], expected_7);
  EXPECT_EQ(components.component_dems[1], expected_9);
}

TEST(DemDecompositionTest, SplitRejectsCancellationToDetectorlessComponent) {
  stim::DetectorErrorModel dem(R"DEM(
        error[cancels](0.1) D0 ^ D0 ^ D1
        detector D0
        detector D1
    )DEM");
  EXPECT_THROW(prepare_two_component_dem(dem, {0, 1}), std::invalid_argument);
}

TEST(DemDecompositionTest, ValidatesExplicitAssignments) {
  stim::DetectorErrorModel dem(R"DEM(
        error(0.1) D0
        detector D0
        detector D1
    )DEM");
  EXPECT_THROW(decompose_errors_using_detector_assignment(dem, {0}), std::invalid_argument);
  EXPECT_THROW(decompose_errors_using_detector_assignment(dem, {0, -1}), std::invalid_argument);
  EXPECT_THROW(decompose_errors_using_detector_assignment(dem, {0, 0}), std::invalid_argument);

  stim::DetectorErrorModel three_detector_dem("error(0.1) D0\ndetector D1\ndetector D2");
  EXPECT_THROW(decompose_errors_using_detector_assignment(three_detector_dem, {0, 1, 2}),
               std::invalid_argument);
}

TEST(DemDecompositionTest, ClassifiesFlagDetectorsFromJsonAndFifthCoordinate) {
  stim::DetectorErrorModel json_dem(R"DEM(
        error(0.01) D0 D2
        error(0.01) D1 D3 L0
        detector[{"measure_basis":"X","is_flag":true}](0, 0, 0) D0
        detector[{"measure_basis":"Z","is_flag":true}](1, 0, 0) D1
        detector[{"measure_basis":"X","is_flag":false}](0, 1, 0) D2
        detector[{"measure_basis":"Z","is_flag":false}](1, 1, 0) D3
    )DEM");
  auto fc = classify_detector_components_with_flags(json_dem);
  EXPECT_EQ(fc.detector_components, (std::vector<int>{0, 1, 2, 3}));
  EXPECT_EQ(fc.flag_components, (std::vector<int>{0, 1}));

  // 5th-coordinate convention (coords[4] != 0 marks flag detectors).
  stim::DetectorErrorModel coord_dem(R"DEM(
        error(0.01) D0 D1 L0
        detector[{"measure_basis":"Z"}](0, 0, 0, -1, 1) D0
        detector[{"measure_basis":"Z"}](1, 0, 0, 3, 0) D1
        detector[{"measure_basis":"X"}](2, 0, 0, 0, 0) D2
    )DEM");
  auto fc_coord = classify_detector_components_with_flags(coord_dem);
  EXPECT_EQ(fc_coord.detector_components, (std::vector<int>{1, 3, 2}));
  EXPECT_EQ(fc_coord.flag_components, (std::vector<int>{1}));

  // Unflagged DEM returns empty so callers fall back to 2-component decoding.
  stim::DetectorErrorModel no_flag_dem(R"DEM(
        error(0.01) D0
        error(0.01) D1 L0
        detector[{"measure_basis":"X"}](0, 0, 0) D0
        detector[{"measure_basis":"Z"}](1, 0, 0) D1
    )DEM");
  EXPECT_TRUE(classify_detector_components_with_flags(no_flag_dem).detector_components.empty());
}

TEST(DemDecompositionTest, ParsesMultipassDecompositionNames) {
  EXPECT_EQ(parse_multipass_decomposition("basis"), MultipassDecomposition::kBasis);
  EXPECT_EQ(parse_multipass_decomposition("basis-and-flag"), MultipassDecomposition::kBasisAndFlag);
  EXPECT_EQ(parse_multipass_decomposition("basis_and_flag"), MultipassDecomposition::kBasisAndFlag);
  EXPECT_STREQ(multipass_decomposition_name(MultipassDecomposition::kBasis), "basis");
  EXPECT_STREQ(multipass_decomposition_name(MultipassDecomposition::kBasisAndFlag),
               "basis-and-flag");
  EXPECT_THROW(parse_multipass_decomposition("BASIS"), std::invalid_argument);
  EXPECT_THROW(parse_multipass_decomposition("unknown"), std::invalid_argument);
  EXPECT_THROW(parse_multipass_decomposition(""), std::invalid_argument);
}

TEST(DemDecompositionTest, ClassifiesChromobiusFourthCoordinateFlags) {
  stim::DetectorErrorModel full_dem(R"DEM(
        error(0.01) D0
        error(0.01) D3 L0
        detector(0, 0, 0, 0) D0
        detector(0, 0, 0, 1) D1
        detector(0, 0, 0, 2) D2
        detector(0, 0, 0, 3) D3
        detector(0, 0, 0, 4) D4
        detector(0, 0, 0, 5) D5
        detector(0, 0, 0, 6) D6
        detector(0, 0, 0, 7) D7
        detector(0, 0, 0, 8) D8
        detector(0, 0, 0, 9) D9
        detector(0, 0, 0, 10) D10
        detector(0, 0, 0, 11) D11
    )DEM");
  auto fc = classify_detector_components_with_flags(full_dem);
  EXPECT_EQ(fc.detector_components, (std::vector<int>{2, 2, 2, 3, 3, 3, 1, 1, 1, 0, 0, 0}));
  EXPECT_EQ(fc.flag_components, (std::vector<int>{0, 1}));

  // 3-class (Z_flag + X_stab + Z_stab).
  stim::DetectorErrorModel z_flag_only(R"DEM(
        error(0.01) D0 D1 D2 L0
        detector(0, 0, 0, 2) D0
        detector(0, 0, 0, 4) D1
        detector(0, 0, 0, 7) D2
    )DEM");
  auto fc_z = classify_detector_components_with_flags(z_flag_only);
  EXPECT_EQ(fc_z.detector_components, (std::vector<int>{2, 3, 1}));
  EXPECT_EQ(fc_z.flag_components, (std::vector<int>{1}));

  // Unflagged Chromobius 0..5 only returns empty so callers fall back to 2 components.
  stim::DetectorErrorModel unflagged_chromobius(R"DEM(
        error(0.01) D0
        error(0.01) D1 L0
        detector(0, 0, 0, 0) D0
        detector(0, 0, 0, 1) D1
        detector(0, 0, 0, 3) D2
        detector(0, 0, 0, 5) D3
    )DEM");
  EXPECT_TRUE(
      classify_detector_components_with_flags(unflagged_chromobius).detector_components.empty());

  // Single-component all-flags returns empty.
  stim::DetectorErrorModel single_comp(R"DEM(
        error(0.01) D0 D1
        detector(0, 0, 0, 6) D0
        detector(0, 0, 0, 7) D1
    )DEM");
  EXPECT_TRUE(classify_detector_components_with_flags(single_comp).detector_components.empty());

  // Non-integer, out-of-range, or missing 4th coordinates return empty.
  for (const char* bad_det : {
           "detector(0, 0, 0, 9.5) D0",
           "detector(0, 0, 0, -1) D0",
           "detector(0, 0, 0, 12) D0",
           "detector(0, 0, 0) D0",
       }) {
    stim::DetectorErrorModel bad_dem((std::string(bad_det) + "\ndetector(1, 0, 0, 3) D1").c_str());
    EXPECT_TRUE(classify_detector_components_with_flags(bad_dem).detector_components.empty());
  }

  stim::DetectorErrorModel nan_dem;
  const std::vector<double> nan_coords = {0.0, 0.0, 0.0, std::numeric_limits<double>::quiet_NaN()};
  const std::vector<double> ok_coords = {1.0, 0.0, 0.0, 3.0};
  nan_dem.append_detector_instruction(nan_coords, stim::DemTarget::relative_detector_id(0), "");
  nan_dem.append_detector_instruction(ok_coords, stim::DemTarget::relative_detector_id(1), "");
  EXPECT_TRUE(classify_detector_components_with_flags(nan_dem).detector_components.empty());

  // Explicit JSON is_flag=false takes precedence over coords[3] in 6..11.
  stim::DetectorErrorModel explicit_json_false(R"DEM(
        error(0.01) D0
        error(0.01) D1 L0
        detector[{"measure_basis":"X","is_flag":false}](0, 0, 0, 9) D0
        detector[{"measure_basis":"Z","is_flag":false}](1, 0, 0, 3) D1
    )DEM");
  EXPECT_TRUE(
      classify_detector_components_with_flags(explicit_json_false).detector_components.empty());
}

TEST(DemDecompositionTest, DisjointKTwoSidedFlagConditioningAndAutoCausalOrder) {
  // D0 = X_stab (label 2), D1 = Z_flag (label 1), D2/D3 = Z_stab (label 3).
  // Hook error (D1, D2, D3, L0) only occurs with Z_flag D1.
  // Mixed error (D0, D1, D2, D3, L0) touches X_stab, Z_flag, and Z_stab.
  // Unflagged Y error (D0, D2) touches X_stab and Z_stab without Z_flag.
  stim::DetectorErrorModel dem(R"DEM(
        error(0.02) D0
        error(0.02) D1
        error(0.02) D2
        error(0.02) D3 L0
        error(0.01) D1 D2 D3 L0
        error(0.005) D0 D1 D2 D3 L0
        error(0.01) D0 D2
        detector[{"measure_basis":"X","is_flag":false}] D0
        detector[{"measure_basis":"Z","is_flag":true}] D1
        detector[{"measure_basis":"Z","is_flag":false}] D2
        detector[{"measure_basis":"Z","is_flag":false}] D3
    )DEM");

  auto prep = prepare_disjoint_component_dem(
      dem, /*detector_components=*/{2, 1, 3, 3}, /*component_order=*/{},
      /*flag_components=*/{1}, /*suppressed_prob=*/1e-6, /*compact_local_ids=*/true);

  // Automatic causal order: flags (1) -> non-obs stab (2) -> obs stab (3).
  EXPECT_EQ(prep.num_components, 3);
  EXPECT_EQ(prep.assignment_labels, (std::vector<int>{1, 2, 3}));
  EXPECT_EQ(prep.is_flag, (std::vector<bool>{true, false, false}));
  EXPECT_EQ(prep.affects_observable, (std::vector<bool>{false, false, true}));

  // In Z_stab (exec idx 2), the flag-only hook mechanism {local 0, local 1} (global D2, D3)
  // must be suppressed to 1e-6.
  bool found_suppressed_hook = false;
  for (const auto& inst : prep.component_dems[2].flattened().instructions) {
    if (inst.type != stim::DemInstructionType::DEM_ERROR) continue;
    std::vector<uint64_t> dets;
    for (const auto& t : inst.target_data) {
      if (t.is_relative_detector_id()) dets.push_back(t.val());
    }
    if (dets == std::vector<uint64_t>({0, 1})) {
      found_suppressed_hook = true;
      EXPECT_NEAR(inst.arg_data[0], 1e-6, 1e-12);
    }
  }
  EXPECT_TRUE(found_suppressed_hook);

  // Check edges: Z_flag (0) -> Z_stab (2) must unlock {D2, D3}, whereas
  // X_stab (1) -> Z_stab (2) must exclude Z_flag-guarded {D2, D3} and only
  // transfer unflagged {D2}.
  bool flag_unlocks_hook = false;
  bool xstab_leaks_hook = false;
  bool xstab_reweights_unflagged = false;
  for (const auto& edge : prep.reweight_edges) {
    if (edge.source_component == 0 && edge.target_component == 2) {
      for (const auto& tr : edge.transfers) {
        if (tr.target_global_detectors == std::vector<uint32_t>({2, 3})) {
          flag_unlocks_hook = true;
          EXPECT_GT(tr.conditional_probability, 0.1);
        }
      }
    }
    if (edge.source_component == 1 && edge.target_component == 2) {
      for (const auto& tr : edge.transfers) {
        if (tr.target_global_detectors == std::vector<uint32_t>({2, 3})) {
          xstab_leaks_hook = true;
        }
        if (tr.target_global_detectors == std::vector<uint32_t>({2})) {
          xstab_reweights_unflagged = true;
        }
      }
    }
  }
  EXPECT_TRUE(flag_unlocks_hook);
  EXPECT_FALSE(xstab_leaks_hook);
  EXPECT_TRUE(xstab_reweights_unflagged);
}

TEST(DemDecompositionTest, DisjointKValidatesInputs) {
  stim::DetectorErrorModel dem("error(0.1) D0\nerror(0.1) D1\nerror(0.1) D2 L0");
  EXPECT_THROW(prepare_disjoint_component_dem(dem, {0, 1, 2}, {0, 1}), std::invalid_argument);
  EXPECT_THROW(prepare_disjoint_component_dem(dem, {0, 1, 2}, {0, 1, 9}), std::invalid_argument);
  EXPECT_THROW(prepare_disjoint_component_dem(dem, {0, 1, 2}, {}, {9}), std::invalid_argument);
  EXPECT_THROW(prepare_disjoint_component_dem(dem, {0, 1, 2}, {}, {0}, 0.0), std::invalid_argument);
  EXPECT_THROW(prepare_disjoint_component_dem(dem, {0, 1, 2}, {}, {0}, 0.5), std::invalid_argument);
}

TEST(DemDecompositionTest, ParseDetectorTagRespectsTopLevelAndMdPrecedence) {
  auto both = parse_detector_tag(
      R"({"measure_basis":"X","is_flag":true,"md":{"measure_basis":"Z","is_flag":false}})");
  EXPECT_TRUE(both.has_basis);
  EXPECT_TRUE(both.is_x_basis);
  EXPECT_TRUE(both.has_is_flag);
  EXPECT_TRUE(both.is_flag);

  auto mixed = parse_detector_tag(R"({"measure_basis":"X","md":{"is_flag":true}})");
  EXPECT_TRUE(mixed.has_basis);
  EXPECT_TRUE(mixed.is_x_basis);
  EXPECT_TRUE(mixed.has_is_flag);
  EXPECT_TRUE(mixed.is_flag);

  auto fallback_md = parse_detector_tag(R"({"md":{"basis":"Z","is_flag":false}})");
  EXPECT_TRUE(fallback_md.has_basis);
  EXPECT_FALSE(fallback_md.is_x_basis);
  EXPECT_TRUE(fallback_md.has_is_flag);
  EXPECT_FALSE(fallback_md.is_flag);
}

TEST(DemDecompositionTest, PrepareDisjointPreservesTrailingLogicalObservableDeclarations) {
  stim::DetectorErrorModel dem(R"DEM(
        error(0.01) D0 L0
        error(0.01) D1
        error(0.01) D2
        logical_observable L2
        detector[{"measure_basis":"Z","is_flag":true}] D0
        detector[{"measure_basis":"X","is_flag":false}] D1
        detector[{"measure_basis":"Z","is_flag":false}] D2
    )DEM");
  for (bool compact : {true, false}) {
    auto prep = prepare_disjoint_component_dem(dem, {0, 1, 2}, {}, {0}, 1e-6, compact);
    for (size_t c = 0; c < prep.num_components; ++c) {
      EXPECT_EQ(prep.component_dems[c].count_observables(), 3u);
    }
  }
}

}  // namespace
}  // namespace tesseract_decoder
