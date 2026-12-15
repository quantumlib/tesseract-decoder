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

#include "multi_pass_tesseract_decoder.h"

#include <cmath>
#include <vector>

#include "dem_decomposition.h"
#include "gtest/gtest.h"

namespace tesseract_decoder {
namespace {

stim::DetectorErrorModel correlated_dem() {
  return stim::DetectorErrorModel(R"DEM(
        error[bridge](0.1) D0 ^ D1 L0
        error[source only](0.01) D0
        error[target only](0.2) D1 L0
        detector D0
        detector D1
        logical_observable L0
    )DEM");
}

stim::DetectorErrorModel asymmetric_component_dem() {
  return stim::DetectorErrorModel(R"DEM(
        error(0.02) D0 D1 L0
        error(0.1) D3 D4 D5 D6 L1
        error(0.02) D3 D4 D6
        error(0.3) D4 D5
        detector D0
        detector D1
        detector D2
        detector D3
        detector D4
        detector D5
        detector D6
        logical_observable L0
        logical_observable L1
  )DEM");
}

stim::DetectorErrorModel order_sensitive_component_dem() {
  return stim::DetectorErrorModel(R"DEM(
        error(0.33) D1 L0
        error(0.18) D3 L0
        error(0.05) D0 L0
        error(0.3) D0 D2
        error(0.15) D0
        error(0.04) D0 D2
        error(0.16) D0 D2
        error(0.29) D1
        error(0.34) D2
        error(0.29) D2
        error(0.15) D6 L1
        error(0.03) D4
        error(0.28) D6
        error(0.04) D7 L1
        error(0.15) D6
        error(0.3) D4 D5 D7
        error(0.25) D6 L1
        error(0.15) D6 D7
        error(0.1) D4 D6
        error(0.23) D4 D7 L1
        detector D0
        detector D1
        detector D2
        detector D3
        detector D4
        detector D5
        detector D6
        detector D7
        logical_observable L0
        logical_observable L1
  )DEM");
}

MultiPassTesseractConfig make_multi_pass_config(
    const stim::DetectorErrorModel& dem, size_t num_passes = 2,
    const std::vector<int>& detector_components = {0, 1},
    const TesseractConfig& component_config = TesseractConfig(),
    SchedulingStrategy strategy = SchedulingStrategy::Causal) {
  MultiPassTesseractConfig config;
  config.component_config = component_config;
  config.component_config.dem = dem;
  config.num_passes = num_passes;
  config.detector_components = detector_components;
  config.strategy = strategy;
  return config;
}

TEST(MultiPassTesseractDecoderTest, ValidatesSupportedShapeAndStrategy) {
  stim::DetectorErrorModel dem = correlated_dem();
  for (size_t passes : {1, 2}) {
    EXPECT_NO_THROW(MultiPassTesseractDecoder(make_multi_pass_config(dem, passes, {4, 9})));
  }
  for (size_t passes : {0, 3}) {
    EXPECT_THROW(MultiPassTesseractDecoder(make_multi_pass_config(dem, passes, {4, 9})),
                 std::invalid_argument);
  }
  EXPECT_THROW(MultiPassTesseractDecoder(make_multi_pass_config(dem, 1, {4})),
               std::invalid_argument);
  EXPECT_THROW(MultiPassTesseractDecoder(make_multi_pass_config(dem, 1, {4, -1})),
               std::invalid_argument);
  EXPECT_THROW(MultiPassTesseractDecoder(make_multi_pass_config(dem, 1, {4, 4})),
               std::invalid_argument);
  EXPECT_THROW(MultiPassTesseractDecoder(make_multi_pass_config(
                   dem, 1, {4, 9}, TesseractConfig(), static_cast<SchedulingStrategy>(999))),
               std::invalid_argument);

  MultiPassTesseractDecoder decoder(make_multi_pass_config(dem, 1, {4, 9}));
  EXPECT_THROW(decoder.decode_result({2}), std::invalid_argument);
}

TEST(MultiPassTesseractDecoderTest, ParsesSchedulingStrategyExactly) {
  EXPECT_EQ(parse_scheduling_strategy("static"), SchedulingStrategy::Static);
  EXPECT_EQ(parse_scheduling_strategy("causal"), SchedulingStrategy::Causal);
  EXPECT_STREQ(scheduling_strategy_name(SchedulingStrategy::Static), "static");
  EXPECT_STREQ(scheduling_strategy_name(SchedulingStrategy::Causal), "causal");
  EXPECT_THROW(parse_scheduling_strategy("STATIC"), std::invalid_argument);
  EXPECT_THROW(parse_scheduling_strategy("unknown"), std::invalid_argument);
  EXPECT_THROW(scheduling_strategy_name(static_cast<SchedulingStrategy>(999)),
               std::invalid_argument);
}

TEST(MultiPassTesseractDecoderTest, MultiPassConfigClassifiesCanonicalBasisTags) {
  MultiPassTesseractConfig config;
  config.component_config.dem = stim::DetectorErrorModel(R"DEM(
        error(0.1) D0
        error(0.2) D1 L0
        detector[{"measure_basis":"X"}] D0
        detector[{"measure_basis":"Z"}] D1
        logical_observable L0
    )DEM");
  config.num_passes = 1;

  MultiPassTesseractDecoder decoder(config);
  DecodeResult result = decoder.decode_result({1});
  EXPECT_EQ(result.predictions, std::vector<int>({0}));
  EXPECT_FALSE(result.predicted_errors_populated);
}

TEST(MultiPassTesseractDecoderTest, CanonicalMeasureBasisIgnoresLowerPriorityMetadata) {
  MultiPassTesseractConfig config;
  config.component_config.dem = stim::DetectorErrorModel(R"DEM(
        error(0.1) D0
        error(0.2) D1 L0
        detector[{"measure_basis":"X","basis":"Z","md":{"measure_basis":"invalid"}}] D0
        detector[{"measure_basis":"Z","basis":false,"md":"invalid","unrelated":5}] D1
        logical_observable L0
    )DEM");
  config.num_passes = 1;

  MultiPassTesseractDecoder decoder(config);
  MultiPassExecutionPlan plan = decoder.get_execution_plan();
  ASSERT_EQ(plan.components.size(), 2);
  EXPECT_FALSE(plan.components[0].affects_observable);
  EXPECT_TRUE(plan.components[1].affects_observable);
  EXPECT_EQ(decoder.decode_result({1}).predictions, std::vector<int>({0}));
}

TEST(MultiPassTesseractDecoderTest, MultiPassConfigRejectsNoncanonicalBasisMetadata) {
  const std::vector<std::string> detector_instructions = {
      R"DEM(detector[{"basis":"X"}] D0)DEM",
      R"DEM(detector[{"md":{"measure_basis":"X"}}] D0)DEM",
      R"DEM(detector[{"md":{"basis":"X"}}] D0)DEM",
      R"DEM(detector(0, 0, 0, 0) D0)DEM",
      R"DEM(detector[{"measure_basis":"Y","basis":"X"}] D0)DEM",
      R"DEM(detector[{"measure_basis":false}] D0)DEM",
      R"DEM(detector[{"measure_basis":null}] D0)DEM",
      R"DEM(detector[not-json] D0)DEM",
      R"DEM(detector[42] D0)DEM",
  };

  for (const std::string& detector_instruction : detector_instructions) {
    SCOPED_TRACE(detector_instruction);
    MultiPassTesseractConfig config;
    config.component_config.dem = stim::DetectorErrorModel(
        ("error(0.1) D0\nerror(0.2) D1 L0\ndetector[{\"measure_basis\":\"Z\"}] D1\n" +
         detector_instruction)
            .c_str());
    config.num_passes = 1;
    EXPECT_THROW((void)MultiPassTesseractDecoder(config), std::invalid_argument);
  }
}

TEST(MultiPassTesseractDecoderTest, BuildsDetectorOrdersFromEachComponentDem) {
  stim::DetectorErrorModel dem = order_sensitive_component_dem();
  constexpr size_t num_det_orders = 3;
  constexpr uint64_t seed = 1;
  const std::vector<int> detector_components = {0, 0, 0, 0, 1, 1, 1, 1};
  TesseractConfig generated_config;
  generated_config.det_beam = 0;
  generated_config.detector_orders =
      make_detector_orders(num_det_orders, DetectorOrder::Method::BFS, seed);
  TwoComponentDem prepared = prepare_two_component_dem(dem, detector_components);
  std::vector<std::unique_ptr<TesseractDecoder>> independent_decoders;
  for (const auto& component_dem : prepared.component_dems) {
    TesseractConfig config = generated_config;
    config.dem = component_dem;
    auto decoder = std::make_unique<TesseractDecoder>(config);
    auto expected_orders =
        build_det_orders(component_dem, num_det_orders, DetectorOrder::Method::BFS, seed);
    ASSERT_EQ(decoder->config.detector_orders.size(), expected_orders.size());
    for (size_t order = 0; order < expected_orders.size(); ++order) {
      EXPECT_TRUE(decoder->config.detector_orders[order].is_resolved());
      EXPECT_EQ(decoder->config.detector_orders[order].get_order(), expected_orders[order]);
    }
    independent_decoders.push_back(std::move(decoder));
  }

  MultiPassTesseractDecoder component_order_decoder(
      make_multi_pass_config(dem, 1, detector_components, generated_config));

  // Different orders need not give different answers. Compare with independently
  // configured component decoders for every syndrome, including empty components.
  for (size_t syndrome = 0; syndrome < (size_t{1} << detector_components.size()); ++syndrome) {
    SCOPED_TRACE(syndrome);
    std::vector<uint64_t> detections;
    std::array<std::vector<uint64_t>, 2> component_detections;
    for (size_t detector = 0; detector < detector_components.size(); ++detector) {
      if (syndrome & (size_t{1} << detector)) {
        detections.push_back(detector);
        component_detections[detector_components[detector]].push_back(detector);
      }
    }
    std::vector<bool> observable_flips(dem.count_observables(), false);
    bool expected_low_confidence = false;
    double expected_cost = 0;
    for (size_t component = 0; component < independent_decoders.size(); ++component) {
      DecodeResult result =
          independent_decoders[component]->decode_result(component_detections[component]);
      for (int observable : result.predictions) {
        observable_flips[observable] = !observable_flips[observable];
      }
      expected_low_confidence |= result.low_confidence;
      expected_cost += result.total_cost;
    }
    std::vector<int> expected_predictions;
    for (size_t observable = 0; observable < observable_flips.size(); ++observable) {
      if (observable_flips[observable]) expected_predictions.push_back(observable);
    }
    DecodeResult result = component_order_decoder.decode_result(detections);
    EXPECT_EQ(result.predictions, expected_predictions);
    EXPECT_EQ(result.low_confidence, expected_low_confidence);
    EXPECT_DOUBLE_EQ(result.total_cost, expected_cost);
  }
}

TEST(MultiPassTesseractDecoderTest, ExecutionPlanReportsComponentSparsifyLimits) {
  TesseractConfig config;
  config.sparsify_errors = true;
  config.sparsify_base_degree = 3;
  MultiPassTesseractDecoder decoder(
      make_multi_pass_config(asymmetric_component_dem(), 1, {0, 0, 0, 1, 1, 1, 1}, config));
  MultiPassExecutionPlan plan = decoder.get_execution_plan();
  ASSERT_EQ(plan.components.size(), 2);
  EXPECT_TRUE(plan.components[0].sparsify_errors);
  EXPECT_TRUE(plan.components[1].sparsify_errors);
  EXPECT_EQ(plan.components[0].sparsify_reactivate_limit, 1);
  EXPECT_EQ(plan.components[1].sparsify_reactivate_limit, 3);
  EXPECT_NE(plan.str().find("sparsify_reactivate_limit=1"), std::string::npos);
  EXPECT_NE(plan.str().find("sparsify_reactivate_limit=3"), std::string::npos);
}

TEST(MultiPassTesseractDecoderTest, HonorsMergeErrorsBothWaysInOnePass) {
  stim::DetectorErrorModel dem(R"DEM(
        error[a](0.1) D0 L0
        error[b](0.2) D0 L0
        error[c](0.1) D1 L1
        error[d](0.2) D1 L1
        detector D0
        detector D1
        logical_observable L0
        logical_observable L1
    )DEM");

  for (bool merge_errors : {false, true}) {
    TesseractConfig config;
    config.merge_errors = merge_errors;
    MultiPassTesseractDecoder decoder(make_multi_pass_config(dem, 1, {0, 1}, config));
    MultiPassExecutionPlan plan = decoder.get_execution_plan();
    EXPECT_EQ(plan.monolithic_statistics.error_mechanism_count, merge_errors ? 2 : 4);
    ASSERT_EQ(plan.components.size(), 2);
    for (size_t component = 0; component < 2; ++component) {
      EXPECT_EQ(plan.components[component].error_mechanism_count, merge_errors ? 1 : 2);
    }
    EXPECT_EQ(decoder.decode_result({0}).predictions, std::vector<int>({0}));
    EXPECT_EQ(decoder.decode_result({1}).predictions, std::vector<int>({1}));
  }
}

TEST(MultiPassTesseractDecoderTest, RejectsUnmergedTwoPassReweighting) {
  TesseractConfig config;
  config.merge_errors = false;

  try {
    MultiPassTesseractDecoder decoder(make_multi_pass_config(correlated_dem(), 2, {0, 1}, config));
    FAIL() << "Expected two-pass decoding with unmerged errors to be rejected.";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("Two-pass decoding requires merge_errors=true"),
              std::string::npos);
  }
}

TEST(MultiPassTesseractDecoderTest, DuplicateMechanismsCreateOneRulePerRetainedSymptom) {
  stim::DetectorErrorModel dem(R"DEM(
        error(0.05) D0 ^ D1 L0
        error(0.1) D0 ^ D1 L0
        error(0.2) D0
        detector D0
        detector D1
        logical_observable L0
    )DEM");
  MultiPassTesseractDecoder decoder(make_multi_pass_config(dem));

  MultiPassExecutionPlan plan = decoder.get_execution_plan();
  ASSERT_EQ(plan.components.size(), 2);
  EXPECT_EQ(plan.components[0].error_mechanism_count, 1);
  EXPECT_EQ(plan.components[1].error_mechanism_count, 1);
  ASSERT_EQ(plan.dependencies.size(), 2);
  EXPECT_EQ(plan.dependencies[0].source_component, 0);
  EXPECT_EQ(plan.dependencies[0].target_component, 1);
  EXPECT_EQ(plan.dependencies[0].rule_count, 1);
  EXPECT_EQ(plan.dependencies[1].source_component, 1);
  EXPECT_EQ(plan.dependencies[1].target_component, 0);
  EXPECT_EQ(plan.dependencies[1].rule_count, 1);

  // The paired mechanisms have aggregate probability 0.14. Together with the
  // one-sided 0.2 mechanism, the source symptom has aggregate probability 0.284.
  double reweighted_probability = 0.14 / 0.284;
  DecodeResult result = decoder.decode_result({0, 1});
  EXPECT_EQ(result.predictions, std::vector<int>({0}));
  EXPECT_NEAR(result.total_cost, -std::log(reweighted_probability / (1 - reweighted_probability)),
              1e-12);
}

TEST(MultiPassTesseractDecoderTest, CausalReweightUsesSafeCapAndReportsFinalPassCost) {
  MultiPassTesseractDecoder decoder(make_multi_pass_config(correlated_dem()));
  EXPECT_EQ(decoder.get_execution_plan().pass_schedule,
            std::vector<std::vector<size_t>>({{0}, {1}}));

  Decoder& decoder_interface = decoder;
  DecodeResult result = decoder_interface.decode_result({0, 1});
  EXPECT_EQ(result.predictions, std::vector<int>({0}));
  EXPECT_TRUE(result.predicted_errors.empty());
  EXPECT_FALSE(result.predicted_errors_populated);
  EXPECT_FALSE(result.low_confidence);
  EXPECT_NEAR(result.total_cost, -std::log(0.499 / 0.501), 1e-12);
  EXPECT_GT(result.total_cost, 0);
}

TEST(MultiPassTesseractDecoderTest, RepeatedSparseShotsDoNotInheritState) {
  TesseractConfig config;
  config.sparsify_errors = true;
  config.sparsify_base_degree = 1;
  MultiPassTesseractDecoder decoder(make_multi_pass_config(correlated_dem(), 2, {0, 1}, config));

  DecodeResult first = decoder.decode_result({0, 1});
  EXPECT_TRUE(decoder.decode_result({}).predictions.empty());
  DecodeResult repeated = decoder.decode_result({0, 1});

  MultiPassTesseractDecoder fresh(make_multi_pass_config(correlated_dem(), 2, {0, 1}, config));
  DecodeResult fresh_result = fresh.decode_result({0, 1});
  EXPECT_EQ(repeated.predictions, first.predictions);
  EXPECT_EQ(repeated.predictions, fresh_result.predictions);
  EXPECT_EQ(repeated.low_confidence, first.low_confidence);
  EXPECT_DOUBLE_EQ(repeated.total_cost, first.total_cost);
  EXPECT_DOUBLE_EQ(repeated.total_cost, fresh_result.total_cost);
}

TEST(MultiPassTesseractDecoderTest, AggregatesLowConfidenceAcrossPasses) {
  TesseractConfig config;
  config.pqlimit = 1;
  MultiPassTesseractDecoder decoder(make_multi_pass_config(correlated_dem(), 2, {0, 1}, config));

  DecodeResult result = decoder.decode_result({0});
  EXPECT_TRUE(result.low_confidence);
}

TEST(MultiPassTesseractDecoderTest, OnePassHasNoReweightingDependencies) {
  MultiPassTesseractDecoder decoder(make_multi_pass_config(correlated_dem(), 1));

  EXPECT_TRUE(decoder.get_execution_plan().dependencies.empty());
}

TEST(MultiPassTesseractDecoderTest, ExecutionPlanIsComputedOnDemand) {
  MultiPassTesseractDecoder decoder(make_multi_pass_config(correlated_dem(), 2, {4, 9}));
  MultiPassExecutionPlan plan = decoder.get_execution_plan();
  EXPECT_EQ(plan.num_passes, 2);
  EXPECT_EQ(plan.components.size(), 2);
  EXPECT_FALSE(plan.components[0].sparsify_errors);
  EXPECT_FALSE(plan.components[1].sparsify_errors);
  EXPECT_EQ(plan.dependencies.size(), 2);
  EXPECT_EQ(plan.pass_schedule, std::vector<std::vector<size_t>>({{0}, {1}}));
  EXPECT_NE(plan.str().find("strategy: causal"), std::string::npos);
  EXPECT_NE(plan.str().find("sparsify_reactivate_limit=disabled"), std::string::npos);
}

TEST(MultiPassTesseractDecoderTest, StaticSchedulerRunsBothComponentsInEveryPass) {
  MultiPassTesseractDecoder decoder(make_multi_pass_config(
      correlated_dem(), 2, {0, 1}, TesseractConfig(), SchedulingStrategy::Static));
  MultiPassExecutionPlan plan = decoder.get_execution_plan();
  EXPECT_EQ(plan.strategy, SchedulingStrategy::Static);
  EXPECT_EQ(plan.pass_schedule, std::vector<std::vector<size_t>>({{0, 1}, {0, 1}}));
  EXPECT_EQ(decoder.decode_result({0, 1}).predictions, std::vector<int>({0}));
}

TEST(MultiPassTesseractDecoderTest, SplitFlagsThreeComponentTwoSidedConditioning) {
  // D0 = Z_flag, D1 = X_stab, D2/D3 = Z_stab.
  // When Z_stab syndrome {D2, D3} fires:
  //   - without flag D0: two single errors (D2, D3 L0) have p^2 = 1e-4 > suppressed 1e-6 -> L0 = 1.
  //   - with flag D0: hook error (D0, D2, D3, no L0) is unlocked to p_cond >> 1e-4 -> L0 = 0.
  stim::DetectorErrorModel dem(R"DEM(
        error(0.01) D0
        error(0.01) D1
        error(0.01) D2
        error(0.01) D3 L0
        error(0.02) D0 D2 D3
        detector[{"measure_basis":"Z","is_flag":true}] D0
        detector[{"measure_basis":"X","is_flag":false}] D1
        detector[{"measure_basis":"Z","is_flag":false}] D2
        detector[{"measure_basis":"Z","is_flag":false}] D3
    )DEM");

  MultiPassTesseractConfig cfg;
  cfg.component_config.dem = dem;
  cfg.multipass_decomposition = MultipassDecomposition::kBasisAndFlag;
  MultiPassTesseractDecoder decoder(cfg);

  MultiPassExecutionPlan plan = decoder.get_execution_plan();
  EXPECT_EQ(plan.components.size(), 3);
  EXPECT_EQ(plan.num_passes, 3);

  // Unflagged {D2, D3} -> chooses D2 + (D3 L0) -> observable 0 flips.
  EXPECT_EQ(decoder.decode_result({2, 3}).predictions, std::vector<int>({0}));
  // Flagged {D0, D2, D3} -> unlocks hook (D2, D3, no L0) -> observable 0 does not flip.
  EXPECT_TRUE(decoder.decode_result({0, 2, 3}).predictions.empty());
  // Re-running unflagged verifies stateless probability restoration across shots.
  EXPECT_EQ(decoder.decode_result({2, 3}).predictions, std::vector<int>({0}));
}

TEST(MultiPassTesseractDecoderTest, SplitFlagsDisambiguatesComplementaryObservableCosets) {
  stim::DetectorErrorModel dem(R"DEM(
        error(0.001) D0
        error(0.001) D1
        error(0.001) D2
        error(0.001) D3 L0
        error(0.02) D0 D2 D3
        error(0.02) D1 D2 D3 L0
        detector[{"measure_basis":"Z","is_flag":true}] D0
        detector[{"measure_basis":"Z","is_flag":true}] D1
        detector[{"measure_basis":"Z","is_flag":false}] D2
        detector[{"measure_basis":"Z","is_flag":false}] D3
    )DEM");

  MultiPassTesseractConfig cfg;
  cfg.component_config.dem = dem;
  cfg.multipass_decomposition = MultipassDecomposition::kBasisAndFlag;
  MultiPassTesseractDecoder decoder(cfg);

  EXPECT_TRUE(decoder.decode_result({0, 2, 3}).predictions.empty());
  EXPECT_EQ(decoder.decode_result({1, 2, 3}).predictions, std::vector<int>({0}));
  EXPECT_TRUE(decoder.decode_result({0, 2, 3}).predictions.empty());
}

TEST(MultiPassTesseractDecoderTest, BasisAndFlagClassifiesChromobiusFourthCoordinateFlags) {
  stim::DetectorErrorModel dem(R"DEM(
        error(0.01) D0
        error(0.01) D1
        error(0.01) D2
        error(0.01) D3 L0
        error(0.02) D0 D2 D3
        detector(0, 0, 0, 6) D0
        detector(1, 0, 0, 0) D1
        detector(2, 0, 0, 3) D2
        detector(3, 0, 0, 4) D3
    )DEM");

  MultiPassTesseractConfig cfg;
  cfg.component_config.dem = dem;
  cfg.multipass_decomposition = MultipassDecomposition::kBasisAndFlag;
  MultiPassTesseractDecoder decoder(cfg);

  MultiPassExecutionPlan plan = decoder.get_execution_plan();
  EXPECT_EQ(plan.components.size(), 3);
  EXPECT_EQ(plan.num_passes, 3);
  EXPECT_EQ(decoder.decode_result({2, 3}).predictions, std::vector<int>({0}));
  EXPECT_TRUE(decoder.decode_result({0, 2, 3}).predictions.empty());
}

TEST(MultiPassTesseractDecoderTest, DisjointKRejectsStaticStrategy) {
  stim::DetectorErrorModel dem(R"DEM(
        error(0.01) D0
        error(0.01) D1
        error(0.01) D2 L0
        detector(0, 0, 0, 6) D0
        detector(1, 0, 0, 0) D1
        detector(2, 0, 0, 3) D2
    )DEM");
  MultiPassTesseractConfig cfg;
  cfg.component_config.dem = dem;
  cfg.multipass_decomposition = MultipassDecomposition::kBasisAndFlag;
  cfg.strategy = SchedulingStrategy::Static;
  EXPECT_THROW(MultiPassTesseractDecoder decoder(cfg), std::invalid_argument);
}

}  // namespace
}  // namespace tesseract_decoder
