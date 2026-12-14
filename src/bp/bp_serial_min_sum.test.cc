#include "bp/bp_serial_min_sum.h"

#include "bp/multi_pass_bp_decoder.h"
#include "bp/tesseract_bp_decoder.h"
#include "gtest/gtest.h"
#include "stim.h"

namespace bp {

const double kLowErrorProb = 0.1;
const double kHighErrorProb = 0.9;
const LLR_INT kPositivePriorLlr = prob_double_to_llr_int(kLowErrorProb);
const LLR_INT kNegativePriorLlr = prob_double_to_llr_int(kHighErrorProb);
const float kNormalizationFactor = 0.875f;

TEST(BpSerialMinSumTest, ConvergesOnSimpleErrors) {
  TannerGraph graph(5, 4,
                    {kPositivePriorLlr, kPositivePriorLlr, kPositivePriorLlr, kPositivePriorLlr,
                     kPositivePriorLlr});
  graph.add_edge(0, 0);
  graph.add_edge(1, 0);
  graph.add_edge(1, 1);
  graph.add_edge(2, 1);
  graph.add_edge(2, 2);
  graph.add_edge(3, 2);
  graph.add_edge(3, 3);
  graph.add_edge(4, 3);
  graph.build();

  std::vector<std::vector<size_t>> batched_syndromes;
  batched_syndromes.push_back({1, 2});  // Shot 0: Error at V2
  batched_syndromes.push_back({0, 3});  // Shot 1: Error at V0, V4
  for (size_t i = 2; i < BP_BATCH_SIZE; i++) batched_syndromes.push_back({});

  std::vector<LLR_INT> batched_posteriors(5 * BP_BATCH_SIZE, 0);

  auto batched_results = bp_serial_min_sum(graph, batched_syndromes, batched_posteriors, 20,
                                           kNormalizationFactor, true);

  EXPECT_TRUE(batched_results[0].converged);
  EXPECT_GT(batched_posteriors[0 * BP_BATCH_SIZE + 0], 0);
  EXPECT_GT(batched_posteriors[1 * BP_BATCH_SIZE + 0], 0);
  EXPECT_LT(batched_posteriors[2 * BP_BATCH_SIZE + 0], 0);
  EXPECT_GT(batched_posteriors[3 * BP_BATCH_SIZE + 0], 0);
  EXPECT_GT(batched_posteriors[4 * BP_BATCH_SIZE + 0], 0);

  EXPECT_TRUE(batched_results[1].converged);
  EXPECT_LT(batched_posteriors[0 * BP_BATCH_SIZE + 1], 0);
  EXPECT_GT(batched_posteriors[1 * BP_BATCH_SIZE + 1], 0);
  EXPECT_GT(batched_posteriors[2 * BP_BATCH_SIZE + 1], 0);
  EXPECT_GT(batched_posteriors[3 * BP_BATCH_SIZE + 1], 0);
  EXPECT_LT(batched_posteriors[4 * BP_BATCH_SIZE + 1], 0);
}

TEST(BpSerialMinSumTest, ConvergesToZeroSyndromeDespiteIncorrectPrior) {
  TannerGraph graph(5, 4,
                    {kPositivePriorLlr, kPositivePriorLlr, kNegativePriorLlr, kPositivePriorLlr,
                     kPositivePriorLlr});
  graph.add_edge(0, 0);
  graph.add_edge(1, 0);
  graph.add_edge(1, 1);
  graph.add_edge(2, 1);
  graph.add_edge(2, 2);
  graph.add_edge(3, 2);
  graph.add_edge(3, 3);
  graph.add_edge(4, 3);
  graph.build();

  std::vector<std::vector<size_t>> batched_syndromes = {{}};
  std::vector<LLR_INT> batched_posteriors(5 * BP_BATCH_SIZE, 0);

  auto results = bp_serial_min_sum(graph, batched_syndromes, batched_posteriors, 20,
                                   kNormalizationFactor, true);

  EXPECT_TRUE(results[0].converged);
  for (size_t v = 0; v < 5; ++v) {
    EXPECT_GT(batched_posteriors[v * BP_BATCH_SIZE + 0], 0);
  }
}

TEST(BpSerialMinSumTest, ConvergesWithRandomSchedulePermutations) {
  TannerGraph graph(5, 4,
                    {kPositivePriorLlr, kPositivePriorLlr, kPositivePriorLlr, kPositivePriorLlr,
                     kPositivePriorLlr});
  graph.add_edge(0, 0);
  graph.add_edge(1, 0);
  graph.add_edge(1, 1);
  graph.add_edge(2, 1);
  graph.add_edge(2, 2);
  graph.add_edge(3, 2);
  graph.add_edge(3, 3);
  graph.add_edge(4, 3);
  graph.build();

  std::vector<std::vector<size_t>> batched_syndromes;
  batched_syndromes.push_back({1, 2});
  batched_syndromes.push_back({0, 3});
  for (size_t i = 2; i < BP_BATCH_SIZE; i++) batched_syndromes.push_back({});

  std::vector<LLR_INT> batched_posteriors(5 * BP_BATCH_SIZE, 0);

  auto batched_results = bp_serial_min_sum(graph, batched_syndromes, batched_posteriors, 20,
                                           kNormalizationFactor, true, true, 12345);

  EXPECT_TRUE(batched_results[0].converged);
  EXPECT_GT(batched_posteriors[0 * BP_BATCH_SIZE + 0], 0);
  EXPECT_GT(batched_posteriors[1 * BP_BATCH_SIZE + 0], 0);
  EXPECT_LT(batched_posteriors[2 * BP_BATCH_SIZE + 0], 0);
  EXPECT_GT(batched_posteriors[3 * BP_BATCH_SIZE + 0], 0);
  EXPECT_GT(batched_posteriors[4 * BP_BATCH_SIZE + 0], 0);

  EXPECT_TRUE(batched_results[1].converged);
  EXPECT_LT(batched_posteriors[0 * BP_BATCH_SIZE + 1], 0);
  EXPECT_GT(batched_posteriors[1 * BP_BATCH_SIZE + 1], 0);
  EXPECT_GT(batched_posteriors[2 * BP_BATCH_SIZE + 1], 0);
  EXPECT_GT(batched_posteriors[3 * BP_BATCH_SIZE + 1], 0);
  EXPECT_LT(batched_posteriors[4 * BP_BATCH_SIZE + 1], 0);
}

TEST(BpSerialMinSumTest, MultiPassBpCorrelatedDemReweighting) {
  stim::DetectorErrorModel dem(R"DEM(
    error(0.1) D0 D1 L0
    error(0.01) D0
    error(0.02) D1 L0
    detector D0
    detector D1
    logical_observable L0
  )DEM");

  BPParams params;
  params.max_iter = 20;
  params.normalization_factor = 0.875f;

  MultiPassBpDecoder decoder(dem, params, /*num_passes=*/2, /*detector_components=*/{0, 1});

  const auto& sched = decoder.pass_schedule();
  ASSERT_EQ(sched.size(), 2);
  EXPECT_EQ(sched[0], std::vector<size_t>{0});
  EXPECT_EQ(sched[1], std::vector<size_t>{1});

  EXPECT_EQ(decoder.num_observables(), 1);
  EXPECT_EQ(decoder.total_detectors(), 2);

  auto res_empty = decoder.decode({});
  ASSERT_EQ(res_empty.size(), 1);
  EXPECT_EQ(res_empty[0], 0);

  auto res_d0 = decoder.decode({0});
  ASSERT_EQ(res_d0.size(), 1);
  EXPECT_EQ(res_d0[0], 0);

  auto res_both = decoder.decode({0, 1});
  ASSERT_EQ(res_both.size(), 1);
  EXPECT_EQ(res_both[0], 1);

  std::vector<std::vector<uint64_t>> batch = {{0, 1}, {}, {0, 1}, {0}, {1}};
  auto batch_res = decoder.decode_batch(batch);
  ASSERT_EQ(batch_res.size(), 5);
  EXPECT_EQ(batch_res[0], std::vector<uint8_t>{1});
  EXPECT_EQ(batch_res[1], std::vector<uint8_t>{0});
  EXPECT_EQ(batch_res[2], std::vector<uint8_t>{1});
  EXPECT_EQ(batch_res[3], std::vector<uint8_t>{0});
  EXPECT_EQ(batch_res[4], std::vector<uint8_t>{1});

  auto prof = decoder.profile();
  EXPECT_GT(prof.num_shots, 0);
  EXPECT_GT(prof.num_decode_calls, 0);

  decoder.reset_profile();
  auto prof_reset = decoder.profile();
  EXPECT_EQ(prof_reset.num_shots, 0);
  EXPECT_EQ(prof_reset.num_decode_calls, 0);
}

TEST(BpSerialMinSumTest, MultiPassBpClassification) {
  stim::DetectorErrorModel dem(R"DEM(
    detector(0, 0, 0, 1.0) D0
    detector(1, 0, 0, 2.0) D1
    detector(0, 0, 0, 4.0) D2
    detector(1, 0, 0, 5.0) D3
    error(0.1) D0 D1 L0
    error(0.1) D2 D3 L1
  )DEM");

  auto classified = classify_detector_components(dem);
  ASSERT_EQ(classified.size(), 4);
  EXPECT_EQ(classified[0], 0);
  EXPECT_EQ(classified[1], 0);
  EXPECT_EQ(classified[2], 1);
  EXPECT_EQ(classified[3], 1);

  BPParams params;
  params.max_iter = 20;
  params.normalization_factor = 0.875f;
  params.osd_order = 0;

  MultiPassBpDecoder decoder(dem, params, /*num_passes=*/1, /*detector_components=*/{});

  const auto& sched = decoder.pass_schedule();
  ASSERT_EQ(sched.size(), 1);
  EXPECT_EQ(sched[0], (std::vector<size_t>{0, 1}));

  EXPECT_EQ(decoder.total_detectors(), 4);
  EXPECT_EQ(decoder.num_observables(), 2);

  auto res0 = decoder.decode({0, 1});
  ASSERT_EQ(res0.size(), 2);
  EXPECT_EQ(res0[0], 1);
  EXPECT_EQ(res0[1], 0);

  auto res1 = decoder.decode({2, 3});
  ASSERT_EQ(res1.size(), 2);
  EXPECT_EQ(res1[0], 0);
  EXPECT_EQ(res1[1], 1);

  auto res2 = decoder.decode({0, 1, 2, 3});
  ASSERT_EQ(res2.size(), 2);
  EXPECT_EQ(res2[0], 1);
  EXPECT_EQ(res2[1], 1);

  auto osd_prof = decoder.osd_profile();
  EXPECT_GT(osd_prof.num_calls, 0);
}

TEST(BpSerialMinSumTest, MultiPassBpBasisTagClassification) {
  stim::DetectorErrorModel dem(R"DEM(
    detector[{"measure_basis": "X"}] D0
    detector[{"measure_basis": "X"}] D1
    detector[{"measure_basis": "Z"}] D2
    detector[{"measure_basis": "Z"}] D3
    error(0.1) D0 D1
    error(0.1) D2 D3
  )DEM");

  auto classified = classify_detector_components(dem);
  ASSERT_EQ(classified.size(), 4);
  EXPECT_EQ(classified[0], 0);
  EXPECT_EQ(classified[1], 0);
  EXPECT_EQ(classified[2], 1);
  EXPECT_EQ(classified[3], 1);
}

TEST(BpSerialMinSumTest, UnifiedDefaults) {
  // These values define the default Multi-Pass BP-OSD configuration shared by the CLI, the C++
  // API and the Python/Sinter bindings. Changing them changes published benchmark semantics.
  BPParams p;
  EXPECT_EQ(p.max_iter, 20);
  EXPECT_FLOAT_EQ(p.normalization_factor, 0.75f);
  EXPECT_EQ(p.osd_order, 10);
  EXPECT_EQ(p.osd_weight, 2);
  EXPECT_EQ(p.bp_reweight_mode, BpReweightMode::kHard);
  EXPECT_EQ(p.bp_mode, BpMode::kFull);
  EXPECT_TRUE(p.stop_at_convergence);
  EXPECT_TRUE(p.random_schedule);
  EXPECT_TRUE(p.bp_serial_schedule);
  EXPECT_TRUE(p.bp_simd_batch);
  EXPECT_TRUE(p.bp_merge_duplicates);
  EXPECT_FALSE(p.bp_compaction);
  EXPECT_TRUE(p.osd_early_exit);
  EXPECT_TRUE(p.osd_col_truncation);
  EXPECT_TRUE(p.osd_partial_sort);
  EXPECT_FLOAT_EQ(p.osd_truncation_factor, 1.2f);
  EXPECT_FALSE(p.osd_cluster_decompose);
  EXPECT_TRUE(p.osd_bitpack);
  EXPECT_TRUE(p.use_soft_reweighting);

  EXPECT_FALSE(DEFAULT_MULTIPASS);
  EXPECT_EQ(DEFAULT_NUM_PASSES, 2);
  MultiPassBpConfig mp;
  EXPECT_EQ(mp.num_passes, 2);
  EXPECT_TRUE(mp.soft_reweight);
  EXPECT_EQ(mp.params, BPParams());

  EXPECT_EQ(BPParams::Osd(), BPParams());
}

TEST(BpSerialMinSumTest, BpParamsPresetsAndClusterOsd) {
  stim::DetectorErrorModel dem(R"DEM(
    error(0.1) D0 D1 L0
    error(0.05) D1 D2 L0
    error(0.05) D0 D2
    detector D0
    detector D1
    detector D2
    logical_observable L0
  )DEM");

  BPParams osd_params = BPParams::Osd(10);
  EXPECT_EQ(osd_params.max_iter, 10);
  EXPECT_EQ(osd_params.osd_order, DEFAULT_OSD_ORDER);
  EXPECT_EQ(osd_params.osd_weight, DEFAULT_OSD_WEIGHT);

  BPParams osd_override = BPParams::Osd(15, 24, 3);
  EXPECT_EQ(osd_override.max_iter, 15);
  EXPECT_EQ(osd_override.osd_order, 24);
  EXPECT_EQ(osd_override.osd_weight, 3);

  BPParams fast_params = BPParams::Fast(5);
  EXPECT_EQ(fast_params.max_iter, 5);
  EXPECT_EQ(fast_params.osd_order, 10);
  EXPECT_EQ(fast_params.osd_weight, 0);
  EXPECT_TRUE(fast_params.osd_early_exit);

  TesseractBpDecoder dec_osd(dem, osd_params);
  auto post_osd = dec_osd.create_post_processor();
  ASSERT_NE(post_osd, nullptr);
  auto res = dec_osd.decode({0, 1}, post_osd);
  ASSERT_EQ(res.size(), 1);
  EXPECT_EQ(res[0], 1);
}

TEST(BpSerialMinSumTest, WavefrontBpMatchesFullBpOnSingleAndDisconnectedClusters) {
  stim::DetectorErrorModel dem(R"DEM(
    error(0.001) D0
    error(0.001) D0 D1 L0
    error(0.001) D1 D2
    error(0.001) D2 D3
    error(0.001) D3 D4
    error(0.001) D4 D5
    error(0.001) D5 D6
    error(0.001) D6 D7 L0
    error(0.001) D7
    detector D0
    detector D1
    detector D2
    detector D3
    detector D4
    detector D5
    detector D6
    detector D7
    logical_observable L0
  )DEM");

  std::vector<std::vector<uint64_t>> batch = {{0, 1}, {6, 7}, {0, 1, 6, 7}, {}};

  BPParams full_params = BPParams::Osd(15);
  TesseractBpDecoder dec_full(dem, full_params);
  auto expected = dec_full.decode_batch(batch);

  BPParams wf_params = full_params;
  wf_params.bp_mode = BpMode::kWavefront;
  TesseractBpDecoder dec_wf(dem, wf_params);
  auto actual = dec_wf.decode_batch(batch);
  EXPECT_EQ(actual, expected);
}

TEST(BpSerialMinSumTest, AblationFlagsSimdCompactionAndFlooding) {
  stim::DetectorErrorModel dem(R"DEM(
    error(0.01) D0
    error(0.01) D0 D1 L0
    error(0.01) D1 D2
    error(0.01) D2 D3
    error(0.01) D3 D4
    error(0.01) D4 D5
    error(0.01) D5 D6
    error(0.01) D6 D7 L0
    error(0.01) D7
    detector D0
    detector D1
    detector D2
    detector D3
    detector D4
    detector D5
    detector D6
    detector D7
    logical_observable L0
  )DEM");

  std::vector<std::vector<uint64_t>> batch(24);
  for (size_t i = 0; i < 24; ++i) {
    if (i % 4 == 0)
      batch[i] = {0, 1};
    else if (i % 4 == 1)
      batch[i] = {2, 5};
    else if (i % 4 == 2)
      batch[i] = {0, 7};
    else
      batch[i] = {};
  }

  // A1: scalar, no compaction
  BPParams p_a1 = BPParams::Osd(15, 10, 2);
  p_a1.bp_simd_batch = false;
  p_a1.bp_compaction = false;
  TesseractBpDecoder dec_a1(dem, p_a1);
  auto res_a1 = dec_a1.decode_batch(batch, dec_a1.create_post_processor());

  // A2: 16-lane SIMD, no compaction
  BPParams p_a2 = BPParams::Osd(15, 10, 2);
  p_a2.bp_simd_batch = true;
  p_a2.bp_compaction = false;
  TesseractBpDecoder dec_a2(dem, p_a2);
  auto res_a2 = dec_a2.decode_batch(batch, dec_a2.create_post_processor());

  // A3: 16-lane SIMD, with compaction
  BPParams p_a3 = BPParams::Osd(15, 10, 2);
  p_a3.bp_simd_batch = true;
  p_a3.bp_compaction = true;
  TesseractBpDecoder dec_a3(dem, p_a3);
  auto res_a3 = dec_a3.decode_batch(batch, dec_a3.create_post_processor());

  EXPECT_EQ(res_a1, res_a2);
  EXPECT_EQ(res_a2, res_a3);

  // Flooding schedule (--no-bp-serial)
  BPParams p_flood = BPParams::Osd(20, 10, 2);
  p_flood.bp_serial_schedule = false;
  p_flood.random_schedule = false;
  TesseractBpDecoder dec_flood(dem, p_flood);
  auto res_flood = dec_flood.decode_batch(batch, dec_flood.create_post_processor());
  EXPECT_EQ(res_flood.size(), batch.size());
}

TEST(BpSerialMinSumTest, HybridSoftLlrReweightingBreaksPass0Symmetry) {
  // Component 0 (D0) has two nearly-symmetric candidate correlated errors:
  // e_tie1 (p=0.050, D0 ^ D1 L0) and e_tie2 (p=0.049, D0 ^ D2).
  // In Pass 0 (D0 only), e_tie1 wins slightly, leaving e_tie2 near q ~ 0.49.
  // In Pass 1 (D1, D2), syndrome {D0, D2} requires e_tie2 on D2.
  // Verify kSoftLlr and kSoftLlrPure both solve {D0, D2} cleanly across OSD and pure BP.
  stim::DetectorErrorModel dem(R"DEM(
    error(0.050) D0 ^ D1 L0
    error(0.049) D0 ^ D2
    detector D0
    detector D1
    detector D2
    logical_observable L0
  )DEM");

  for (BpReweightMode mode : {BpReweightMode::kSoftLlr, BpReweightMode::kSoftLlrPure}) {
    BPParams params;
    params.max_iter = 20;
    params.normalization_factor = 0.875f;
    params.bp_reweight_mode = mode;

    MultiPassBpDecoder decoder(dem, params, /*num_passes=*/2, /*detector_components=*/{0, 1, 1});
    EXPECT_EQ(decoder.decode({0, 1}), (std::vector<uint8_t>{1}));
    EXPECT_EQ(decoder.decode({0, 2}), (std::vector<uint8_t>{0}));
  }
}

}  // namespace bp
