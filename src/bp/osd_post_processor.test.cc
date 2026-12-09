#include "bp/osd_post_processor.h"

#include <gtest/gtest.h>

#include "bp/bp_params.h"
#include "bp/multi_pass_bp_decoder.h"
#include "bp/tesseract_bp_decoder.h"
#include "stim.h"

namespace bp {

TEST(OsdPostProcessorTest, BasicOSD0) {
  size_t num_vars = 3;
  size_t num_checks = 2;

  std::vector<LLR_INT> priors = {llr_double_to_int(5.0), llr_double_to_int(0.5),
                                 llr_double_to_int(-10.0)};

  TannerGraph graph(num_vars, num_checks, priors);
  graph.add_edge(0, 0);
  graph.add_edge(1, 0);
  graph.add_edge(1, 1);
  graph.add_edge(2, 1);
  graph.build();

  std::vector<uint64_t> detection_events = {0};
  std::vector<std::vector<int>> hyperedge_observables = {{0}, {0}, {0}};

  OsdPostProcessor osd(graph, 0, 0);
  BPResult result{false, 10};

  std::vector<LLR_INT> posteriors = priors;
  auto obs_correction = osd.process(result, posteriors, detection_events, hyperedge_observables);

  ASSERT_EQ(obs_correction.size(), 1);
  EXPECT_EQ(obs_correction[0], 0);
}

TEST(OsdPostProcessorTest, OSD1Improvement) {
  size_t num_vars = 3;
  size_t num_checks = 2;

  std::vector<LLR_INT> priors = {llr_double_to_int(1.0), llr_double_to_int(1.0),
                                 llr_double_to_int(1.5)};

  TannerGraph graph(num_vars, num_checks, priors);
  graph.add_edge(0, 0);
  graph.add_edge(1, 1);
  graph.add_edge(2, 0);
  graph.add_edge(2, 1);
  graph.build();

  std::vector<uint64_t> detection_events = {0, 1};
  std::vector<std::vector<int>> hyperedge_observables = {{0}, {0}, {0}};

  BPResult result{false, 10};
  std::vector<LLR_INT> posteriors = priors;

  OsdPostProcessor osd0(graph, 10, 0);
  auto obs0 = osd0.process(result, posteriors, detection_events, hyperedge_observables);
  ASSERT_EQ(obs0.size(), 1);
  EXPECT_EQ(obs0[0], 0);

  OsdPostProcessor osd1(graph, 10, 1);
  auto obs1 = osd1.process(result, posteriors, detection_events, hyperedge_observables);
  ASSERT_EQ(obs1.size(), 1);
  EXPECT_EQ(obs1[0], 1);
}

TEST(OsdPostProcessorTest, SaturatedWrongEHardUnflip) {
  // Tests Sub-Cause 1A: when BP saturates a false-positive variable to a large
  // negative LLR (-20.0, e_hard=1) and many dummy variables have smaller |LLR|
  // than 20.0, Interior Local Subgraph Pull-In (V_interior) pulls the false
  // positive into the working RREF and unflips it.
  size_t num_vars = 25;
  size_t num_checks = 22;

  std::vector<LLR_INT> priors(num_vars, llr_double_to_int(3.0));
  priors[0] = llr_double_to_int(2.0);
  priors[1] = llr_double_to_int(4.0);

  TannerGraph graph(num_vars, num_checks, priors);
  // True error is variable 0 (touches checks 0 and 1, observable 0).
  graph.add_edge(0, 0);
  graph.add_edge(0, 1);
  // False positive variable 1 (touches check 0 only, observable 1).
  graph.add_edge(1, 0);
  // Dummy variables 2..21 touch disjoint checks 2..21 so they are outside D_local.
  for (size_t v = 2; v < 22; ++v) {
    graph.add_edge(v, v);
  }
  // Extra variables touching check 1.
  graph.add_edge(22, 1);
  graph.add_edge(23, 0);
  graph.add_edge(24, 0);
  graph.build();

  std::vector<uint64_t> detection_events = {0, 1};
  std::vector<std::vector<int>> hyperedge_observables(num_vars);
  hyperedge_observables[0] = {0};
  hyperedge_observables[1] = {1};

  std::vector<LLR_INT> posteriors(num_vars, llr_double_to_int(1.5));
  posteriors[0] = llr_double_to_int(0.5);    // True error (uncertain)
  posteriors[1] = llr_double_to_int(-25.0);  // Saturated false positive (e_hard=1)
  posteriors[22] = llr_double_to_int(0.2);

  BPResult result{false, 50};
  // Even with a tiny osd_order = 2, V_interior pulls in variable 1 and unflips it.
  OsdPostProcessor osd(graph, 2, 1);
  auto obs = osd.process(result, posteriors, detection_events, hyperedge_observables);
  ASSERT_EQ(obs.size(), 2);
  EXPECT_EQ(obs[0], 1);
  EXPECT_EQ(obs[1], 0);
}

TEST(OsdPostProcessorTest, MultiClusterDisjointImprovingMoves) {
  // Tests Sub-Cause 1C: two independent residual clusters where each cluster
  // requires 1 free-column flip to replace 2 expensive pivot columns.
  // Disjoint improving-move composition solves both clusters simultaneously.
  size_t num_vars = 6;
  size_t num_checks = 4;

  std::vector<LLR_INT> priors = {llr_double_to_int(2.0), llr_double_to_int(2.0),
                                 llr_double_to_int(2.5), llr_double_to_int(2.0),
                                 llr_double_to_int(2.0), llr_double_to_int(2.5)};

  TannerGraph graph(num_vars, num_checks, priors);
  // Cluster A: vars 0, 1 (pivots on checks 0, 1), var 2 (free col on checks 0, 1)
  graph.add_edge(0, 0);
  graph.add_edge(1, 1);
  graph.add_edge(2, 0);
  graph.add_edge(2, 1);
  // Cluster B: vars 3, 4 (pivots on checks 2, 3), var 5 (free col on checks 2, 3)
  graph.add_edge(3, 2);
  graph.add_edge(4, 3);
  graph.add_edge(5, 2);
  graph.add_edge(5, 3);
  graph.build();

  std::vector<uint64_t> detection_events = {0, 1, 2, 3};
  std::vector<std::vector<int>> hyperedge_observables = {{}, {}, {0}, {}, {}, {1}};

  std::vector<LLR_INT> posteriors = {llr_double_to_int(0.5), llr_double_to_int(0.6),
                                     llr_double_to_int(1.2), llr_double_to_int(0.7),
                                     llr_double_to_int(0.8), llr_double_to_int(1.3)};

  BPResult result{false, 50};
  // Even with osd_weight = 1, multi-cluster composition composes the weight-1
  // improving move in Cluster A (var 2) with the weight-1 improving move in Cluster B (var 5).
  OsdPostProcessor osd1(graph, 10, 1);
  auto obs = osd1.process(result, posteriors, detection_events, hyperedge_observables);
  ASSERT_EQ(obs.size(), 2);
  EXPECT_EQ(obs[0], 1);
  EXPECT_EQ(obs[1], 1);

  OsdPostProcessor osd2(graph, 10, 2);
  auto obs2 = osd2.process(result, posteriors, detection_events, hyperedge_observables);
  ASSERT_EQ(obs2.size(), 2);
  EXPECT_EQ(obs2[0], 1);
  EXPECT_EQ(obs2[1], 1);
}

TEST(OsdPostProcessorTest, GreedyCoordinateDescentRefinement) {
  // Tests 2-pass greedy coordinate-descent refinement on top of OSD-2/3:
  // When a 4-free-column toggle across coupled pivots strictly reduces total
  // error weight beyond OSD-2/3, coordinate descent toggles the remaining free
  // column to reach the minimum-weight codeword.
  size_t num_vars = 8;
  size_t num_checks = 4;

  std::vector<LLR_INT> priors = {llr_double_to_int(5.0), llr_double_to_int(5.0),
                                 llr_double_to_int(5.0), llr_double_to_int(5.0),
                                 llr_double_to_int(1.2), llr_double_to_int(1.2),
                                 llr_double_to_int(1.2), llr_double_to_int(1.2)};

  TannerGraph graph(num_vars, num_checks, priors);
  // Pivot columns 0..3 on checks 0..3 (cost 5.0 each -> OSD-0 weight = 20.0)
  for (size_t i = 0; i < 4; ++i) {
    graph.add_edge(i, i);
  }
  // Free columns 4..7 (cost 1.2 each -> flipping all 4 clears checks 0..3 with weight 4.8)
  graph.add_edge(4, 0);
  graph.add_edge(5, 1);
  graph.add_edge(6, 2);
  graph.add_edge(7, 3);
  graph.build();

  std::vector<uint64_t> detection_events = {0, 1, 2, 3};
  std::vector<std::vector<int>> hyperedge_observables = {{}, {}, {}, {}, {0}, {0}, {0}, {1}};

  std::vector<LLR_INT> posteriors = {llr_double_to_int(0.1), llr_double_to_int(0.2),
                                     llr_double_to_int(0.3), llr_double_to_int(0.4),
                                     llr_double_to_int(1.0), llr_double_to_int(1.1),
                                     llr_double_to_int(1.2), llr_double_to_int(1.3)};

  BPResult result{false, 20};
  OsdPostProcessor osd(graph, 10, 2);
  std::vector<size_t> errs;
  auto obs = osd.process(result, posteriors, detection_events, hyperedge_observables, &errs);
  ASSERT_EQ(obs.size(), 2);
  EXPECT_EQ(obs[0], 1);
  EXPECT_EQ(obs[1], 1);
  EXPECT_EQ(errs.size(), 4u);
}

TEST(OsdPostProcessorTest, CostFromErrors) {
  stim::DetectorErrorModel dem(R"DEM(
    error(0.1) D0
    error(0.01) D1
  )DEM");
  BPParams params;
  TesseractBpDecoder decoder(dem, params);
  EXPECT_EQ(decoder.num_variables(), 2u);
  double c0 = decoder.cost_from_errors({0});
  double c1 = decoder.cost_from_errors({1});
  EXPECT_NEAR(c0, std::log((1.0 - 0.1) / 0.1), 1e-2);
  EXPECT_NEAR(c1, std::log((1.0 - 0.01) / 0.01), 1e-2);
  EXPECT_NEAR(decoder.cost_from_errors({0, 1}), c0 + c1, 1e-2);
}

TEST(OsdPostProcessorTest, OsdComputationalAblationsPreserveCodeword) {
  stim::DetectorErrorModel dem(R"DEM(
    error(0.01) D0 D1 L0
    error(0.01) D1 D2
    error(0.01) D2 D3 L0
    error(0.01) D3 D0
    error(0.005) D0 D2
    error(0.005) D1 D3 L0
    detector D0
    detector D1
    detector D2
    detector D3
    logical_observable L0
  )DEM");

  std::vector<std::vector<uint64_t>> batch = {{0, 2}, {1, 3}, {0, 1, 2, 3}};

  auto run_cfg = [&](bool early_exit, bool col_trunc, bool partial_sort, bool bitpack) {
    BPParams p = BPParams::Osd(10, 10, 2);
    p.osd_early_exit = early_exit;
    p.osd_col_truncation = col_trunc;
    p.osd_partial_sort = partial_sort;
    p.osd_bitpack = bitpack;
    TesseractBpDecoder dec(dem, p);
    auto pp = dec.create_post_processor();
    return dec.decode_batch(batch, pp);
  };

  auto c1 = run_cfg(false, false, false, false);
  auto c2 = run_cfg(false, false, false, true);
  auto c3 = run_cfg(true, false, false, false);
  auto c4 = run_cfg(true, true, false, true);
  auto c5 = run_cfg(true, true, true, false);
  auto c6 = run_cfg(true, true, true, true);

  EXPECT_EQ(c1, c2);
  EXPECT_EQ(c2, c3);
  EXPECT_EQ(c3, c4);
  EXPECT_EQ(c4, c5);
  EXPECT_EQ(c5, c6);
}

TEST(OsdPostProcessorTest, AdaptiveKStarWindowAndFallback) {
  size_t num_vars = 20;
  size_t num_checks = 16;
  std::vector<LLR_INT> priors(num_vars, llr_double_to_int(3.0));
  TannerGraph graph(num_vars, num_checks, priors);
  for (size_t v = 0; v < num_checks; ++v) {
    graph.add_edge(v, v);
  }
  graph.add_edge(16, 0);
  graph.add_edge(16, 1);
  graph.add_edge(17, 2);
  graph.add_edge(17, 3);
  graph.add_edge(18, 0);
  graph.add_edge(19, 1);
  graph.build();

  std::vector<uint64_t> detection_events = {0, 1};
  std::vector<std::vector<int>> hyperedge_observables(num_vars);
  hyperedge_observables[16] = {0};

  std::vector<LLR_INT> posteriors(num_vars, llr_double_to_int(2.0));
  posteriors[2] = llr_double_to_int(0.1);
  posteriors[3] = llr_double_to_int(0.2);
  posteriors[4] = llr_double_to_int(0.3);
  posteriors[16] = llr_double_to_int(0.4);

  BPResult result{false, 20};
  OsdPostProcessor osd(graph, 4, 1, /*osd_truncation_factor=*/1.2f);
  std::vector<size_t> errs_full;
  size_t i_sat = 0;
  size_t corr_size = 0;
  auto obs_full = osd.process(result, posteriors, detection_events, hyperedge_observables,
                              &errs_full, nullptr, /*custom_col_cap=*/0, &i_sat, &corr_size);
  EXPECT_GT(i_sat, 1u);
  EXPECT_EQ(corr_size, 1u);
  ASSERT_EQ(obs_full.size(), 1u);
  EXPECT_EQ(obs_full[0], 1);

  // Even when custom_col_cap = 1 (< i_sat), the fallback expands working_cols so S_res is solved.
  OsdPostProcessor osd0(graph, 0, 0, /*osd_truncation_factor=*/1.2f);
  size_t i_sat0 = 0;
  auto obs0_full = osd0.process(result, posteriors, detection_events, hyperedge_observables,
                                nullptr, nullptr, /*custom_col_cap=*/0, &i_sat0);
  size_t i_sat_fallback = 0;
  std::vector<size_t> errs_tiny_cap;
  auto obs_tiny = osd0.process(result, posteriors, detection_events, hyperedge_observables,
                               &errs_tiny_cap, nullptr, /*custom_col_cap=*/1, &i_sat_fallback);
  EXPECT_EQ(obs_tiny, obs0_full);
  EXPECT_EQ(errs_tiny_cap, errs_full);
  EXPECT_EQ(i_sat_fallback, i_sat0);
}

TEST(OsdPostProcessorTest, ClusterDecomposedLocalOsdSolvesMultiClusterLargeGraph) {
  // Large Tanner graph (>1024 detectors) with 3 disconnected residual clusters and
  // 1100 low-|LLR| decoy variables in converged regions. Cluster-decomposed local OSD
  // must solve all 3 clusters optimally with tiny pivot count and exact syndrome match.
  const size_t num_checks = 1200;
  std::vector<LLR_INT> priors;
  std::vector<std::vector<size_t>> var_checks;
  std::vector<std::vector<int>> hyperedge_observables;

  auto add_var = [&](double llr, std::vector<size_t> checks, std::vector<int> obs) -> size_t {
    size_t id = priors.size();
    priors.push_back(llr_double_to_int(llr));
    var_checks.push_back(std::move(checks));
    hyperedge_observables.push_back(std::move(obs));
    return id;
  };

  // Cluster A (checks 0, 1): two expensive deg-1 pivots (cost 5.0) vs one cheap deg-2 var
  // (cost 2.2).
  size_t a0 = add_var(5.0, {0}, {});
  size_t a1 = add_var(5.0, {1}, {});
  size_t a_best = add_var(2.2, {0, 1}, {0});

  // Cluster B (checks 400, 401): includes a false-positive e_hard=1 on check 400 (cost 6.0)
  // that must be unflipped while selecting the true deg-2 error (cost 2.5).
  size_t b_fp = add_var(6.0, {400}, {1});
  size_t b_p1 = add_var(5.0, {401}, {});
  size_t b_best = add_var(2.5, {400, 401}, {2});

  // Cluster C (checks 800, 801): pair of pivots vs cheap deg-2 error.
  size_t c0 = add_var(5.0, {800}, {});
  size_t c1 = add_var(5.0, {801}, {});
  size_t c_best = add_var(2.4, {800, 801}, {3});

  // 1100 decoy variables on already-converged checks 10..390 and 410..790 and 810..1199.
  std::vector<size_t> decoys;
  for (size_t d = 10; d < num_checks; ++d) {
    if (d == 400 || d == 401 || d == 800 || d == 801) continue;
    decoys.push_back(add_var(3.0, {d}, {}));
  }

  const size_t num_vars = priors.size();
  TannerGraph graph(num_vars, num_checks, priors);
  for (size_t v = 0; v < num_vars; ++v) {
    for (size_t c : var_checks[v]) graph.add_edge(v, c);
  }
  graph.build();

  std::vector<LLR_INT> posteriors(num_vars, llr_double_to_int(4.0));
  for (size_t dv : decoys) posteriors[dv] = llr_double_to_int(0.05);  // Lowest |LLR| globally
  posteriors[a0] = llr_double_to_int(0.5);
  posteriors[a1] = llr_double_to_int(0.6);
  posteriors[a_best] = llr_double_to_int(1.8);
  posteriors[b_fp] = llr_double_to_int(-15.0);  // Saturated false positive
  posteriors[b_p1] = llr_double_to_int(0.5);
  posteriors[b_best] = llr_double_to_int(1.7);
  posteriors[c0] = llr_double_to_int(0.5);
  posteriors[c1] = llr_double_to_int(0.6);
  posteriors[c_best] = llr_double_to_int(1.9);

  std::vector<uint64_t> dets = {0, 1, 400, 401, 800, 801};
  OsdPostProcessor osd(graph, 10, 2, /*osd_truncation_factor=*/1.2f,
                       /*osd_early_exit=*/true, /*osd_col_truncation=*/true,
                       /*osd_partial_sort=*/true, /*osd_cluster_decompose=*/true);
  std::vector<size_t> errs;
  auto obs = osd.process(BPResult{false, 20}, posteriors, dets, hyperedge_observables, &errs);

  // Verify exact optimal solution: a_best, b_best, c_best (and b_fp unflipped).
  ASSERT_EQ(obs.size(), 4u);
  EXPECT_EQ(obs[0], 1);
  EXPECT_EQ(obs[1], 0);
  EXPECT_EQ(obs[2], 1);
  EXPECT_EQ(obs[3], 1);
  EXPECT_EQ(errs, (std::vector<size_t>{a_best, b_best, c_best}));
  // Decoy columns in converged regions must not be pivoted.
  EXPECT_LT(osd.profile().sum_pivots_found, 30u);
}

TEST(OsdPostProcessorTest, ClusterDecomposedLocalOsdExpandsMultiHopChain) {
  // 4-hop chain between defects D0 and D4 on a >1024-detector graph forces adaptive
  // multi-round expansion beyond radius-1 before finding the exact 4-edge chain.
  const size_t num_checks = 1100;
  const size_t num_vars = 4;
  std::vector<LLR_INT> priors(num_vars, llr_double_to_int(3.0));
  TannerGraph graph(num_vars, num_checks, priors);
  graph.add_edge(0, 0);
  graph.add_edge(0, 1);
  graph.add_edge(1, 1);
  graph.add_edge(1, 2);
  graph.add_edge(2, 2);
  graph.add_edge(2, 3);
  graph.add_edge(3, 3);
  graph.add_edge(3, 4);
  graph.build();

  std::vector<std::vector<int>> hyperedge_observables = {{0}, {}, {}, {}};
  std::vector<LLR_INT> posteriors(num_vars, llr_double_to_int(1.0));
  OsdPostProcessor osd(graph, 10, 2, /*osd_truncation_factor=*/1.2f,
                       /*osd_early_exit=*/true, /*osd_col_truncation=*/true,
                       /*osd_partial_sort=*/true, /*osd_cluster_decompose=*/true);
  std::vector<size_t> errs;
  auto obs = osd.process(BPResult{false, 20}, posteriors, {0, 4}, hyperedge_observables, &errs);
  ASSERT_EQ(obs.size(), 1u);
  EXPECT_EQ(obs[0], 1);
  EXPECT_EQ(errs, (std::vector<size_t>{0, 1, 2, 3}));
}

TEST(OsdPostProcessorTest, BitpackMatchesUint8BaselineBitForBit) {
  // Construct a 130-detector graph (>2 64-bit words) with multiple free columns and low-LLR
  // clusters so both multi-word RREF and weight-1/2/3 OSD-CS paths execute.
  const size_t num_checks = 130;
  std::vector<LLR_INT> priors;
  std::vector<std::vector<size_t>> var_checks;
  std::vector<std::vector<int>> hyperedge_observables;

  auto add_var = [&](double llr, std::vector<size_t> checks, std::vector<int> obs) {
    priors.push_back(llr_double_to_int(llr));
    var_checks.push_back(std::move(checks));
    hyperedge_observables.push_back(std::move(obs));
  };

  for (size_t d = 0; d < num_checks; ++d) {
    add_var(5.0 + 0.01 * static_cast<double>(d), {d},
            (d % 17 == 0) ? std::vector<int>{0} : std::vector<int>{});
  }
  for (size_t d = 0; d + 1 < num_checks; d += 2) {
    add_var(2.3 + 0.005 * static_cast<double>(d), {d, d + 1},
            (d % 6 == 0) ? std::vector<int>{1} : std::vector<int>{});
  }
  for (size_t d = 0; d + 2 < num_checks; d += 5) {
    add_var(2.1 + 0.002 * static_cast<double>(d), {d, d + 1, d + 2}, {2});
  }

  const size_t num_vars = priors.size();
  TannerGraph graph(num_vars, num_checks, priors);
  for (size_t v = 0; v < num_vars; ++v) {
    for (size_t c : var_checks[v]) graph.add_edge(v, c);
  }
  graph.build();

  std::vector<LLR_INT> posteriors(num_vars, llr_double_to_int(4.0));
  for (size_t v = 0; v < num_vars; ++v) {
    posteriors[v] =
        llr_double_to_int((v % 7 == 0) ? -1.5 : (0.3 + 0.03 * static_cast<double>(v % 31)));
  }
  std::vector<uint64_t> dets = {0, 1, 2, 3, 62, 63, 64, 65, 126, 127, 128, 129};

  for (bool early_exit : {false, true}) {
    for (auto [order, weight] : std::vector<std::pair<size_t, size_t>>{{0, 0}, {10, 2}}) {
      OsdPostProcessor osd_bp(graph, order, weight, /*osd_truncation_factor=*/1.2f, early_exit,
                              /*osd_col_truncation=*/true, /*osd_partial_sort=*/true,
                              /*osd_cluster_decompose=*/false, /*osd_bitpack=*/true);
      OsdPostProcessor osd_u8(graph, order, weight, /*osd_truncation_factor=*/1.2f, early_exit,
                              /*osd_col_truncation=*/true, /*osd_partial_sort=*/true,
                              /*osd_cluster_decompose=*/false, /*osd_bitpack=*/false);
      std::vector<size_t> errs_bp, errs_u8;
      size_t isat_bp = 0, isat_u8 = 0, corr_bp = 0, corr_u8 = 0;
      auto obs_bp = osd_bp.process(BPResult{false, 20}, posteriors, dets, hyperedge_observables,
                                   &errs_bp, nullptr, 0, &isat_bp, &corr_bp);
      auto obs_u8 = osd_u8.process(BPResult{false, 20}, posteriors, dets, hyperedge_observables,
                                   &errs_u8, nullptr, 0, &isat_u8, &corr_u8);
      EXPECT_EQ(obs_bp, obs_u8);
      EXPECT_EQ(errs_bp, errs_u8);
      EXPECT_EQ(isat_bp, isat_u8);
      EXPECT_EQ(corr_bp, corr_u8);
    }
  }
}

}  // namespace bp
