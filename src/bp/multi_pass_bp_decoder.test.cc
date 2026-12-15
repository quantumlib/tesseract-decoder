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

#include "bp/multi_pass_bp_decoder.h"

#include <gtest/gtest.h>

#include "stim.h"

namespace bp {
namespace {

TEST(MultiPassBpDecoderTest, SplitFlagsTwoSidedHookConditioning) {
  // D0 = Z_flag, D1 = X_stab, D2/D3 = Z_stab.
  // Unflagged {D2, D3}: D2 (0.01) + D3 L0 (0.01) has p^2 = 1e-4 > suppressed hook 1e-6 -> L0 = 1.
  // Flagged {D0, D2, D3}: Z_flag unlocks hook (D2, D3, no L0) -> L0 = 0.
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

  MultiPassBpConfig cfg;
  cfg.params = BPParams::Osd(20, 10, 2);
  cfg.multipass_decomposition = tesseract_decoder::MultipassDecomposition::kBasisAndFlag;
  MultiPassBpDecoder decoder(dem, cfg);

  EXPECT_EQ(decoder.num_components(), 3);
  EXPECT_EQ(decoder.pass_schedule().size(), 3);

  auto unflagged = decoder.decode({2, 3});
  ASSERT_EQ(unflagged.size(), 1);
  EXPECT_EQ(unflagged[0], 1);

  auto flagged = decoder.decode({0, 2, 3});
  ASSERT_EQ(flagged.size(), 1);
  EXPECT_EQ(flagged[0], 0);

  // Batched mixed shots preserve independent per-shot conditioning.
  auto batch = decoder.decode_batch({{2, 3}, {0, 2, 3}, {}, {2, 3}});
  ASSERT_EQ(batch.size(), 4);
  EXPECT_EQ(batch[0][0], 1);
  EXPECT_EQ(batch[1][0], 0);
  EXPECT_EQ(batch[2][0], 0);
  EXPECT_EQ(batch[3][0], 1);
}

TEST(MultiPassBpDecoderTest, FourClassFlagsFirstRespectsCustomOrder) {
  stim::DetectorErrorModel dem(R"DEM(
        error(0.01) D0
        error(0.01) D1
        error(0.01) D2
        error(0.01) D3 L0
        error(0.02) D0 D2
        error(0.02) D1 D3 L0
        detector[{"measure_basis":"X","is_flag":true}] D0
        detector[{"measure_basis":"Z","is_flag":true}] D1
        detector[{"measure_basis":"X","is_flag":false}] D2
        detector[{"measure_basis":"Z","is_flag":false}] D3
    )DEM");

  MultiPassBpConfig cfg;
  cfg.detector_components = {0, 1, 2, 3};
  cfg.flag_components = {0, 1};
  cfg.component_order = {1, 0, 2, 3};
  MultiPassBpDecoder decoder(dem, cfg);

  EXPECT_EQ(decoder.num_components(), 4);
  EXPECT_EQ(decoder.pass_schedule(), (std::vector<std::vector<size_t>>{{0}, {1}, {2}, {3}}));
  auto pred = decoder.decode({1, 3});
  ASSERT_EQ(pred.size(), 1);
  EXPECT_EQ(pred[0], 1);
}

TEST(MultiPassBpDecoderTest, SplitFlagsFallsBackCleanlyWithoutFlags) {
  stim::DetectorErrorModel dem(R"DEM(
        error(0.01) D0
        error(0.01) D1 L0
        error(0.02) D0 D1 L0
        detector[{"measure_basis":"X"}] D0
        detector[{"measure_basis":"Z"}] D1
    )DEM");

  MultiPassBpConfig base_cfg;
  MultiPassBpDecoder legacy_dec(dem, base_cfg);

  MultiPassBpConfig split_cfg;
  split_cfg.multipass_decomposition = tesseract_decoder::MultipassDecomposition::kBasisAndFlag;
  MultiPassBpDecoder split_dec(dem, split_cfg);

  EXPECT_EQ(split_dec.num_components(), 2);
  EXPECT_EQ(split_dec.decode_batch({{}, {0}, {1}, {0, 1}}),
            legacy_dec.decode_batch({{}, {0}, {1}, {0, 1}}));
}

TEST(MultiPassBpDecoderTest, SplitFlagsDisambiguatesComplementaryObservableCosets) {
  // Complementary flag-guarded hooks share the exact same Z_stab symptom {D2, D3} with equal
  // probability but opposite logical observables (D0 -> no L0, D1 -> L0).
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

  MultiPassBpConfig cfg;
  cfg.params = BPParams::Osd(20, 10, 2);
  cfg.multipass_decomposition = tesseract_decoder::MultipassDecomposition::kBasisAndFlag;
  MultiPassBpDecoder decoder(dem, cfg);

  auto batch = decoder.decode_batch({{0, 2, 3}, {1, 2, 3}, {0, 2, 3}});
  ASSERT_EQ(batch.size(), 3);
  EXPECT_EQ(batch[0][0], 0);
  EXPECT_EQ(batch[1][0], 1);
  EXPECT_EQ(batch[2][0], 0);
}

TEST(MultiPassBpDecoderTest, BasisAndFlagClassifiesChromobiusFourthCoordinateFlags) {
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

  MultiPassBpConfig cfg;
  cfg.params = BPParams::Osd(20, 10, 2);
  cfg.multipass_decomposition = tesseract_decoder::MultipassDecomposition::kBasisAndFlag;
  MultiPassBpDecoder decoder(dem, cfg);

  EXPECT_EQ(decoder.num_components(), 3);
  EXPECT_EQ(decoder.pass_schedule().size(), 3);
  EXPECT_EQ(decoder.decode({2, 3})[0], 1);
  EXPECT_EQ(decoder.decode({0, 2, 3})[0], 0);
}

TEST(MultiPassBpDecoderTest, BasisModeSplitsFlagCoupledChromobiusCoordsIntoTwoComponents) {
  // When >2 Union-Find components remain and coordinates use Chromobius 0..11 encoding,
  // default kBasis mode must split into X (0..2, 9..11) and Z (3..5, 6..8) instead of parity.
  stim::DetectorErrorModel dem(R"DEM(
        error(0.01) D0
        error(0.01) D1
        error(0.01) D2
        error(0.01) D3 L0
        error(0.01) D0 D2
        error(0.01) D1 D3 L0
        error(0.02) D0 D1 D2 D3 L0
        detector(0, 0, 0, 9) D0
        detector(1, 0, 0, 6) D1
        detector(2, 0, 0, 0) D2
        detector(3, 0, 0, 3) D3
    )DEM");

  MultiPassBpConfig cfg;
  cfg.params = BPParams::Osd(20, 10, 2);
  cfg.multipass_decomposition = tesseract_decoder::MultipassDecomposition::kBasis;
  MultiPassBpDecoder decoder(dem, cfg);

  EXPECT_EQ(decoder.num_components(), 2);
  EXPECT_EQ(decoder.pass_schedule().size(), 2);
  EXPECT_EQ(decoder.global_det_to_comp_id(), (std::vector<int>{0, 1, 0, 1}));
}

}  // namespace
}  // namespace bp
