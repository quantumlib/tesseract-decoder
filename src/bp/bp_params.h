#ifndef BELIEFPROPAGATION_BP_BP_PARAMS_H_
#define BELIEFPROPAGATION_BP_BP_PARAMS_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace bp {

using LLR_INT = std::int32_t;
using LLR_UINT = std::uint32_t;

constexpr LLR_INT LLR_FP_BITS = 8;
constexpr double LLR_FP_SCALE = 256.0;
constexpr LLR_UINT MAX_SAFE_LLR_INT = 1u << 23;
constexpr double MIN_PROB = 1e-15;

constexpr LLR_INT NUM_LUT_BINS = 1 << 14;
constexpr double MAX_BP_LUT_LL = 20.0;

inline LLR_INT llr_double_to_int(double llr) {
  LLR_INT discrete_llr = static_cast<LLR_INT>(std::round(llr * NUM_LUT_BINS / MAX_BP_LUT_LL));
  if (std::abs(discrete_llr) > NUM_LUT_BINS) {
    discrete_llr = discrete_llr < 0 ? -NUM_LUT_BINS : NUM_LUT_BINS;
  }
  return discrete_llr;
}

inline LLR_INT prob_double_to_llr_int(double prob) {
  return llr_double_to_int(std::log((1.0 - prob) / prob));
}

inline double llr_int_to_double(LLR_INT discrete_llr) {
  return discrete_llr * MAX_BP_LUT_LL / NUM_LUT_BINS;
}

constexpr size_t DEFAULT_MAX_ITER = 20;
constexpr bool DEFAULT_STOP_AT_CONVERGENCE = true;
constexpr bool DEFAULT_RANDOM_SCHEDULE = true;
constexpr uint64_t DEFAULT_RANDOM_SEED = 0;
constexpr float DEFAULT_NORMALIZATION_FACTOR = 0.75f;
constexpr int DEFAULT_OSD_ORDER = 10;
constexpr int DEFAULT_OSD_WEIGHT = 2;
constexpr float DEFAULT_OSD_TRUNCATION_FACTOR = 1.2f;

// Multi-pass defaults live here (rather than in multi_pass_bp_decoder.h) so the CLI, the C++
// MultiPassBpConfig, and the Python/Sinter bindings all share one source of truth.
constexpr bool DEFAULT_MULTIPASS = false;
constexpr size_t DEFAULT_NUM_PASSES = 2;

enum class BpMode {
  kFull = 0,
  kWavefront = 2,
};

enum class BpReweightMode {
  kSoft = 0,
  kHard = 1,
  kNone = 2,
  kSoftLlr = 3,
  kSoftLlrPure = 4,
};

constexpr BpReweightMode DEFAULT_BP_REWEIGHT_MODE = BpReweightMode::kHard;

struct BPParams {
  size_t max_iter = DEFAULT_MAX_ITER;
  bool stop_at_convergence = DEFAULT_STOP_AT_CONVERGENCE;
  float normalization_factor = DEFAULT_NORMALIZATION_FACTOR;
  bool random_schedule = DEFAULT_RANDOM_SCHEDULE;
  uint64_t random_seed = DEFAULT_RANDOM_SEED;
  float osd_truncation_factor = DEFAULT_OSD_TRUNCATION_FACTOR;
  bool osd_early_exit = true;
  // A negative osd_order disables OSD post-processing.
  int osd_order = DEFAULT_OSD_ORDER;
  int osd_weight = DEFAULT_OSD_WEIGHT;
  // Legacy switch kept for API compatibility: when false, soft reweight modes in multi-pass
  // decoding fall back to hard reweighting. bp_reweight_mode is the primary control.
  bool use_soft_reweighting = true;
  BpMode bp_mode = BpMode::kFull;

  // BP Computational flags:
  bool bp_simd_batch = true;
  bool bp_compaction = false;
  bool bp_merge_duplicates = true;

  // BP Algorithmic flags:
  bool bp_serial_schedule = true;
  BpReweightMode bp_reweight_mode = DEFAULT_BP_REWEIGHT_MODE;

  // OSD Computational flags:
  bool osd_col_truncation = true;
  bool osd_partial_sort = true;
  bool osd_cluster_decompose = false;
  bool osd_bitpack = true;

  static BPParams Osd(size_t max_iter = DEFAULT_MAX_ITER, int osd_order = DEFAULT_OSD_ORDER,
                      int osd_weight = DEFAULT_OSD_WEIGHT) {
    BPParams p;
    p.max_iter = max_iter;
    p.osd_order = osd_order;
    p.osd_weight = osd_weight;
    return p;
  }

  static BPParams Fast(size_t max_iter = 10, int osd_order = 10, int osd_weight = 0) {
    BPParams p;
    p.max_iter = max_iter;
    p.osd_order = osd_order;
    p.osd_weight = osd_weight;
    return p;
  }

  bool operator==(const BPParams& other) const = default;
};

using BpDecoderConfig = BPParams;

}  // namespace bp

#endif  // BELIEFPROPAGATION_BP_BP_PARAMS_H_
