#ifndef TESSERACT_BP_MULTI_PASS_BP_DECODER_H_
#define TESSERACT_BP_MULTI_PASS_BP_DECODER_H_

#include <array>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "bp/bp_params.h"
#include "bp/osd_post_processor.h"
#include "bp/tesseract_bp_decoder.h"
#include "common.h"
#include "multi_pass/dem_decomposition.h"
#include "multi_pass/error_correlations.h"
#include "stim.h"

namespace bp {

struct LocalReweightRule {
  size_t target_comp_idx;
  size_t target_var_idx;
  LLR_INT reweight_llr;
};

struct MultiPassBpConfig {
  BPParams params;
  size_t num_passes = 2;
  std::vector<int> detector_components;
  bool soft_reweight = true;
};

struct GlobalPredictedError {
  std::vector<uint32_t> detectors;
  std::vector<int> observables;
};

struct MultiPassShotState {
  std::array<std::vector<uint32_t>, 2> comp_var_ids;
  std::vector<uint32_t> ambiguous_detectors;
};

class MultiPassBpDecoder {
 public:
  MultiPassBpDecoder(const stim::DetectorErrorModel& dem, const MultiPassBpConfig& config);
  MultiPassBpDecoder(const stim::DetectorErrorModel& dem, const BPParams& params,
                     size_t num_passes = 2, const std::vector<int>& detector_components = {});

  std::vector<uint8_t> decode(const std::vector<uint64_t>& detection_events);
  std::vector<std::vector<uint8_t>> decode_batch(
      const std::vector<std::vector<uint64_t>>& detection_events_batch,
      std::vector<uint8_t>* low_confidence_shots = nullptr,
      std::vector<double>* predicted_costs_batch = nullptr,
      std::vector<MultiPassShotState>* shot_states_batch = nullptr);

  std::vector<GlobalPredictedError> extract_global_errors(
      const std::array<std::vector<uint32_t>, 2>& comp_var_ids) const;

  size_t num_observables() const;
  size_t total_detectors() const;
  size_t total_variables() const;

  BpDecodeProfile profile() const;
  OsdProfile osd_profile() const;
  void reset_profile();

  size_t stage1_bp_converged_shots() const { return stage1_bp_converged_shots_; }
  size_t primary_bp_converged_shots() const { return primary_bp_converged_shots_; }
  size_t stage1_osd_shots() const { return stage1_osd_shots_; }

  const std::vector<std::vector<size_t>>& pass_schedule() const { return pass_schedule_; }
  const std::vector<int>& global_det_to_comp_id() const { return global_det_to_comp_id_; }

 private:
  void initialize(const stim::DetectorErrorModel& dem, const std::vector<int>& detector_components,
                  const BPParams& params);
  void build_causal_schedule();

  size_t num_passes_;
  bool soft_reweight_ = true;
  BpReweightMode reweight_mode_ = BpReweightMode::kSoftLlr;
  size_t stage1_bp_converged_shots_ = 0;
  size_t primary_bp_converged_shots_ = 0;
  size_t stage1_osd_shots_ = 0;
  // Maps a global detector id to its index within its own component decoder (and reverse).
  std::vector<uint32_t> global_to_local_det_;
  std::array<std::vector<uint32_t>, 2> local_to_global_det_;

  struct ComponentDecoder {
    int assignment_label = 0;
    size_t active_detector_count = 0;
    bool affects_observable = false;
    std::unique_ptr<TesseractBpDecoder> decoder;
    std::shared_ptr<OsdPostProcessor> post_processor;
    std::unordered_map<size_t, std::vector<LocalReweightRule>> reweight_rules;
    std::vector<size_t> reweight_source_vars;
  };

  std::array<ComponentDecoder, 2> component_decoders_;
  std::vector<int> global_det_to_comp_id_;
  std::vector<std::vector<size_t>> pass_schedule_;
};

std::vector<int> classify_detector_components(const stim::DetectorErrorModel& dem);

}  // namespace bp

#endif  // TESSERACT_BP_MULTI_PASS_BP_DECODER_H_
