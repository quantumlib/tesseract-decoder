#include "bp/tesseract_bp_decoder.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <stdexcept>

#include "bp/bp_params.h"
#include "bp/bp_serial_min_sum.h"
#include "bp/osd_post_processor.h"
#include "common.h"

namespace bp {
namespace {

using ProfileClock = std::chrono::steady_clock;

double seconds_since(const ProfileClock::time_point& start) {
  return std::chrono::duration<double>(ProfileClock::now() - start).count();
}

}  // namespace

TesseractBpDecoder::TesseractBpDecoder(const stim::DetectorErrorModel& dem, const BPParams& params)
    : params_(params) {
  const auto t_construct_start = ProfileClock::now();

  stim::DetectorErrorModel flattened = dem.flattened();
  flat_dem_ = stim::DetectorErrorModel();

  if (params_.bp_merge_duplicates) {
    struct PureDetMergedError {
      double total_prob = 0.0;
      std::map<std::vector<int>, double> obs_coset_probs;
    };
    std::map<std::vector<uint32_t>, PureDetMergedError> merged_by_dets;
    std::vector<std::vector<uint32_t>> dets_order;

    for (const auto& instruction : flattened.instructions) {
      if (instruction.type != stim::DemInstructionType::DEM_ERROR) continue;
      double p = instruction.arg_data.empty() ? 0.0 : instruction.arg_data[0];
      if (p <= 0.0) continue;

      std::vector<uint32_t> dets;
      std::vector<int> obs;
      for (const auto& target : instruction.target_data) {
        if (target.is_relative_detector_id()) {
          dets.push_back(static_cast<uint32_t>(target.val()));
        } else if (target.is_observable_id()) {
          obs.push_back(static_cast<int>(target.val()));
        }
      }
      std::sort(dets.begin(), dets.end());
      size_t w = 0;
      for (size_t r = 0; r < dets.size();) {
        size_t r2 = r + 1;
        while (r2 < dets.size() && dets[r2] == dets[r]) ++r2;
        if ((r2 - r) & 1) dets[w++] = dets[r];
        r = r2;
      }
      dets.resize(w);
      if (dets.empty()) continue;

      std::sort(obs.begin(), obs.end());
      size_t ow = 0;
      for (size_t r = 0; r < obs.size();) {
        size_t r2 = r + 1;
        while (r2 < obs.size() && obs[r2] == obs[r]) ++r2;
        if ((r2 - r) & 1) obs[ow++] = obs[r];
        r = r2;
      }
      obs.resize(ow);

      auto it = merged_by_dets.find(dets);
      if (it == merged_by_dets.end()) {
        PureDetMergedError entry;
        entry.total_prob = p;
        entry.obs_coset_probs[obs] = p;
        merged_by_dets.emplace(dets, std::move(entry));
        dets_order.push_back(std::move(dets));
      } else {
        double p_old = it->second.total_prob;
        it->second.total_prob = p_old * (1.0 - p) + (1.0 - p_old) * p;
        double& p_coset = it->second.obs_coset_probs[obs];
        p_coset = p_coset * (1.0 - p) + (1.0 - p_coset) * p;
      }
    }

    for (const auto& dets : dets_order) {
      const auto& entry = merged_by_dets.at(dets);
      const std::vector<int>* best_obs = nullptr;
      double best_coset_prob = -1.0;
      for (const auto& [obs_vec, c_prob] : entry.obs_coset_probs) {
        if (c_prob > best_coset_prob) {
          best_coset_prob = c_prob;
          best_obs = &obs_vec;
        }
      }
      std::vector<stim::DemTarget> targets;
      targets.reserve(dets.size() + (best_obs ? best_obs->size() : 0));
      for (uint32_t d : dets) {
        targets.push_back(stim::DemTarget::relative_detector_id(d));
      }
      if (best_obs) {
        for (int o : *best_obs) {
          targets.push_back(stim::DemTarget::observable_id(o));
        }
      }
      double eff_prob = std::clamp(entry.total_prob, MIN_PROB, 0.499999);
      flat_dem_.append_error_instruction(eff_prob, targets, "");
    }
  } else {
    for (const auto& instruction : flattened.instructions) {
      if (instruction.type != stim::DemInstructionType::DEM_ERROR) continue;
      double p = instruction.arg_data.empty() ? 0.0 : instruction.arg_data[0];
      if (p <= 0.0) continue;

      std::vector<uint32_t> dets;
      std::vector<int> obs;
      for (const auto& target : instruction.target_data) {
        if (target.is_relative_detector_id()) {
          dets.push_back(static_cast<uint32_t>(target.val()));
        } else if (target.is_observable_id()) {
          obs.push_back(static_cast<int>(target.val()));
        }
      }
      std::sort(dets.begin(), dets.end());
      size_t w = 0;
      for (size_t r = 0; r < dets.size();) {
        size_t r2 = r + 1;
        while (r2 < dets.size() && dets[r2] == dets[r]) ++r2;
        if ((r2 - r) & 1) dets[w++] = dets[r];
        r = r2;
      }
      dets.resize(w);
      if (dets.empty()) continue;

      std::sort(obs.begin(), obs.end());
      size_t ow = 0;
      for (size_t r = 0; r < obs.size();) {
        size_t r2 = r + 1;
        while (r2 < obs.size() && obs[r2] == obs[r]) ++r2;
        if ((r2 - r) & 1) obs[ow++] = obs[r];
        r = r2;
      }
      obs.resize(ow);

      std::vector<stim::DemTarget> targets;
      targets.reserve(dets.size() + obs.size());
      for (uint32_t d : dets) {
        targets.push_back(stim::DemTarget::relative_detector_id(d));
      }
      for (int o : obs) {
        targets.push_back(stim::DemTarget::observable_id(o));
      }
      double eff_prob = std::clamp(p, MIN_PROB, 0.499999);
      flat_dem_.append_error_instruction(eff_prob, targets, "");
    }
  }
  for (const auto& instruction : flattened.instructions) {
    if (instruction.type != stim::DemInstructionType::DEM_ERROR) {
      flat_dem_.append_dem_instruction(instruction);
    }
  }

  size_t num_vars = 0;
  size_t num_checks = flat_dem_.count_detectors();
  for (const auto& instruction : flat_dem_.instructions) {
    if (instruction.type == stim::DemInstructionType::DEM_ERROR) {
      num_vars++;
      for (const auto& target : instruction.target_data) {
        if (target.is_relative_detector_id()) {
          num_checks = std::max(num_checks, static_cast<size_t>(target.val()) + 1);
        }
      }
    }
  }

  hyperedge_observables_.resize(num_vars);
  std::vector<LLR_INT> priors(num_vars);

  size_t var_idx = 0;
  for (const auto& instruction : flat_dem_.instructions) {
    if (instruction.type == stim::DemInstructionType::DEM_ERROR) {
      double p = instruction.arg_data[0];
      priors[var_idx] = prob_double_to_llr_int(p);

      for (const auto& target : instruction.target_data) {
        if (target.is_observable_id()) {
          hyperedge_observables_[var_idx].push_back(target.val());
        }
      }
      var_idx++;
    }
  }

  graph_ = TannerGraph(num_vars, num_checks, priors);
  var_idx = 0;
  for (const auto& instruction : flat_dem_.instructions) {
    if (instruction.type == stim::DemInstructionType::DEM_ERROR) {
      for (const auto& target : instruction.target_data) {
        if (target.is_relative_detector_id()) {
          graph_.add_edge(var_idx, target.val());
        }
      }
      var_idx++;
    }
  }
  graph_.build();

  profile_.t_construct += seconds_since(t_construct_start);
}

tesseract_decoder::common::Symptom TesseractBpDecoder::variable_symptom(size_t var_idx) const {
  tesseract_decoder::common::Symptom symptom;
  size_t start = graph_.var_edge_offsets[var_idx];
  size_t end = graph_.var_edge_offsets[var_idx + 1];
  for (size_t e = start; e < end; ++e) {
    symptom.detectors.push_back(static_cast<int>(graph_.var_edges[e]));
  }
  std::sort(symptom.detectors.begin(), symptom.detectors.end());
  if (var_idx < hyperedge_observables_.size()) {
    for (int obs : hyperedge_observables_[var_idx]) {
      if (obs >= 0) {
        symptom.observables.push_back(obs);
      }
    }
    std::sort(symptom.observables.begin(), symptom.observables.end());
  }
  return symptom;
}

std::shared_ptr<OsdPostProcessor> TesseractBpDecoder::create_osd_post_processor(
    size_t osd_order, size_t osd_weight) const {
  return std::make_shared<OsdPostProcessor>(graph_, osd_order, osd_weight,
                                            params_.osd_truncation_factor, params_.osd_early_exit,
                                            params_.osd_col_truncation, params_.osd_partial_sort,
                                            params_.osd_cluster_decompose, params_.osd_bitpack);
}

std::shared_ptr<OsdPostProcessor> TesseractBpDecoder::create_post_processor() const {
  if (params_.osd_order < 0) {
    return nullptr;
  }
  size_t order = static_cast<size_t>(params_.osd_order);
  size_t weight = static_cast<size_t>(std::max(0, params_.osd_weight));
  return create_osd_post_processor(order, weight);
}

size_t TesseractBpDecoder::num_observables() const {
  size_t max_obs = 0;
  for (const auto& obs_list : hyperedge_observables_) {
    for (int obs : obs_list) {
      if (obs >= 0) {
        max_obs = std::max(max_obs, static_cast<size_t>(obs) + 1);
      }
    }
  }
  return max_obs;
}

std::vector<uint8_t> TesseractBpDecoder::decode(
    const std::vector<uint64_t>& detection_events,
    const std::shared_ptr<OsdPostProcessor>& post_processor,
    const std::vector<LLR_INT>* custom_priors, std::vector<size_t>* predicted_errors) {
  std::vector<std::vector<LLR_INT>> priors_batch;
  if (custom_priors != nullptr) {
    priors_batch.push_back(*custom_priors);
  }
  std::vector<std::vector<size_t>> errors_batch;
  auto batch_res =
      decode_batch({detection_events}, post_processor, custom_priors ? &priors_batch : nullptr,
                   predicted_errors ? &errors_batch : nullptr);
  if (predicted_errors != nullptr && !errors_batch.empty()) {
    *predicted_errors = std::move(errors_batch[0]);
  }
  return batch_res.empty() ? std::vector<uint8_t>{} : std::move(batch_res[0]);
}

double TesseractBpDecoder::cost_from_errors(const std::vector<size_t>& predicted_errors) const {
  double total_cost = 0.0;
  for (size_t v : predicted_errors) {
    if (v < graph_.priors.size()) {
      total_cost += std::max(1e-3, std::abs(llr_int_to_double(graph_.priors[v])));
    }
  }
  return total_cost;
}

std::vector<uint8_t> TesseractBpDecoder::observables_from_errors(
    const std::vector<size_t>& predicted_errors) const {
  const size_t num_obs = num_observables();
  std::vector<uint8_t> obs_result(num_obs, 0);
  for (size_t v : predicted_errors) {
    if (v < hyperedge_observables_.size()) {
      for (int obs : hyperedge_observables_[v]) {
        if (obs >= 0 && static_cast<size_t>(obs) < num_obs) {
          obs_result[obs] ^= 1;
        }
      }
    }
  }
  return obs_result;
}

std::vector<std::vector<uint8_t>> TesseractBpDecoder::decode_batch(
    const std::vector<std::vector<uint64_t>>& detection_events_batch,
    const std::shared_ptr<OsdPostProcessor>& post_processor,
    const std::vector<std::vector<LLR_INT>>* custom_priors_per_shot,
    std::vector<std::vector<size_t>>* predicted_errors_batch,
    const std::vector<std::vector<std::pair<size_t, LLR_INT>>>* sparse_custom_priors_per_shot,
    std::vector<std::vector<std::pair<size_t, double>>>* soft_posteriors_batch,
    const std::vector<size_t>* soft_posterior_vars) {
  size_t num_shots = detection_events_batch.size();
  std::vector<std::vector<uint8_t>> results(num_shots);
  if (predicted_errors_batch != nullptr) {
    predicted_errors_batch->resize(num_shots);
  }
  if (soft_posteriors_batch != nullptr) {
    soft_posteriors_batch->assign(num_shots, {});
  }
  const LLR_INT soft_hint_thresh =
      (soft_posteriors_batch != nullptr) ? prob_double_to_llr_int(0.02) : 0;
  if (num_shots == 0) return results;

  size_t num_vars = graph_.num_vars;
  size_t num_obs = num_observables();

  std::vector<LLR_INT> temp_custom_priors;
  auto get_shot_dense_priors = [&](size_t s) -> const std::vector<LLR_INT>* {
    if (custom_priors_per_shot != nullptr) {
      return &(*custom_priors_per_shot)[s];
    }
    if (sparse_custom_priors_per_shot != nullptr && !(*sparse_custom_priors_per_shot)[s].empty()) {
      temp_custom_priors = graph_.priors;
      for (const auto& [v, p] : (*sparse_custom_priors_per_shot)[s]) {
        if (v < num_vars) temp_custom_priors[v] = p;
      }
      return &temp_custom_priors;
    }
    return nullptr;
  };

  std::vector<std::pair<size_t, LLR_INT>> temp_sparse_priors;
  auto get_shot_sparse_priors = [&](size_t s) -> const std::vector<std::pair<size_t, LLR_INT>>* {
    if (sparse_custom_priors_per_shot != nullptr) {
      return &(*sparse_custom_priors_per_shot)[s];
    }
    if (custom_priors_per_shot != nullptr) {
      temp_sparse_priors.clear();
      const auto& p_shot = (*custom_priors_per_shot)[s];
      for (size_t v = 0; v < num_vars; ++v) {
        if (p_shot[v] != graph_.priors[v]) {
          temp_sparse_priors.push_back({v, p_shot[v]});
        }
      }
      return &temp_sparse_priors;
    }
    return nullptr;
  };

  auto extract_soft_hints = [&](size_t real_shot_idx, const std::vector<LLR_INT>& post_vec) {
    if (soft_posteriors_batch == nullptr) return;
    auto& out = (*soft_posteriors_batch)[real_shot_idx];
    out.clear();
    auto maybe_push = [&](size_t v) {
      if (v < num_vars && post_vec[v] <= soft_hint_thresh) {
        const double q = 1.0 / (1.0 + std::exp(llr_int_to_double(post_vec[v])));
        if (q >= 0.02) {
          out.emplace_back(v, q);
        }
      }
    };
    if (soft_posterior_vars != nullptr) {
      for (size_t v : *soft_posterior_vars) {
        maybe_push(v);
      }
    } else {
      for (size_t v = 0; v < num_vars; ++v) {
        maybe_push(v);
      }
    }
  };

  if (params_.bp_mode == BpMode::kWavefront) {
    std::vector<size_t> dets_size_t;
    std::vector<LLR_INT> unconv_post_final;
    const bool need_unconv_post = (post_processor != nullptr || soft_posteriors_batch != nullptr);

    for (size_t shot = 0; shot < num_shots; ++shot) {
      const auto& evs = detection_events_batch[shot];
      dets_size_t.assign(evs.begin(), evs.end());
      const auto* sp_priors = get_shot_sparse_priors(shot);

      const auto t_bp_start = ProfileClock::now();
      SparseShotBpResult s_res = bp_wavefront_min_sum_shot(
          graph_, dets_size_t, params_.max_iter, params_.normalization_factor,
          params_.stop_at_convergence, sp_priors, need_unconv_post ? &unconv_post_final : nullptr);
      profile_.t_bp += seconds_since(t_bp_start);
      profile_.num_decode_calls++;

      profile_.num_shots++;
      if (s_res.bp_res.converged) {
        profile_.num_converged++;
      }
      profile_.record_iters(s_res.bp_res.num_iters, s_res.bp_res.converged);
      profile_.sum_active_checks += s_res.active_checks_visited;

      const auto t_post_start = ProfileClock::now();
      if (s_res.bp_res.converged || post_processor == nullptr) {
        std::vector<uint8_t> obs_result(num_obs, 0);
        for (size_t v : s_res.flipped_vars) {
          if (soft_posteriors_batch != nullptr &&
              (soft_posterior_vars == nullptr ||
               std::find(soft_posterior_vars->begin(), soft_posterior_vars->end(), v) !=
                   soft_posterior_vars->end())) {
            (*soft_posteriors_batch)[shot].emplace_back(v, 0.99);
          }
          for (int obs : hyperedge_observables_[v]) {
            if (obs >= 0) obs_result[obs] ^= 1;
          }
        }
        results[shot] = std::move(obs_result);
        if (predicted_errors_batch != nullptr) {
          (*predicted_errors_batch)[shot] = std::move(s_res.flipped_vars);
        }
      } else {
        extract_soft_hints(shot, unconv_post_final);
        const auto* shot_priors = get_shot_dense_priors(shot);
        results[shot] = post_processor->process(
            s_res.bp_res, unconv_post_final, evs, hyperedge_observables_,
            predicted_errors_batch ? &(*predicted_errors_batch)[shot] : nullptr, shot_priors);
      }
      profile_.t_post += seconds_since(t_post_start);
    }
    return results;
  }

  const size_t batch_stride = BP_BATCH_SIZE;
  const size_t max_batch_shots = params_.bp_simd_batch ? BP_BATCH_SIZE : 1;
  std::vector<std::vector<size_t>> current_batch;
  std::vector<size_t> current_shot_indices;
  alignas(64) std::vector<LLR_INT> posteriors_flat(num_vars * batch_stride);
  alignas(64) std::vector<LLR_INT> custom_priors_flat(num_vars * batch_stride);
  std::vector<LLR_INT> shot_posteriors(num_vars);

  // Two-stage survivor compaction: if max_iter > 4 and stop_at_convergence is enabled, run a
  // 4-iteration screening pass, retire converged shots, and compact unconverged survivors.
  const bool use_survivor_compaction = params_.bp_compaction && params_.stop_at_convergence &&
                                       (params_.max_iter > 4) && (num_shots > max_batch_shots);
  const size_t stage1_iters = use_survivor_compaction ? 4 : params_.max_iter;
  struct SurvivorBpState {
    size_t real_shot_idx;
    std::vector<LLR_INT> posteriors;
    std::vector<LLR_INT> check_to_var_messages;
  };
  std::vector<SurvivorBpState> survivor_states;

  auto finalize_shot = [&](size_t real_shot_idx, const BPResult& bp_res,
                           const std::vector<LLR_INT>& flat_post, size_t lane_b) {
    const auto t_deint_start = ProfileClock::now();
    for (size_t v = 0; v < num_vars; ++v) {
      shot_posteriors[v] = flat_post[v * batch_stride + lane_b];
    }
    extract_soft_hints(real_shot_idx, shot_posteriors);
    profile_.t_deinterleave += seconds_since(t_deint_start);

    profile_.num_shots++;
    profile_.num_converged += bp_res.converged ? 1 : 0;
    profile_.record_iters(bp_res.num_iters, bp_res.converged);

    const auto t_post_start = ProfileClock::now();
    const auto* shot_priors = get_shot_dense_priors(real_shot_idx);
    if (post_processor != nullptr) {
      results[real_shot_idx] = post_processor->process(
          bp_res, shot_posteriors, detection_events_batch[real_shot_idx], hyperedge_observables_,
          predicted_errors_batch ? &(*predicted_errors_batch)[real_shot_idx] : nullptr,
          shot_priors);
    } else {
      if (predicted_errors_batch != nullptr) {
        (*predicted_errors_batch)[real_shot_idx].clear();
      }
      std::vector<uint8_t> obs_result(num_obs, 0);
      for (size_t v = 0; v < num_vars; ++v) {
        if (shot_posteriors[v] < 0) {
          if (predicted_errors_batch != nullptr) {
            (*predicted_errors_batch)[real_shot_idx].push_back(v);
          }
          for (int obs : hyperedge_observables_[v]) {
            if (obs >= 0) obs_result[obs] ^= 1;
          }
        }
      }
      results[real_shot_idx] = std::move(obs_result);
    }
    profile_.t_post += seconds_since(t_post_start);
  };

  auto populate_batch_custom_priors = [&](size_t actual_size,
                                          auto get_real_shot_fn) -> const std::vector<LLR_INT>* {
    if (custom_priors_per_shot != nullptr) {
      for (size_t v = 0; v < num_vars; ++v) {
        for (size_t b = 0; b < actual_size; ++b) {
          size_t real_shot_idx = get_real_shot_fn(b);
          custom_priors_flat[v * batch_stride + b] = (*custom_priors_per_shot)[real_shot_idx][v];
        }
        for (size_t b = actual_size; b < batch_stride; ++b) {
          custom_priors_flat[v * batch_stride + b] = graph_.priors[v];
        }
      }
      return &custom_priors_flat;
    }
    if (sparse_custom_priors_per_shot != nullptr) {
      for (size_t v = 0; v < num_vars; ++v) {
        const LLR_INT p = graph_.priors[v];
        for (size_t b = 0; b < batch_stride; ++b) {
          custom_priors_flat[v * batch_stride + b] = p;
        }
      }
      for (size_t b = 0; b < actual_size; ++b) {
        size_t real_shot_idx = get_real_shot_fn(b);
        for (const auto& [v, p] : (*sparse_custom_priors_per_shot)[real_shot_idx]) {
          if (v < num_vars) {
            custom_priors_flat[v * batch_stride + b] = p;
          }
        }
      }
      return &custom_priors_flat;
    }
    return nullptr;
  };

  for (size_t shot = 0; shot < num_shots; ++shot) {
    current_batch.push_back(std::vector<size_t>(detection_events_batch[shot].begin(),
                                                detection_events_batch[shot].end()));
    current_shot_indices.push_back(shot);

    if (current_batch.size() == max_batch_shots || shot == num_shots - 1) {
      size_t actual_size = current_batch.size();
      while (current_batch.size() < batch_stride) {
        current_batch.push_back({});
      }

      const std::vector<LLR_INT>* priors_flat_ptr = populate_batch_custom_priors(
          actual_size, [&](size_t b) { return current_shot_indices[b]; });

      const auto t_bp_start = ProfileClock::now();
      std::vector<BPResult> bp_results = bp_serial_min_sum(
          graph_, current_batch, posteriors_flat, stage1_iters, params_.normalization_factor,
          params_.stop_at_convergence, params_.random_schedule, params_.random_seed,
          priors_flat_ptr, params_.bp_serial_schedule, params_.bp_simd_batch, 0,
          params_.bp_compaction);
      profile_.t_bp += seconds_since(t_bp_start);
      profile_.num_decode_calls++;

      for (size_t b = 0; b < actual_size; ++b) {
        size_t real_shot_idx = current_shot_indices[b];
        if (bp_results[b].converged || !use_survivor_compaction) {
          finalize_shot(real_shot_idx, bp_results[b], posteriors_flat, b);
        } else {
          SurvivorBpState st;
          st.real_shot_idx = real_shot_idx;
          st.posteriors.resize(num_vars);
          for (size_t v = 0; v < num_vars; ++v) {
            st.posteriors[v] = posteriors_flat[v * batch_stride + b];
          }
          st.check_to_var_messages.resize(graph_.num_edges);
          for (size_t e = 0; e < graph_.num_edges; ++e) {
            st.check_to_var_messages[e] = graph_.check_to_var_messages[e * batch_stride + b];
          }
          survivor_states.push_back(std::move(st));
        }
      }
      current_batch.clear();
      current_shot_indices.clear();
    }
  }

  // Stage 2: Process compacted unconverged survivor shots in dense batch_stride batches,
  // resuming from stage1_iters with saved (L, R) state.
  std::vector<size_t> current_survivor_state_indices;
  for (size_t s_idx = 0; s_idx < survivor_states.size(); ++s_idx) {
    size_t real_shot = survivor_states[s_idx].real_shot_idx;
    current_batch.push_back(std::vector<size_t>(detection_events_batch[real_shot].begin(),
                                                detection_events_batch[real_shot].end()));
    current_shot_indices.push_back(real_shot);
    current_survivor_state_indices.push_back(s_idx);

    if (current_batch.size() == max_batch_shots || s_idx == survivor_states.size() - 1) {
      size_t actual_size = current_batch.size();
      while (current_batch.size() < batch_stride) {
        current_batch.push_back({});
      }

      const std::vector<LLR_INT>* priors_flat_ptr = populate_batch_custom_priors(
          actual_size, [&](size_t b) { return current_shot_indices[b]; });

      for (size_t v = 0; v < num_vars; ++v) {
        for (size_t b = 0; b < actual_size; ++b) {
          const auto& surv = survivor_states[current_survivor_state_indices[b]];
          posteriors_flat[v * batch_stride + b] = surv.posteriors[v];
        }
        for (size_t b = actual_size; b < batch_stride; ++b) {
          posteriors_flat[v * batch_stride + b] = graph_.priors[v];
        }
      }
      for (size_t e = 0; e < graph_.num_edges; ++e) {
        for (size_t b = 0; b < actual_size; ++b) {
          graph_.check_to_var_messages[e * batch_stride + b] =
              survivor_states[current_survivor_state_indices[b]].check_to_var_messages[e];
        }
        for (size_t b = actual_size; b < batch_stride; ++b) {
          graph_.check_to_var_messages[e * batch_stride + b] = 0;
        }
      }
      const auto t_bp_start = ProfileClock::now();
      std::vector<BPResult> bp_results = bp_serial_min_sum(
          graph_, current_batch, posteriors_flat, params_.max_iter, params_.normalization_factor,
          params_.stop_at_convergence, params_.random_schedule, params_.random_seed,
          priors_flat_ptr, params_.bp_serial_schedule, params_.bp_simd_batch, stage1_iters, true);
      profile_.t_bp += seconds_since(t_bp_start);
      profile_.num_decode_calls++;

      for (size_t b = 0; b < actual_size; ++b) {
        finalize_shot(current_shot_indices[b], bp_results[b], posteriors_flat, b);
      }
      current_batch.clear();
      current_shot_indices.clear();
      current_survivor_state_indices.clear();
    }
  }

  return results;
}

}  // namespace bp
