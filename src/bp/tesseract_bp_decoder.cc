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

double compute_error_set_weight(const TannerGraph& graph,
                                const std::vector<LLR_INT>* custom_priors,
                                const std::vector<size_t>& errs) {
  const std::vector<LLR_INT>& p_vec = custom_priors ? *custom_priors : graph.priors;
  double w = 0.0;
  for (size_t v : errs) {
    if (v < p_vec.size()) {
      w += std::max(1e-3, std::abs(llr_int_to_double(p_vec[v])));
    }
  }
  return w;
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
  recomb_check_stamp_.assign(num_checks, 0);
  recomb_check_owner_.assign(num_checks, 0);
  recomb_check_parity_.assign(num_checks, 0);
  recomb_gen_ = 1;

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
                                            params_.osd_cluster_decompose);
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
    const std::vector<LLR_INT>* custom_priors,
    std::vector<size_t>* predicted_errors) {
  std::vector<std::vector<LLR_INT>> priors_batch;
  if (custom_priors != nullptr) {
    priors_batch.push_back(*custom_priors);
  }
  std::vector<std::vector<size_t>> errors_batch;
  auto batch_res = decode_batch({detection_events}, post_processor,
                                custom_priors ? &priors_batch : nullptr,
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

bool TesseractBpDecoder::recombine_error_sets(std::vector<size_t>& best_errs,
                                              const std::vector<size_t>& cand_errs,
                                              const std::vector<LLR_INT>* custom_priors,
                                              std::vector<uint32_t>* out_obs_disagree_dets,
                                              bool* out_any_obs_disagree,
                                              bool* out_had_invalid_cycle) {
  if (out_any_obs_disagree != nullptr) *out_any_obs_disagree = false;
  if (out_had_invalid_cycle != nullptr) *out_had_invalid_cycle = false;

  if (!std::is_sorted(best_errs.begin(), best_errs.end())) {
    std::sort(best_errs.begin(), best_errs.end());
  }
  const std::vector<size_t>* cand_ptr = &cand_errs;
  std::vector<size_t> cand_sorted;
  if (!std::is_sorted(cand_errs.begin(), cand_errs.end())) {
    cand_sorted = cand_errs;
    std::sort(cand_sorted.begin(), cand_sorted.end());
    cand_ptr = &cand_sorted;
  }
  const auto& cand = *cand_ptr;

  struct DeltaVar {
    size_t v;
    bool in_best;
  };
  std::vector<DeltaVar> delta;
  delta.reserve(best_errs.size() + cand.size());
  size_t ib = 0, ic = 0;
  while (ib < best_errs.size() && ic < cand.size()) {
    if (best_errs[ib] == cand[ic]) {
      ++ib;
      ++ic;
    } else if (best_errs[ib] < cand[ic]) {
      delta.push_back({best_errs[ib++], true});
    } else {
      delta.push_back({cand[ic++], false});
    }
  }
  while (ib < best_errs.size()) delta.push_back({best_errs[ib++], true});
  while (ic < cand.size()) delta.push_back({cand[ic++], false});
  if (delta.empty()) return false;

  const size_t D = delta.size();
  std::vector<uint32_t> parent(D);
  for (size_t i = 0; i < D; ++i) parent[i] = static_cast<uint32_t>(i);
  auto uf_find = [&](uint32_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  auto uf_unite = [&](uint32_t a, uint32_t b) {
    uint32_t ra = uf_find(a), rb = uf_find(b);
    if (ra != rb) parent[rb] = ra;
  };

  if (++recomb_gen_ == 0) {
    std::fill(recomb_check_stamp_.begin(), recomb_check_stamp_.end(), 0);
    recomb_gen_ = 1;
  }
  const uint32_t gen = recomb_gen_;
  for (size_t i = 0; i < D; ++i) {
    const size_t v = delta[i].v;
    for (size_t e = graph_.var_edge_offsets[v]; e < graph_.var_edge_offsets[v + 1]; ++e) {
      const size_t c = graph_.var_edges[e];
      if (recomb_check_stamp_[c] != gen) {
        recomb_check_stamp_[c] = gen;
        recomb_check_owner_[c] = static_cast<uint32_t>(i);
      } else {
        uf_unite(static_cast<uint32_t>(i), recomb_check_owner_[c]);
      }
    }
  }

  std::vector<int32_t> root_to_cid(D, -1);
  std::vector<std::vector<size_t>> comps;
  for (size_t i = 0; i < D; ++i) {
    uint32_t r = uf_find(static_cast<uint32_t>(i));
    if (root_to_cid[r] < 0) {
      root_to_cid[r] = static_cast<int32_t>(comps.size());
      comps.emplace_back();
    }
    comps[root_to_cid[r]].push_back(i);
  }

  const std::vector<LLR_INT>& p_vec = custom_priors ? *custom_priors : graph_.priors;
  auto var_prior_w = [&](size_t v) -> double {
    return (v < p_vec.size()) ? std::max(1e-3, std::abs(llr_int_to_double(p_vec[v]))) : 0.0;
  };

  const size_t num_obs = num_observables();
  std::vector<uint8_t> swap_delta(D, 0);
  bool any_swapped = false;
  std::vector<size_t> touched_checks;
  std::vector<uint8_t> comp_obs(num_obs, 0);

  for (const auto& members : comps) {
    touched_checks.clear();
    double w_best_c = 0.0;
    double w_cand_c = 0.0;
    for (size_t idx : members) {
      const size_t v = delta[idx].v;
      if (delta[idx].in_best) {
        w_best_c += var_prior_w(v);
      } else {
        w_cand_c += var_prior_w(v);
      }
      for (size_t e = graph_.var_edge_offsets[v]; e < graph_.var_edge_offsets[v + 1]; ++e) {
        const size_t c = graph_.var_edges[e];
        if (recomb_check_parity_[c] == 0) touched_checks.push_back(c);
        recomb_check_parity_[c] ^= 1;
      }
    }
    bool is_valid_cycle = true;
    for (size_t c : touched_checks) {
      if (recomb_check_parity_[c] != 0) is_valid_cycle = false;
      recomb_check_parity_[c] = 0;
    }
    if (!is_valid_cycle) {
      if (out_had_invalid_cycle != nullptr) *out_had_invalid_cycle = true;
      continue;
    }

    if (num_obs > 0) {
      std::fill(comp_obs.begin(), comp_obs.end(), 0);
      for (size_t idx : members) {
        for (int obs : hyperedge_observables_[delta[idx].v]) {
          if (obs >= 0 && static_cast<size_t>(obs) < num_obs) comp_obs[obs] ^= 1;
        }
      }
      bool comp_flips_obs = false;
      for (uint8_t b : comp_obs) {
        if (b) {
          comp_flips_obs = true;
          if (out_any_obs_disagree != nullptr) *out_any_obs_disagree = true;
          break;
        }
      }
      if (comp_flips_obs && out_obs_disagree_dets != nullptr) {
        for (size_t c : touched_checks) {
          out_obs_disagree_dets->push_back(static_cast<uint32_t>(c));
        }
      }
    }

    if (w_cand_c + 1e-6 < w_best_c) {
      any_swapped = true;
      for (size_t idx : members) swap_delta[idx] = 1;
    }
  }

  if (!any_swapped) return false;

  std::vector<size_t> new_best;
  new_best.reserve(best_errs.size() + cand.size());
  size_t bi = 0, di = 0;
  while (bi < best_errs.size() || di < D) {
    if (di < D && !swap_delta[di]) {
      ++di;
      continue;
    }
    if (bi < best_errs.size() && (di == D || best_errs[bi] < delta[di].v)) {
      new_best.push_back(best_errs[bi++]);
    } else if (di < D && (bi == best_errs.size() || delta[di].v < best_errs[bi])) {
      new_best.push_back(delta[di++].v);
    } else {
      ++bi;
      ++di;
    }
  }
  best_errs = std::move(new_best);
  return true;
}

std::vector<std::vector<uint8_t>> TesseractBpDecoder::decode_batch(
    const std::vector<std::vector<uint64_t>>& detection_events_batch,
    const std::shared_ptr<OsdPostProcessor>& post_processor,
    const std::vector<std::vector<LLR_INT>>* custom_priors_per_shot,
    std::vector<std::vector<size_t>>* predicted_errors_batch,
    const std::vector<std::vector<std::pair<size_t, LLR_INT>>>* sparse_custom_priors_per_shot,
    std::vector<uint8_t>* low_confidence_shots,
    std::vector<std::vector<uint32_t>>* ambiguous_dets_batch,
    std::vector<std::vector<std::pair<size_t, double>>>* soft_posteriors_batch,
    const std::vector<size_t>* soft_posterior_vars) {
  size_t num_shots = detection_events_batch.size();
  std::vector<std::vector<uint8_t>> results(num_shots);
  if (predicted_errors_batch != nullptr) {
    predicted_errors_batch->resize(num_shots);
  }
  if (low_confidence_shots != nullptr) {
    low_confidence_shots->assign(num_shots, 0);
  }
  if (ambiguous_dets_batch != nullptr) {
    ambiguous_dets_batch->assign(num_shots, {});
  }
  if (soft_posteriors_batch != nullptr) {
    soft_posteriors_batch->assign(num_shots, {});
  }
  const LLR_INT soft_hint_thresh =
      (soft_posteriors_batch != nullptr) ? prob_double_to_llr_int(0.02) : 0;
  last_shot_iters_.assign(num_shots, 0);
  last_shot_min_abs_llr_.assign(num_shots, 32767);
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
  auto get_shot_sparse_priors =
      [&](size_t s) -> const std::vector<std::pair<size_t, LLR_INT>>* {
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

  if (params_.bp_mode == BpMode::kWavefront) {
    std::vector<size_t> dets_size_t;
    std::vector<LLR_INT> unconv_post_final;
    std::vector<LLR_INT> unconv_post_tstar;
    const bool need_unconv_post = (post_processor != nullptr);

    for (size_t shot = 0; shot < num_shots; ++shot) {
      const auto& evs = detection_events_batch[shot];
      dets_size_t.assign(evs.begin(), evs.end());
      const auto* sp_priors = get_shot_sparse_priors(shot);

      const auto t_bp_start = ProfileClock::now();
      SparseShotBpResult s_res = bp_wavefront_min_sum_shot(
          graph_, dets_size_t, params_.max_iter, params_.normalization_factor,
          params_.stop_at_convergence, sp_priors,
          need_unconv_post ? &unconv_post_final : nullptr,
          need_unconv_post ? &unconv_post_tstar : nullptr);
      profile_.t_bp += seconds_since(t_bp_start);
      profile_.num_decode_calls++;

      if (s_res.bp_res.converged || post_processor == nullptr) {
        last_shot_iters_[shot] =
            (s_res.bp_res.converged ? 0 : 200) + static_cast<int>(s_res.bp_res.num_iters);
        profile_.num_shots++;
        if (s_res.bp_res.converged) {
          profile_.num_converged++;
          profile_.num_primary_bp_converged++;
        }
        profile_.record_iters(s_res.bp_res.num_iters, s_res.bp_res.converged);
        profile_.sum_active_checks += s_res.active_checks_visited;

        const auto t_post_start = ProfileClock::now();
        std::vector<uint8_t> obs_result(num_obs, 0);
        for (size_t v : s_res.flipped_vars) {
          for (int obs : hyperedge_observables_[v]) {
            if (obs >= 0) obs_result[obs] ^= 1;
          }
        }
        results[shot] = std::move(obs_result);
        if (predicted_errors_batch != nullptr) {
          (*predicted_errors_batch)[shot] = std::move(s_res.flipped_vars);
        }
        profile_.t_post += seconds_since(t_post_start);
      } else {
        last_shot_iters_[shot] = 200 + static_cast<int>(s_res.bp_res.num_iters);
        int min_m = 32767;
        for (LLR_INT x : unconv_post_final) {
          min_m = std::min(min_m, std::abs(static_cast<int>(x)));
        }
        last_shot_min_abs_llr_[shot] = min_m;
        profile_.num_shots++;
        profile_.record_iters(s_res.bp_res.num_iters, false);
        profile_.sum_active_checks += s_res.active_checks_visited;

        const auto t_post_start = ProfileClock::now();
        struct CandidateSolution {
          std::vector<uint8_t> obs;
          double weight = 0.0;
        };
        std::vector<CandidateSolution> candidates;
        candidates.reserve(4);

        const auto* shot_priors = get_shot_dense_priors(shot);
        std::vector<size_t> best_errs;
        std::vector<size_t> cand_errs;
        size_t first_i_sat = 0;
        std::vector<uint8_t> best_obs = post_processor->process(
            s_res.bp_res, unconv_post_final, evs, hyperedge_observables_, &best_errs, shot_priors,
            /*custom_col_cap=*/0, &first_i_sat);
        double best_w = compute_error_set_weight(graph_, shot_priors, best_errs);
        candidates.push_back({best_obs, best_w});
        const size_t adaptive_col_cap =
            (first_i_sat > 0) ? std::max<size_t>(128, 4 * first_i_sat) : 0;

        auto try_sparse_seed = [&](const std::vector<LLR_INT>& post_seed) {
          if (post_seed.empty()) return;
          cand_errs.clear();
          std::vector<uint8_t> cand_obs = post_processor->process(
              s_res.bp_res, post_seed, evs, hyperedge_observables_, &cand_errs, shot_priors,
              adaptive_col_cap);
          double w = compute_error_set_weight(graph_, shot_priors, cand_errs);
          candidates.push_back({cand_obs, w});
          if (w + 1e-5 < best_w) {
            best_w = w;
            best_obs = std::move(cand_obs);
            best_errs = std::move(cand_errs);
          }
        };

        if (num_obs > 0) {
          if (params_.osd_min_syndrome_snapshot && !unconv_post_tstar.empty() &&
              unconv_post_tstar != unconv_post_final) {
            try_sparse_seed(unconv_post_tstar);
          }
        }

        const size_t total_valid_candidates = candidates.size();
        bool low_confidence = false;
        if (total_valid_candidates < 2) {
          low_confidence = true;
        } else {
          size_t agree_count = 0;
          double min_diff_w = std::numeric_limits<double>::infinity();
          for (const auto& cand : candidates) {
            if (cand.obs == best_obs) {
              agree_count++;
            } else {
              if (cand.weight < min_diff_w) {
                min_diff_w = cand.weight;
              }
            }
          }
          double agreement_fraction = static_cast<double>(agree_count) / total_valid_candidates;
          double delta_w = std::isinf(min_diff_w)
                               ? std::numeric_limits<double>::infinity()
                               : (min_diff_w - best_w);
          const double fallback_margin = params_.fallback_margin;
          low_confidence = (agreement_fraction < 0.999 || delta_w < fallback_margin);
        }
        if (low_confidence_shots != nullptr) {
          (*low_confidence_shots)[shot] = low_confidence ? 1 : 2;
        }

        results[shot] = std::move(best_obs);
        if (predicted_errors_batch != nullptr) {
          (*predicted_errors_batch)[shot] = std::move(best_errs);
        }
        profile_.t_post += seconds_since(t_post_start);
      }
    }
    return results;
  }

  const size_t batch_stride = BP_BATCH_SIZE;
  const size_t max_batch_shots = params_.bp_simd_batch ? BP_BATCH_SIZE : 1;
  std::vector<std::vector<size_t>> current_batch;
  std::vector<size_t> current_shot_indices;
  alignas(64) std::vector<LLR_INT> posteriors_flat(num_vars * batch_stride);
  alignas(64) std::vector<LLR_INT> tstar_posteriors_flat(num_vars * batch_stride);
  alignas(64) std::vector<LLR_INT> min_posteriors_flat(num_vars * batch_stride);
  alignas(64) std::vector<LLR_INT> custom_priors_flat(num_vars * batch_stride);
  std::vector<LLR_INT> shot_posteriors(num_vars);

  // Two-stage survivor compaction (Markidis et al., arXiv:2610.28867v1):
  // If max_iter > 4 and stop_at_convergence is enabled, run a fast Stage-1 pass of 4 iterations
  // on all batches, immediately retiring converged shots (>82% on bb_d6) and compacting only
  // the unconverged survivors across batches into dense batch_stride survivor batches for Stage-2.
  const bool use_survivor_compaction = params_.bp_compaction && params_.stop_at_convergence &&
                                       (params_.max_iter > 4) && (num_shots > max_batch_shots);
  const size_t stage1_iters = use_survivor_compaction ? 4 : params_.max_iter;
  const bool enable_unconv_osd =
      (post_processor != nullptr) && (num_obs > 0 || predicted_errors_batch != nullptr);
  const bool enable_unconv_relay =
      enable_unconv_osd && params_.osd_relay_legs && (params_.max_iter >= 10);
  struct SurvivorBpState {
    size_t real_shot_idx;
    std::vector<LLR_INT> posteriors;
    std::vector<LLR_INT> tstar_posteriors;
    std::vector<LLR_INT> min_posteriors;
    std::vector<LLR_INT> check_to_var_messages;
  };
  std::vector<SurvivorBpState> survivor_states;

  struct UnconvergedShotState {
    size_t real_shot_idx;
    BPResult bp_res;
    std::vector<LLR_INT> post_final;
    BPResult tstar_res{false, 0, 0};
    std::vector<LLR_INT> post_tstar;
    std::vector<LLR_INT> post_min;
    BPResult r1_res{false, 0, 0};
    std::vector<LLR_INT> post_r1;
    std::vector<LLR_INT> post_r1_min;
    BPResult r2_res{false, 0, 0};
    std::vector<LLR_INT> post_r2;
    std::vector<LLR_INT> post_r2_min;
    bool retired = false;
  };
  std::vector<UnconvergedShotState> still_unconv;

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

  auto finalize_shot = [&](size_t real_shot_idx, const BPResult& bp_res,
                           const std::vector<LLR_INT>& flat_post, size_t lane_b,
                           int iter_offset = 0) {
    const auto t_deint_start = ProfileClock::now();
    int min_m = 32767;
    for (size_t v = 0; v < num_vars; ++v) {
      LLR_INT val = flat_post[v * batch_stride + lane_b];
      shot_posteriors[v] = val;
      min_m = std::min(min_m, std::abs(static_cast<int>(val)));
    }
    extract_soft_hints(real_shot_idx, shot_posteriors);
    const int eff_offset = bp_res.converged ? iter_offset : 200;
    last_shot_iters_[real_shot_idx] = eff_offset + static_cast<int>(bp_res.num_iters);
    last_shot_min_abs_llr_[real_shot_idx] = min_m;
    profile_.t_deinterleave += seconds_since(t_deint_start);

    profile_.num_shots++;
    profile_.num_converged += bp_res.converged ? 1 : 0;
    if (bp_res.converged && iter_offset == 0) {
      profile_.num_primary_bp_converged++;
    }
    profile_.record_iters(bp_res.num_iters, bp_res.converged);

    const auto t_post_start = ProfileClock::now();
    const auto* shot_priors = get_shot_dense_priors(real_shot_idx);
    if (post_processor != nullptr) {
      results[real_shot_idx] = post_processor->process(
          bp_res, shot_posteriors, detection_events_batch[real_shot_idx],
          hyperedge_observables_,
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

  auto record_unconverged_shot = [&](size_t real_shot_idx, const BPResult& bp_res, size_t lane_b,
                                     bool has_tstar) {
    const auto t_deint_start = ProfileClock::now();
    UnconvergedShotState uc;
    uc.real_shot_idx = real_shot_idx;
    uc.bp_res = bp_res;
    uc.post_final.resize(num_vars);
    for (size_t v = 0; v < num_vars; ++v) {
      uc.post_final[v] = posteriors_flat[v * batch_stride + lane_b];
    }
    if (has_tstar) {
      uc.tstar_res = BPResult{false, bp_res.num_iters, bp_res.unsat_checks};
      uc.post_tstar.resize(num_vars);
      uc.post_min.resize(num_vars);
      for (size_t v = 0; v < num_vars; ++v) {
        const size_t idx = v * batch_stride + lane_b;
        uc.post_tstar[v] = tstar_posteriors_flat[idx];
        uc.post_min[v] = min_posteriors_flat[idx];
      }
    }
    profile_.t_deinterleave += seconds_since(t_deint_start);
    still_unconv.push_back(std::move(uc));
  };

  auto populate_batch_custom_priors =
      [&](size_t actual_size, auto get_real_shot_fn) -> const std::vector<LLR_INT>* {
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

      const bool track_stage1_tstar =
          (enable_unconv_osd && params_.osd_min_syndrome_snapshot);
      const auto t_bp_start = ProfileClock::now();
      std::vector<BPResult> bp_results = bp_serial_min_sum(
          graph_, current_batch, posteriors_flat, stage1_iters,
          params_.normalization_factor, params_.stop_at_convergence, params_.random_schedule,
          params_.random_seed, priors_flat_ptr, 0,
          track_stage1_tstar ? &tstar_posteriors_flat : nullptr,
          params_.bp_serial_schedule, params_.bp_simd_batch,
          0, params_.bp_compaction,
          track_stage1_tstar ? &min_posteriors_flat : nullptr);
      profile_.t_bp += seconds_since(t_bp_start);
      profile_.num_decode_calls++;

      for (size_t b = 0; b < actual_size; ++b) {
        size_t real_shot_idx = current_shot_indices[b];
        if (bp_results[b].converged) {
          finalize_shot(real_shot_idx, bp_results[b], posteriors_flat, b);
        } else if (use_survivor_compaction) {
          SurvivorBpState st;
          st.real_shot_idx = real_shot_idx;
          st.posteriors.resize(num_vars);
          for (size_t v = 0; v < num_vars; ++v) {
            st.posteriors[v] = posteriors_flat[v * batch_stride + b];
          }
          if (track_stage1_tstar) {
            st.tstar_posteriors.resize(num_vars);
            st.min_posteriors.resize(num_vars);
            for (size_t v = 0; v < num_vars; ++v) {
              const size_t idx = v * batch_stride + b;
              st.tstar_posteriors[v] = tstar_posteriors_flat[idx];
              st.min_posteriors[v] = min_posteriors_flat[idx];
            }
          }
          st.check_to_var_messages.resize(graph_.num_edges);
          for (size_t e = 0; e < graph_.num_edges; ++e) {
            st.check_to_var_messages[e] = graph_.check_to_var_messages[e * batch_stride + b];
          }
          survivor_states.push_back(std::move(st));
        } else if (enable_unconv_osd) {
          record_unconverged_shot(real_shot_idx, bp_results[b], b, track_stage1_tstar);
        } else {
          finalize_shot(real_shot_idx, bp_results[b], posteriors_flat, b);
        }
      }
      current_batch.clear();
      current_shot_indices.clear();
    }
  }

  // Stage 2: Process compacted unconverged survivor shots in dense batch_stride batches,
  // resuming from iteration 4 (stage1_iters) with saved (L, R) state.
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

      const bool track_stage2_tstar = enable_unconv_osd && params_.osd_min_syndrome_snapshot;
      for (size_t v = 0; v < num_vars; ++v) {
        for (size_t b = 0; b < actual_size; ++b) {
          const auto& surv = survivor_states[current_survivor_state_indices[b]];
          const size_t idx = v * batch_stride + b;
          posteriors_flat[idx] = surv.posteriors[v];
          if (track_stage2_tstar && !surv.tstar_posteriors.empty()) {
            tstar_posteriors_flat[idx] = surv.tstar_posteriors[v];
            min_posteriors_flat[idx] = surv.min_posteriors[v];
          }
        }
        for (size_t b = actual_size; b < batch_stride; ++b) {
          const size_t idx = v * batch_stride + b;
          posteriors_flat[idx] = graph_.priors[v];
          if (track_stage2_tstar) {
            tstar_posteriors_flat[idx] = graph_.priors[v];
            min_posteriors_flat[idx] = graph_.priors[v];
          }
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
          graph_, current_batch, posteriors_flat, params_.max_iter,
          params_.normalization_factor, params_.stop_at_convergence, params_.random_schedule,
          params_.random_seed, priors_flat_ptr, 0,
          track_stage2_tstar ? &tstar_posteriors_flat : nullptr,
          params_.bp_serial_schedule, params_.bp_simd_batch,
          stage1_iters, true,
          track_stage2_tstar ? &min_posteriors_flat : nullptr);
      profile_.t_bp += seconds_since(t_bp_start);
      profile_.num_decode_calls++;

      for (size_t b = 0; b < actual_size; ++b) {
        size_t real_shot_idx = current_shot_indices[b];
        if (bp_results[b].converged || !enable_unconv_osd) {
          finalize_shot(real_shot_idx, bp_results[b], posteriors_flat, b);
        } else {
          record_unconverged_shot(real_shot_idx, bp_results[b], b, track_stage2_tstar);
        }
      }
      current_batch.clear();
      current_shot_indices.clear();
      current_survivor_state_indices.clear();
    }
  }

  if (still_unconv.empty()) {
    return results;
  }

  // Stage 3: Damped Relay Legs on compacted still-unconverged survivors.
  // Any shot that converges in Relay Leg 1 or Relay Leg 2 is immediately retired via
  // finalize_shot (incurring 0 OSD Gaussian-elimination calls).
  if (enable_unconv_relay) {
    const size_t relay_iters = std::min<size_t>(params_.max_iter, 30);
    struct RelayLegSpec {
      float norm_factor;
      int damping_num;
      uint64_t seed_xor;
      int leg_id;
    };
    const RelayLegSpec relay_specs[2] = {
        {0.875f, 1, 0x9e3779b97f4a7c15ULL, 1},
        {0.625f, 2, 0xbf58476d1ce4e5b9ULL, 2},
    };

    for (const auto& spec : relay_specs) {
      std::vector<size_t> leg_indices;
      leg_indices.reserve(still_unconv.size());
      for (size_t idx = 0; idx < still_unconv.size(); ++idx) {
        if (still_unconv[idx].retired || still_unconv[idx].bp_res.converged) continue;
        leg_indices.push_back(idx);
      }

      for (size_t k = 0; k < leg_indices.size(); ++k) {
        size_t idx = leg_indices[k];
        size_t real_shot = still_unconv[idx].real_shot_idx;
        current_batch.push_back(std::vector<size_t>(detection_events_batch[real_shot].begin(),
                                                    detection_events_batch[real_shot].end()));
        current_shot_indices.push_back(idx);

        if (current_batch.size() == max_batch_shots || k == leg_indices.size() - 1) {
          size_t actual_size = current_batch.size();
          while (current_batch.size() < batch_stride) {
            current_batch.push_back({});
          }

          const std::vector<LLR_INT>* priors_flat_ptr =
              populate_batch_custom_priors(actual_size, [&](size_t b) {
                return still_unconv[current_shot_indices[b]].real_shot_idx;
              });

          const auto t_bp_start = ProfileClock::now();
          std::vector<BPResult> r_results = bp_serial_min_sum(
              graph_, current_batch, posteriors_flat, relay_iters,
              spec.norm_factor, params_.stop_at_convergence, /*random_schedule=*/true,
              params_.random_seed ^ spec.seed_xor, priors_flat_ptr, spec.damping_num,
              params_.osd_min_syndrome_snapshot ? &tstar_posteriors_flat : nullptr,
              params_.bp_serial_schedule, params_.bp_simd_batch,
              0, true,
              params_.osd_min_syndrome_snapshot ? &min_posteriors_flat : nullptr);
          profile_.t_bp += seconds_since(t_bp_start);
          profile_.num_decode_calls++;

          const auto& src_flat =
              params_.osd_min_syndrome_snapshot ? tstar_posteriors_flat : posteriors_flat;
          for (size_t b = 0; b < actual_size; ++b) {
            size_t u_i = current_shot_indices[b];
            auto& uc = still_unconv[u_i];
            if (r_results[b].converged) {
              finalize_shot(uc.real_shot_idx, r_results[b], posteriors_flat, b, 100);
              uc.retired = true;
              continue;
            }
            const auto t_deint_start = ProfileClock::now();
            BPResult& dst_res = (spec.leg_id == 1) ? uc.r1_res : uc.r2_res;
            std::vector<LLR_INT>& dst_post = (spec.leg_id == 1) ? uc.post_r1 : uc.post_r2;
            std::vector<LLR_INT>& dst_min = (spec.leg_id == 1) ? uc.post_r1_min : uc.post_r2_min;
            dst_res = r_results[b];
            dst_post.resize(num_vars);
            if (params_.osd_min_syndrome_snapshot) dst_min.resize(num_vars);
            for (size_t v = 0; v < num_vars; ++v) {
              const size_t idx = v * batch_stride + b;
              dst_post[v] = src_flat[idx];
              if (params_.osd_min_syndrome_snapshot) dst_min[v] = min_posteriors_flat[idx];
            }
            profile_.t_deinterleave += seconds_since(t_deint_start);
          }

          current_batch.clear();
          current_shot_indices.clear();
        }
      }
    }
  }

  // Evaluate Multi-Seed OSD across distinct BP trajectories (Stage-2 final/t*, Relay-1 t*,
  // Relay-2 t*) on truly unconverged shots and select the minimum-prior-weight valid codeword.
  std::vector<size_t> best_errs;
  std::vector<size_t> cand_errs;
  for (size_t u = 0; u < still_unconv.size(); ++u) {
    auto& uc = still_unconv[u];
    if (uc.retired) continue;
    const size_t real_shot_idx = uc.real_shot_idx;
    const auto& dets = detection_events_batch[real_shot_idx];
    const std::vector<LLR_INT>* shot_priors = get_shot_dense_priors(real_shot_idx);

    profile_.num_shots++;
    profile_.record_iters(uc.bp_res.num_iters, false);
    last_shot_iters_[real_shot_idx] = 200 + static_cast<int>(uc.bp_res.num_iters);
    {
      int min_m = 32767;
      for (LLR_INT x : uc.post_final) {
        min_m = std::min(min_m, std::abs(static_cast<int>(x)));
      }
      last_shot_min_abs_llr_[real_shot_idx] = min_m;
    }

    const auto t_post_start = ProfileClock::now();
    struct CandidateSolution {
      std::vector<uint8_t> obs;
      double weight = 0.0;
    };
    std::vector<CandidateSolution> candidates;
    candidates.reserve(8);

    auto build_traj_env = [&](const std::vector<LLR_INT>& ref_post,
                              const std::vector<LLR_INT>& mn_post,
                              std::vector<LLR_INT>& out_post) {
      out_post.resize(num_vars);
      for (size_t v = 0; v < num_vars; ++v) {
        const LLR_INT ts = ref_post[v];
        const LLR_INT mn = std::min(ts, mn_post[v]);
        if (ts >= 0) {
          out_post[v] = (mn < 0) ? std::clamp<LLR_INT>(255 + (mn >> 6), 0, 255)
                                 : (256 + mn + (ts >> 5));
        } else {
          out_post[v] = -std::clamp<LLR_INT>(1 + ((-ts) >> 5), 1, 255);
        }
      }
    };

    const bool has_tstar = (params_.osd_min_syndrome_snapshot && !uc.post_tstar.empty());
    const bool has_traj = (has_tstar && !uc.post_min.empty());

    best_errs.clear();
    size_t first_i_sat = 0;
    size_t best_corr_size = 0;
    const std::vector<LLR_INT>& primary_seed = has_tstar ? uc.post_tstar : uc.post_final;
    const BPResult& primary_res = has_tstar ? uc.tstar_res : uc.bp_res;
    std::vector<uint8_t> best_obs = post_processor->process(
        primary_res, primary_seed, dets, hyperedge_observables_, &best_errs, shot_priors,
        /*custom_col_cap=*/0, &first_i_sat, &best_corr_size);
    double best_w = compute_error_set_weight(graph_, shot_priors, best_errs);
    candidates.push_back({best_obs, best_w});
    const size_t adaptive_col_cap =
        (first_i_sat > 0) ? std::max<size_t>(128, 4 * first_i_sat) : 0;

    const bool enable_seed_pruning = params_.osd_col_truncation && params_.osd_partial_sort;
    bool seed_agreed = false;
    bool any_comp_obs_disagree = false;
    auto should_prune_relay = [&]() {
      return enable_seed_pruning &&
             (best_errs.size() <= 2 || (seed_agreed && best_corr_size <= 1));
    };

    auto try_seed = [&](const BPResult& res, const std::vector<LLR_INT>& post_seed) {
      if (post_seed.empty()) return;
      cand_errs.clear();
      size_t cand_corr_size = 0;
      std::vector<uint8_t> cand_obs = post_processor->process(
          res, post_seed, dets, hyperedge_observables_, &cand_errs, shot_priors,
          adaptive_col_cap, /*out_i_sat=*/nullptr, &cand_corr_size);
      double w = compute_error_set_weight(graph_, shot_priors, cand_errs);
      candidates.push_back({cand_obs, w});
      if (cand_errs == best_errs) {
        seed_agreed = true;
        best_corr_size = std::min(best_corr_size, cand_corr_size);
        return;
      }
      if (!params_.osd_cycle_recombine) {
        if (w + 1e-5 < best_w) {
          best_w = w;
          best_obs = std::move(cand_obs);
          best_errs = std::move(cand_errs);
          best_corr_size = cand_corr_size;
          seed_agreed = false;
        }
        return;
      }
      bool comp_obs_dis = false;
      bool had_invalid = false;
      std::vector<uint32_t>* amb_ptr =
          ambiguous_dets_batch ? &(*ambiguous_dets_batch)[real_shot_idx] : nullptr;
      bool changed = recombine_error_sets(best_errs, cand_errs, shot_priors, amb_ptr,
                                          &comp_obs_dis, &had_invalid);
      if (comp_obs_dis) any_comp_obs_disagree = true;
      if (changed) {
        best_w = compute_error_set_weight(graph_, shot_priors, best_errs);
        best_obs = observables_from_errors(best_errs);
        best_corr_size = std::min(best_corr_size, cand_corr_size);
        seed_agreed = false;
      } else if (had_invalid && w + 1e-5 < best_w) {
        best_errs = cand_errs;
        best_w = w;
        best_obs = std::move(cand_obs);
        best_corr_size = cand_corr_size;
        seed_agreed = false;
      }
    };

    if (!enable_seed_pruning || (best_errs.size() > 1 && (num_obs > 0 || best_errs.size() >= 3))) {
      if (has_tstar && uc.post_final != uc.post_tstar) {
        try_seed(uc.bp_res, uc.post_final);
      }
      if (has_traj && !should_prune_relay()) {
        std::vector<LLR_INT> traj_env_post;
        build_traj_env(uc.post_tstar, uc.post_min, traj_env_post);
        try_seed(uc.tstar_res, traj_env_post);
        if (!should_prune_relay() && uc.post_min != uc.post_tstar && uc.post_min != uc.post_final) {
          try_seed(uc.tstar_res, uc.post_min);
        }
      }
      if (params_.osd_relay_legs && !should_prune_relay()) {
        try_seed(uc.r1_res, uc.post_r1);
        if (!should_prune_relay() && num_obs > 0 && best_errs.size() >= 3 &&
            !uc.post_r1_min.empty() && uc.post_r1_min != uc.post_r1) {
          try_seed(uc.r1_res, uc.post_r1_min);
        }
        if (!should_prune_relay()) {
          try_seed(uc.r2_res, uc.post_r2);
          if (!should_prune_relay() && num_obs > 0 && best_errs.size() >= 3 &&
              !uc.post_r2_min.empty() && uc.post_r2_min != uc.post_r2) {
            try_seed(uc.r2_res, uc.post_r2_min);
          }
        }
      }
    }

    const size_t total_valid_candidates = candidates.size();
    bool low_confidence = false;
    if (total_valid_candidates < 2) {
      low_confidence = !should_prune_relay();
    } else {
      size_t agree_count = 0;
      double min_diff_w = std::numeric_limits<double>::infinity();
      for (const auto& cand : candidates) {
        if (cand.obs == best_obs) {
          agree_count++;
        } else {
          if (cand.weight < min_diff_w) {
            min_diff_w = cand.weight;
          }
        }
      }
      double agreement_fraction = static_cast<double>(agree_count) / total_valid_candidates;
      double delta_w = std::isinf(min_diff_w)
                           ? std::numeric_limits<double>::infinity()
                           : (min_diff_w - best_w);
      const double fallback_margin = params_.fallback_margin;
      low_confidence =
          (agreement_fraction < 0.999 || delta_w < fallback_margin || any_comp_obs_disagree);
    }
    if (low_confidence_shots != nullptr) {
      (*low_confidence_shots)[real_shot_idx] = low_confidence ? 1 : 2;
    }

    extract_soft_hints(real_shot_idx, primary_seed);
    results[real_shot_idx] = std::move(best_obs);
    if (predicted_errors_batch != nullptr) {
      (*predicted_errors_batch)[real_shot_idx] = std::move(best_errs);
    }
    profile_.t_post += seconds_since(t_post_start);
  }

  return results;
}

}  // namespace bp
