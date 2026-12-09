#include "bp/osd_post_processor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>

#include "bp/bp_params.h"
#include "stim.h"

namespace bp {
namespace {

using ProfileClock = std::chrono::steady_clock;

inline double seconds_since(const ProfileClock::time_point& start) {
  return std::chrono::duration<double>(ProfileClock::now() - start).count();
}

// Check if residual syndrome S_res has zero bits at or above index num_solved (unpivoted
// detectors).
inline bool is_residual_syndrome_satisfied(const stim::simd_bits<64>& S_res,
                                           const stim::simd_bits<64>& unpivoted_mask,
                                           size_t det_words) {
  for (size_t w = 0; w < det_words; ++w) {
    if ((S_res.u64[w] & unpivoted_mask.u64[w]) != 0) return false;
  }
  return true;
}

}  // namespace

OsdPostProcessor::OsdPostProcessor(const TannerGraph& graph, size_t osd_order, size_t osd_weight,
                                   float osd_truncation_factor, bool osd_early_exit,
                                   bool osd_col_truncation, bool osd_partial_sort,
                                   bool osd_cluster_decompose, bool osd_bitpack)
    : graph_(graph),
      osd_order_(osd_order),
      osd_weight_(osd_weight),
      osd_truncation_factor_(osd_truncation_factor),
      osd_early_exit_(osd_early_exit),
      osd_col_truncation_(osd_col_truncation),
      osd_partial_sort_(osd_partial_sort),
      osd_cluster_decompose_(osd_cluster_decompose),
      osd_bitpack_(osd_bitpack) {
  const size_t num_errors = graph_.num_vars;
  const size_t num_detectors = graph_.num_checks;
  base_var_cost_.assign(num_errors, 1.0);
  for (size_t v = 0; v < num_errors; ++v) {
    double c = std::abs(llr_int_to_double(graph_.priors[v]));
    base_var_cost_[v] = (c > 0.0) ? c : 1e-3;
  }
  det_local_stamp_.assign(num_detectors, 0);
  det_comp_stamp_.assign(num_detectors, 0);
  global_to_local_det_.assign(num_detectors, -1);
  var_seen_stamp_.assign(num_errors, 0);
  var_int_stamp_.assign(num_errors, 0);
  var_bfs_stamp_.assign(num_errors, 0);
  scratch_gen_ = 1;
}

uint32_t OsdPostProcessor::next_scratch_gen() {
  if (++scratch_gen_ == 0) {
    std::fill(det_local_stamp_.begin(), det_local_stamp_.end(), 0);
    std::fill(det_comp_stamp_.begin(), det_comp_stamp_.end(), 0);
    std::fill(var_seen_stamp_.begin(), var_seen_stamp_.end(), 0);
    std::fill(var_int_stamp_.begin(), var_int_stamp_.end(), 0);
    std::fill(var_bfs_stamp_.begin(), var_bfs_stamp_.end(), 0);
    scratch_gen_ = 1;
  }
  return scratch_gen_;
}

std::vector<uint8_t> OsdPostProcessor::process(
    const BPResult& bp_result, const std::vector<LLR_INT>& posteriors,
    const std::vector<uint64_t>& detection_events,
    const std::vector<std::vector<int>>& hyperedge_observables,
    std::vector<size_t>* predicted_errors, const std::vector<LLR_INT>* custom_priors,
    size_t custom_col_cap, size_t* out_i_sat, size_t* out_corr_size) {
  const auto t_call_start = ProfileClock::now();
  profile_.num_calls++;
  if (out_i_sat != nullptr) *out_i_sat = 0;
  if (out_corr_size != nullptr) *out_corr_size = 0;
  const size_t num_errors = graph_.num_vars, num_detectors = graph_.num_checks;

  size_t num_observables = 0;
  for (const auto& obs_list : hyperedge_observables) {
    for (int obs : obs_list) {
      if (obs >= 0) num_observables = std::max(num_observables, static_cast<size_t>(obs) + 1);
    }
  }

  auto record_flipped_var = [&](size_t v, std::vector<uint8_t>& obs_result) {
    if (predicted_errors != nullptr) predicted_errors->push_back(v);
    for (int obs : hyperedge_observables[v]) {
      if (obs >= 0) obs_result[obs] ^= 1;
    }
  };

  if (bp_result.converged) {
    if (predicted_errors != nullptr) predicted_errors->clear();
    std::vector<uint8_t> obs_result(num_observables, 0);
    for (size_t i = 0; i < num_errors; ++i) {
      if (posteriors[i] < 0) record_flipped_var(i, obs_result);
    }
    profile_.num_converged_early_exits++;
    profile_.t_converged_passthrough += seconds_since(t_call_start);
    return obs_result;
  }

  const auto t_osd_start = ProfileClock::now();
  profile_.num_osd_invocations++;
  profile_.sum_num_errors += num_errors;
  profile_.sum_num_detectors += num_detectors;

  const bool has_custom_priors = (custom_priors != nullptr);
  auto var_cost = [&](size_t c) -> double {
    double prior_c = has_custom_priors
                         ? std::max(1e-3, std::abs(llr_int_to_double((*custom_priors)[c])))
                         : base_var_cost_[c];
    return std::max(1e-4,
                    prior_c + 1e-4 * std::clamp(llr_int_to_double(posteriors[c]), -50.0, 50.0));
  };

  auto t_phase = t_osd_start;
  std::vector<uint8_t> e_hard(num_errors, 0);
  for (size_t i = 0; i < num_errors; ++i) {
    if (posteriors[i] < 0) e_hard[i] = 1;
  }
  profile_.t_hard_decision += seconds_since(t_phase);

  t_phase = ProfileClock::now();
  const size_t det_words = (std::max<size_t>(1, num_detectors) + 63) / 64;
  const size_t det_bits = det_words * 64;
  stim::simd_bits<64> S_res(det_bits);
  for (uint64_t d : detection_events) {
    if (d < num_detectors) S_res[d] ^= true;
  }
  for (size_t i = 0; i < num_errors; ++i) {
    if (e_hard[i]) {
      for (size_t e = graph_.var_edge_offsets[i]; e < graph_.var_edge_offsets[i + 1]; ++e) {
        S_res[graph_.var_edges[e]] ^= true;
      }
    }
  }

  std::vector<size_t> unsat_dets;
  for (size_t w = 0; w < det_words; ++w) {
    uint64_t word = S_res.u64[w];
    while (word != 0) {
      size_t d = (w << 6) + __builtin_ctzll(word);
      if (d < num_detectors) unsat_dets.push_back(d);
      word &= word - 1;
    }
  }

  if (unsat_dets.empty()) {
    profile_.t_residual += seconds_since(t_phase);
    if (predicted_errors != nullptr) predicted_errors->clear();
    std::vector<uint8_t> obs_result(num_observables, 0);
    for (size_t c = 0; c < num_errors; ++c) {
      if (e_hard[c]) record_flipped_var(c, obs_result);
    }
    profile_.t_total += seconds_since(t_osd_start);
    return obs_result;
  }

  auto cmp = [&](size_t a, size_t b) {
    const LLR_UINT ma = static_cast<LLR_UINT>(std::abs(posteriors[a]));
    const LLR_UINT mb = static_cast<LLR_UINT>(std::abs(posteriors[b]));
    return (ma != mb) ? (ma < mb) : (a < b);
  };
  auto flip_delta = [&](size_t c) -> double { return e_hard[c] ? -var_cost(c) : var_cost(c); };

  const size_t eff_order = (osd_weight_ >= 2 && osd_order_ >= 30) ? (osd_order_ * 2) : osd_order_;
  const size_t max_wide_order = std::max<size_t>(eff_order, 120);

  // Cluster-decomposed local residual OSD: on large Tanner graphs (row width > 2 cache lines),
  // solve disconnected residual neighborhoods in compact O(|D_k|^2) bitmatrices so already-
  // converged regions neither slow down Gauss-Jordan RREF nor starve hard clusters of OSD-CS
  // free columns.
  size_t local_corr_total = 0;
  if (osd_cluster_decompose_ && osd_early_exit_ && osd_col_truncation_ && num_detectors > 1024) {
    const size_t max_local_dets = std::max<size_t>(256, num_detectors / 2);
    std::vector<size_t> remaining_unsat = unsat_dets;

    struct LocalFreeCandidate {
      size_t local_idx;
      std::vector<size_t> piv_rows;
    };
    struct LocalImprovingMove {
      double weight;
      uint32_t count;
      size_t f_idx[4];
    };

    auto solve_single_cluster = [&](const std::vector<size_t>& D_k, std::vector<size_t>& V_k,
                                    int expand_round, size_t comp_unsat_count) -> bool {
      const size_t m_k = D_k.size();
      const size_t n_k = V_k.size();
      if (m_k == 0 || n_k == 0) return false;

      const auto t_sort0 = ProfileClock::now();
      std::sort(V_k.begin(), V_k.end(), cmp);
      profile_.t_sort += seconds_since(t_sort0);

      const auto t_mat0 = ProfileClock::now();
      const size_t det_words_k = (m_k + 63) / 64;
      const size_t det_bits_k = det_words_k * 64;
      for (size_t r = 0; r < m_k; ++r) {
        global_to_local_det_[D_k[r]] = static_cast<int32_t>(r);
      }
      stim::simd_bits<64> S_k(det_bits_k);
      stim::simd_bits<64> unpiv_k(det_bits_k);
      for (size_t r = 0; r < m_k; ++r) {
        unpiv_k[r] = true;
        if (S_res[D_k[r]]) S_k[r] = true;
      }
      profile_.t_matrix_build += seconds_since(t_mat0);

      const auto t_elim0 = ProfileClock::now();
      size_t num_solved_k = 0;
      size_t cols_proc_k = 0;
      std::vector<size_t> row_to_basis_col_k;
      row_to_basis_col_k.reserve(std::min<size_t>(m_k, 256));
      std::vector<size_t> pivot_det_k;
      pivot_det_k.reserve(std::min<size_t>(m_k, 256));
      std::vector<stim::simd_bits<64>> pivot_elim_vec_k;
      pivot_elim_vec_k.reserve(std::min<size_t>(m_k, 256));
      std::vector<int32_t> det_to_piv_row_k(m_k, -1);
      std::vector<uint8_t> col_elim_k(n_k, 0);
      std::vector<LocalFreeCandidate> free_cands_k;
      free_cands_k.reserve(max_wide_order + 32);
      stim::simd_bits<64> v_k(det_bits_k);

      auto elim_k = [&](size_t i, bool record_free) {
        col_elim_k[i] = 1;
        cols_proc_k++;
        size_t c = V_k[i];
        v_k.clear();
        for (size_t e = graph_.var_edge_offsets[c]; e < graph_.var_edge_offsets[c + 1]; ++e) {
          size_t ld = static_cast<size_t>(global_to_local_det_[graph_.var_edges[e]]);
          int32_t q = det_to_piv_row_k[ld];
          if (q >= 0) {
            v_k ^= pivot_elim_vec_k[q];
          } else {
            v_k[ld] ^= true;
          }
        }
        size_t ld_piv = SIZE_MAX;
        for (size_t w = 0; w < det_words_k; ++w) {
          uint64_t m = v_k.u64[w] & unpiv_k.u64[w];
          if (m != 0) {
            ld_piv = (w << 6) + __builtin_ctzll(m);
            break;
          }
        }
        if (ld_piv != SIZE_MAX) {
          const size_t piv_idx = num_solved_k++;
          unpiv_k[ld_piv] = false;
          det_to_piv_row_k[ld_piv] = static_cast<int32_t>(piv_idx);
          pivot_det_k.push_back(ld_piv);
          row_to_basis_col_k.push_back(c);
          v_k[ld_piv] = false;
          if (S_k[ld_piv]) S_k ^= v_k;
          for (size_t q = 0; q < piv_idx; ++q) {
            if (pivot_elim_vec_k[q][ld_piv]) pivot_elim_vec_k[q] ^= v_k;
          }
          v_k[ld_piv] = true;
          pivot_elim_vec_k.push_back(v_k);
        } else if (record_free && osd_weight_ > 0) {
          std::vector<size_t> rows;
          for (size_t w = 0; w < det_words_k; ++w) {
            uint64_t word = v_k.u64[w];
            while (word != 0) {
              size_t ld = (w << 6) + __builtin_ctzll(word);
              rows.push_back(static_cast<size_t>(det_to_piv_row_k[ld]));
              word &= word - 1;
            }
          }
          free_cands_k.push_back({i, std::move(rows)});
        }
      };

      size_t i_sat_k = 0;
      for (size_t i = 0; i < n_k && num_solved_k < m_k &&
                         !is_residual_syndrome_satisfied(S_k, unpiv_k, det_words_k);
           ++i) {
        elim_k(i, true);
        i_sat_k = i + 1;
      }

      if (!is_residual_syndrome_satisfied(S_k, unpiv_k, det_words_k)) {
        profile_.t_elimination += seconds_since(t_elim0);
        profile_.sum_pivots_found += num_solved_k;
        profile_.sum_cols_processed += cols_proc_k;
        return false;
      }

      size_t active_free_cap_k = eff_order;
      if (osd_weight_ > 0) {
        size_t local_osd0_faults = 0;
        double local_osd0_weight = 0.0;
        for (size_t c : V_k) {
          if (e_hard[c]) {
            local_osd0_faults++;
            local_osd0_weight += var_cost(c);
          }
        }
        for (size_t r = 0; r < num_solved_k; ++r) {
          if (S_k[pivot_det_k[r]]) {
            size_t bc = row_to_basis_col_k[r];
            if (e_hard[bc]) {
              if (local_osd0_faults > 0) local_osd0_faults--;
              local_osd0_weight -= var_cost(bc);
            } else {
              local_osd0_faults++;
              local_osd0_weight += var_cost(bc);
            }
          }
        }
        if (local_osd0_faults >= 2 || local_osd0_weight >= 10.0 || comp_unsat_count >= 2) {
          active_free_cap_k = std::max<size_t>((num_observables > 0) ? 80 : eff_order,
                                               std::min<size_t>(eff_order * 2, 120));
        }
        const size_t elim_free_limit_k =
            (active_free_cap_k > eff_order)
                ? std::min<size_t>(active_free_cap_k * 2, max_wide_order)
                : eff_order;

        size_t last_ehard = i_sat_k;
        for (size_t i = i_sat_k; i < n_k; ++i) {
          if (e_hard[V_k[i]]) last_ehard = i + 1;
        }
        size_t extra_free_k = 0;
        for (size_t i = i_sat_k; i < n_k; ++i) {
          if (col_elim_k[i]) continue;
          if (i >= last_ehard && extra_free_k >= elim_free_limit_k) break;
          if (e_hard[V_k[i]] || extra_free_k < elim_free_limit_k) {
            size_t prev_fc = free_cands_k.size();
            elim_k(i, true);
            if (free_cands_k.size() > prev_fc) extra_free_k++;
          }
        }
      }
      profile_.t_elimination += seconds_since(t_elim0);
      profile_.sum_pivots_found += num_solved_k;
      profile_.sum_cols_processed += cols_proc_k;
      profile_.sum_max_osd_cols += n_k;

      const auto t_sol0 = ProfileClock::now();
      double base_hard_k = 0.0;
      for (size_t c : V_k) {
        if (e_hard[c]) base_hard_k += var_cost(c);
      }
      const size_t solved_words_k = (std::max<size_t>(1, num_solved_k) + 63) / 64;
      const size_t solved_bits_k = solved_words_k * 64;
      std::vector<double> basis_costs_k(solved_bits_k, 0.0);
      for (size_t r = 0; r < num_solved_k; ++r) {
        basis_costs_k[r] = flip_delta(row_to_basis_col_k[r]);
      }

      stim::simd_bits<64> S_solved_k(solved_bits_k);
      double osd0_piv_cost_k = 0.0;
      for (size_t r = 0; r < num_solved_k; ++r) {
        if (S_k[pivot_det_k[r]]) {
          S_solved_k[r] = true;
          osd0_piv_cost_k += basis_costs_k[r];
        }
      }
      const double osd0_weight_k = base_hard_k + osd0_piv_cost_k;
      double best_weight_k = osd0_weight_k;

      std::vector<size_t> free_cols_k;
      std::vector<stim::simd_bits<64>> F_columns_k;
      std::vector<double> F_costs_k;
      std::vector<size_t> best_free_indices_k;

      if (osd_weight_ > 0 && num_solved_k > 0 && eff_order > 0) {
        std::vector<uint8_t> active_pivot_k(num_solved_k, 0);
        for (size_t r = 0; r < num_solved_k; ++r) {
          if (S_solved_k[r] || basis_costs_k[r] < 0.0) active_pivot_k[r] = 1;
        }
        free_cols_k.reserve(active_free_cap_k);
        F_columns_k.reserve(active_free_cap_k);
        F_costs_k.reserve(active_free_cap_k);
        for (const auto& fc : free_cands_k) {
          size_t i = fc.local_idx;
          size_t c = V_k[i];
          const bool is_int_ehard = (e_hard[c] != 0);
          if (free_cols_k.size() >= active_free_cap_k && !is_int_ehard) continue;
          bool touches = is_int_ehard;
          for (size_t r : fc.piv_rows) {
            if (r < num_solved_k && active_pivot_k[r]) {
              touches = true;
              break;
            }
          }
          if (!touches) continue;
          free_cols_k.push_back(i);
          stim::simd_bits<64> f_col(solved_bits_k);
          for (size_t r : fc.piv_rows) {
            if (r < num_solved_k) f_col[r] = true;
          }
          F_columns_k.push_back(std::move(f_col));
          F_costs_k.push_back(flip_delta(c));
        }

        const size_t N_k = free_cols_k.size();
        std::vector<LocalImprovingMove> imp_moves_k;
        imp_moves_k.reserve(256);

        auto eval_piv_k = [&](const uint64_t* words) -> double {
          double piv_w = 0.0;
          for (size_t w_idx = 0; w_idx < solved_words_k; ++w_idx) {
            uint64_t w = words[w_idx];
            size_t base_r = w_idx << 6;
            while (w) {
              size_t b = __builtin_ctzll(w);
              piv_w += basis_costs_k[base_r + b];
              w &= w - 1;
            }
          }
          return piv_w;
        };

        std::vector<uint64_t> tmp_w(solved_words_k);
        std::vector<uint64_t> s_i_w(solved_words_k);
        std::vector<uint64_t> s_ij_w(solved_words_k);
        std::vector<double> w1_w(N_k, osd0_weight_k);

        for (size_t idx = 0; idx < N_k; ++idx) {
          for (size_t w = 0; w < solved_words_k; ++w) {
            tmp_w[w] = S_solved_k.u64[w] ^ F_columns_k[idx].u64[w];
          }
          double total_w = base_hard_k + F_costs_k[idx] + eval_piv_k(tmp_w.data());
          w1_w[idx] = total_w;
          if (total_w < osd0_weight_k - 1e-6) {
            imp_moves_k.push_back({total_w, 1, {idx, 0, 0, 0}});
          }
          if (total_w < best_weight_k) {
            best_weight_k = total_w;
            best_free_indices_k = {idx};
          }
        }

        if (osd_weight_ >= 2) {
          for (size_t idx = 0; idx < N_k; ++idx) {
            for (size_t w = 0; w < solved_words_k; ++w) {
              s_i_w[w] = S_solved_k.u64[w] ^ F_columns_k[idx].u64[w];
            }
            double base_i = base_hard_k + F_costs_k[idx];
            double bound_i = std::min(osd0_weight_k, w1_w[idx]);
            for (size_t jdx = idx + 1; jdx < N_k; ++jdx) {
              for (size_t w = 0; w < solved_words_k; ++w) {
                tmp_w[w] = s_i_w[w] ^ F_columns_k[jdx].u64[w];
              }
              double total_w = base_i + F_costs_k[jdx] + eval_piv_k(tmp_w.data());
              if (total_w < std::min(bound_i, w1_w[jdx]) - 1e-6) {
                imp_moves_k.push_back({total_w, 2, {idx, jdx, 0, 0}});
              }
              if (total_w < best_weight_k) {
                best_weight_k = total_w;
                best_free_indices_k = {idx, jdx};
              }
            }
          }

          if (N_k >= 3) {
            std::vector<size_t> w3_cols;
            w3_cols.reserve(40);
            for (size_t idx = 0; idx < N_k && w3_cols.size() < 40; ++idx) {
              if (F_costs_k[idx] < 0.0 ||
                  std::abs(llr_int_to_double(posteriors[V_k[free_cols_k[idx]]])) < 12.0) {
                w3_cols.push_back(idx);
              }
            }
            const size_t N3 = w3_cols.size();
            for (size_t a3 = 0; a3 < N3; ++a3) {
              size_t idx = w3_cols[a3];
              for (size_t w = 0; w < solved_words_k; ++w) {
                s_i_w[w] = S_solved_k.u64[w] ^ F_columns_k[idx].u64[w];
              }
              double base_i = base_hard_k + F_costs_k[idx];
              double bound_i = std::min(osd0_weight_k, w1_w[idx]);
              for (size_t b3 = a3 + 1; b3 < N3; ++b3) {
                size_t jdx = w3_cols[b3];
                for (size_t w = 0; w < solved_words_k; ++w) {
                  s_ij_w[w] = s_i_w[w] ^ F_columns_k[jdx].u64[w];
                }
                double base_ij = base_i + F_costs_k[jdx];
                double w2_ij = base_ij + eval_piv_k(s_ij_w.data());
                double bound_ij = std::min({bound_i, w1_w[jdx], w2_ij});
                for (size_t c3 = b3 + 1; c3 < N3; ++c3) {
                  size_t kdx = w3_cols[c3];
                  for (size_t w = 0; w < solved_words_k; ++w) {
                    tmp_w[w] = s_ij_w[w] ^ F_columns_k[kdx].u64[w];
                  }
                  double total_w = base_ij + F_costs_k[kdx] + eval_piv_k(tmp_w.data());
                  if (total_w < std::min(bound_ij, w1_w[kdx]) - 1e-6) {
                    imp_moves_k.push_back({total_w, 3, {idx, jdx, kdx, 0}});
                  }
                  if (total_w < best_weight_k) {
                    best_weight_k = total_w;
                    best_free_indices_k = {idx, jdx, kdx};
                  }
                }
              }
            }
          }
        }

        if (!imp_moves_k.empty()) {
          std::sort(imp_moves_k.begin(), imp_moves_k.end(),
                    [](const LocalImprovingMove& a, const LocalImprovingMove& b) {
                      return a.weight < b.weight;
                    });
          size_t K = std::min<size_t>(imp_moves_k.size(), 64);
          for (size_t a = 0; a < K; ++a) {
            std::vector<size_t> cur_set(imp_moves_k[a].f_idx,
                                        imp_moves_k[a].f_idx + imp_moves_k[a].count);
            double cur_best_w = imp_moves_k[a].weight;
            for (size_t b = 0; b < K; ++b) {
              if (a == b) continue;
              bool disjoint = true;
              for (uint32_t m = 0; m < imp_moves_k[b].count; ++m) {
                size_t k = imp_moves_k[b].f_idx[m];
                if (std::find(cur_set.begin(), cur_set.end(), k) != cur_set.end()) {
                  disjoint = false;
                  break;
                }
              }
              if (!disjoint) continue;
              std::vector<size_t> u_set = cur_set;
              for (uint32_t m = 0; m < imp_moves_k[b].count; ++m) {
                u_set.push_back(imp_moves_k[b].f_idx[m]);
              }
              for (size_t w = 0; w < solved_words_k; ++w) tmp_w[w] = S_solved_k.u64[w];
              double pert_cost = 0.0;
              for (size_t k : u_set) {
                pert_cost += F_costs_k[k];
                for (size_t w = 0; w < solved_words_k; ++w) tmp_w[w] ^= F_columns_k[k].u64[w];
              }
              double total_w = base_hard_k + pert_cost + eval_piv_k(tmp_w.data());
              if (total_w < cur_best_w - 1e-6) {
                cur_best_w = total_w;
                cur_set = std::move(u_set);
                if (total_w < best_weight_k - 1e-6) {
                  best_weight_k = total_w;
                  best_free_indices_k = cur_set;
                }
              }
            }
          }
        }

        if (N_k > 0) {
          std::vector<uint8_t> in_best_free_k(N_k, 0);
          for (size_t w = 0; w < solved_words_k; ++w) s_i_w[w] = S_solved_k.u64[w];
          double cur_fc = 0.0;
          for (size_t k : best_free_indices_k) {
            in_best_free_k[k] = 1;
            cur_fc += F_costs_k[k];
            for (size_t w = 0; w < solved_words_k; ++w) s_i_w[w] ^= F_columns_k[k].u64[w];
          }
          bool any_ref = false;
          for (size_t pass = 0; pass < 2; ++pass) {
            bool improved = false;
            for (size_t idx = 0; idx < N_k; ++idx) {
              for (size_t w = 0; w < solved_words_k; ++w) {
                tmp_w[w] = s_i_w[w] ^ F_columns_k[idx].u64[w];
              }
              double cand_fc =
                  in_best_free_k[idx] ? (cur_fc - F_costs_k[idx]) : (cur_fc + F_costs_k[idx]);
              double cand_total = base_hard_k + cand_fc + eval_piv_k(tmp_w.data());
              if (cand_total < best_weight_k - 1e-6) {
                best_weight_k = cand_total;
                cur_fc = cand_fc;
                in_best_free_k[idx] ^= 1;
                for (size_t w = 0; w < solved_words_k; ++w) s_i_w[w] = tmp_w[w];
                improved = true;
                any_ref = true;
              }
            }
            if (!improved) break;
          }
          if (any_ref) {
            best_free_indices_k.clear();
            for (size_t idx = 0; idx < N_k; ++idx) {
              if (in_best_free_k[idx]) best_free_indices_k.push_back(idx);
            }
          }
        }
      }

      // On round 0 (1-hop neighborhood), defer suspiciously expensive fixes (or odd single-defect
      // boundary dumps) to round 1 so 2-hop expansion can merge with nearby partner defects or
      // multi-hop chains before committing.
      if (expand_round == 0) {
        const double added_cost = best_weight_k - base_hard_k;
        if ((comp_unsat_count == 1 && added_cost > 9.0) || added_cost > 18.0) {
          profile_.t_solution += seconds_since(t_sol0);
          return false;
        }
      }

      stim::simd_bits<64> S_best_k = S_solved_k;
      for (size_t k : best_free_indices_k) {
        S_best_k ^= F_columns_k[k];
        size_t vc = V_k[free_cols_k[k]];
        e_hard[vc] ^= 1;
        local_corr_total++;
        for (size_t e = graph_.var_edge_offsets[vc]; e < graph_.var_edge_offsets[vc + 1]; ++e) {
          S_res[graph_.var_edges[e]] ^= true;
        }
      }
      for (size_t r = 0; r < num_solved_k; ++r) {
        if (S_best_k[r]) {
          size_t vc = row_to_basis_col_k[r];
          e_hard[vc] ^= 1;
          local_corr_total++;
          for (size_t e = graph_.var_edge_offsets[vc]; e < graph_.var_edge_offsets[vc + 1]; ++e) {
            S_res[graph_.var_edges[e]] ^= true;
          }
        }
      }
      profile_.t_solution += seconds_since(t_sol0);
      return true;
    };

    for (int round = 0; round < 3 && !remaining_unsat.empty(); ++round) {
      const auto t_bfs0 = ProfileClock::now();
      const uint32_t g_loc = next_scratch_gen();
      std::vector<size_t> d_active;
      d_active.reserve(remaining_unsat.size() * 16);
      for (size_t d : remaining_unsat) {
        if (S_res[d] && det_local_stamp_[d] != g_loc) {
          det_local_stamp_[d] = g_loc;
          d_active.push_back(d);
        }
      }
      if (d_active.empty()) {
        remaining_unsat.clear();
        profile_.t_residual += seconds_since(t_bfs0);
        break;
      }

      bool overflow = false;
      size_t hop_start = 0;
      for (int hop = 0; hop <= round && !overflow; ++hop) {
        size_t hop_end = d_active.size();
        for (size_t qi = hop_start; qi < hop_end && !overflow; ++qi) {
          size_t d = d_active[qi];
          for (size_t e = graph_.check_edge_offsets[d]; e < graph_.check_edge_offsets[d + 1]; ++e) {
            size_t v = graph_.check_edges[e];
            if (var_bfs_stamp_[v] == g_loc) continue;
            var_bfs_stamp_[v] = g_loc;
            for (size_t ve = graph_.var_edge_offsets[v]; ve < graph_.var_edge_offsets[v + 1];
                 ++ve) {
              size_t d1 = graph_.var_edges[ve];
              if (det_local_stamp_[d1] != g_loc) {
                det_local_stamp_[d1] = g_loc;
                d_active.push_back(d1);
                if (d_active.size() > max_local_dets) {
                  overflow = true;
                  break;
                }
              }
            }
            if (overflow) break;
          }
        }
        hop_start = hop_end;
      }
      if (overflow) {
        profile_.t_residual += seconds_since(t_bfs0);
        break;
      }

      // Close under connected e_hard == 1 variables so BP false positives can be unflipped,
      // and under BP-active low-LLR variables (post < prior/2) so oscillating trapping sets and
      // weight-3/4 hyperedges touching the cluster stay inside V_k.
      const uint32_t g_eh = next_scratch_gen();
      size_t q_head = 0;
      while (q_head < d_active.size() && !overflow) {
        size_t d = d_active[q_head++];
        for (size_t e = graph_.check_edge_offsets[d]; e < graph_.check_edge_offsets[d + 1]; ++e) {
          size_t v = graph_.check_edges[e];
          if (!e_hard[v] || var_bfs_stamp_[v] == g_eh) continue;
          var_bfs_stamp_[v] = g_eh;
          for (size_t ve = graph_.var_edge_offsets[v]; ve < graph_.var_edge_offsets[v + 1]; ++ve) {
            size_t d2 = graph_.var_edges[ve];
            if (det_local_stamp_[d2] != g_loc) {
              det_local_stamp_[d2] = g_loc;
              d_active.push_back(d2);
              if (d_active.size() > max_local_dets) {
                overflow = true;
                break;
              }
            }
          }
          if (overflow) break;
        }
      }
      if (overflow) {
        profile_.t_residual += seconds_since(t_bfs0);
        break;
      }

      const size_t soft_det_cap = std::min<size_t>(max_local_dets, d_active.size() + 512);
      const uint32_t g_soft = next_scratch_gen();
      size_t sq_head = 0;
      while (sq_head < d_active.size() && d_active.size() < soft_det_cap) {
        size_t d = d_active[sq_head++];
        for (size_t e = graph_.check_edge_offsets[d]; e < graph_.check_edge_offsets[d + 1]; ++e) {
          size_t v = graph_.check_edges[e];
          if (var_bfs_stamp_[v] == g_soft) continue;
          const LLR_INT p_llr = custom_priors ? (*custom_priors)[v] : graph_.priors[v];
          if (posteriors[v] >= (p_llr >> 1)) continue;
          var_bfs_stamp_[v] = g_soft;
          for (size_t ve = graph_.var_edge_offsets[v]; ve < graph_.var_edge_offsets[v + 1]; ++ve) {
            size_t d2 = graph_.var_edges[ve];
            if (det_local_stamp_[d2] != g_loc) {
              det_local_stamp_[d2] = g_loc;
              d_active.push_back(d2);
              if (d_active.size() >= soft_det_cap) break;
            }
          }
          if (d_active.size() >= soft_det_cap) break;
        }
      }

      // Mark interior variables V_int = {v : N(v) != empty and N(v) subset of d_active}.
      for (size_t d : d_active) {
        for (size_t e = graph_.check_edge_offsets[d]; e < graph_.check_edge_offsets[d + 1]; ++e) {
          size_t v = graph_.check_edges[e];
          if (var_seen_stamp_[v] == g_loc) continue;
          var_seen_stamp_[v] = g_loc;
          if (graph_.var_edge_offsets[v] == graph_.var_edge_offsets[v + 1]) continue;
          bool all_in = true;
          for (size_t ve = graph_.var_edge_offsets[v]; ve < graph_.var_edge_offsets[v + 1]; ++ve) {
            if (det_local_stamp_[graph_.var_edges[ve]] != g_loc) {
              all_in = false;
              break;
            }
          }
          if (all_in) var_int_stamp_[v] = g_loc;
        }
      }

      const uint32_t g_comp = next_scratch_gen();
      std::vector<size_t> next_remaining;
      std::vector<size_t> D_k;
      std::vector<size_t> V_k;
      std::vector<size_t> comp_unsat;
      profile_.t_residual += seconds_since(t_bfs0);

      for (size_t d0 : remaining_unsat) {
        if (!S_res[d0] || det_comp_stamp_[d0] == g_comp) continue;
        const auto t_c0 = ProfileClock::now();
        D_k.clear();
        V_k.clear();
        comp_unsat.clear();
        det_comp_stamp_[d0] = g_comp;
        D_k.push_back(d0);
        size_t cq = 0;
        while (cq < D_k.size()) {
          size_t d = D_k[cq++];
          if (S_res[d]) comp_unsat.push_back(d);
          for (size_t e = graph_.check_edge_offsets[d]; e < graph_.check_edge_offsets[d + 1]; ++e) {
            size_t v = graph_.check_edges[e];
            if (var_int_stamp_[v] != g_loc || var_bfs_stamp_[v] == g_comp) continue;
            var_bfs_stamp_[v] = g_comp;
            V_k.push_back(v);
            for (size_t ve = graph_.var_edge_offsets[v]; ve < graph_.var_edge_offsets[v + 1];
                 ++ve) {
              size_t dn = graph_.var_edges[ve];
              if (det_comp_stamp_[dn] != g_comp) {
                det_comp_stamp_[dn] = g_comp;
                D_k.push_back(dn);
              }
            }
          }
        }
        profile_.t_residual += seconds_since(t_c0);

        if (D_k.size() > max_local_dets ||
            !solve_single_cluster(D_k, V_k, round, comp_unsat.size())) {
          for (size_t du : comp_unsat) next_remaining.push_back(du);
        }
      }

      remaining_unsat = std::move(next_remaining);
    }

    if (remaining_unsat.empty()) {
      if (out_corr_size != nullptr) *out_corr_size = local_corr_total;
      if (predicted_errors != nullptr) predicted_errors->clear();
      std::vector<uint8_t> obs_result(num_observables, 0);
      for (size_t c = 0; c < num_errors; ++c) {
        if (e_hard[c]) record_flipped_var(c, obs_result);
      }
      profile_.t_total += seconds_since(t_osd_start);
      return obs_result;
    }

    // Refresh unsat_dets for global fallback on any remaining unsatisfied residual defects.
    t_phase = ProfileClock::now();
    unsat_dets.clear();
    for (size_t w = 0; w < det_words; ++w) {
      uint64_t word = S_res.u64[w];
      while (word != 0) {
        size_t d = (w << 6) + __builtin_ctzll(word);
        if (d < num_detectors) unsat_dets.push_back(d);
        word &= word - 1;
      }
    }
  }

  // Construct the Interior Local Subgraph (D_local, V_interior) around the residual syndrome:
  // 1. D_0 = {d : S_res[d] == 1}
  // 2. D_1 = {d : touched by any v in N(D_0)}
  // 3. Close D_local = D_0 U D_1 under connected e_hard[v] == 1 variables
  // 4. V_interior = {v : N(v) != empty and N(v) subset of D_local}
  std::vector<uint8_t> in_D_local(num_detectors, 0);
  std::vector<uint8_t> in_V_interior(num_errors, 0);
  std::vector<size_t> d_queue;
  for (size_t d : unsat_dets) {
    in_D_local[d] = 1;
    d_queue.push_back(d);
  }

  const bool use_interior_pullin = (osd_weight_ > 0) && (osd_order_ > 0);
  size_t v_interior_size = 0;
  if (use_interior_pullin && !unsat_dets.empty()) {
    for (size_t d0 : unsat_dets) {
      for (size_t e = graph_.check_edge_offsets[d0]; e < graph_.check_edge_offsets[d0 + 1]; ++e) {
        size_t v = graph_.check_edges[e];
        for (size_t ve = graph_.var_edge_offsets[v]; ve < graph_.var_edge_offsets[v + 1]; ++ve) {
          size_t d1 = graph_.var_edges[ve];
          if (!in_D_local[d1]) {
            in_D_local[d1] = 1;
            d_queue.push_back(d1);
          }
        }
      }
    }
    std::vector<uint8_t> eh_visited(num_errors, 0);
    size_t q_head = 0;
    while (q_head < d_queue.size()) {
      size_t d = d_queue[q_head++];
      for (size_t e = graph_.check_edge_offsets[d]; e < graph_.check_edge_offsets[d + 1]; ++e) {
        size_t v = graph_.check_edges[e];
        if (e_hard[v] && !eh_visited[v]) {
          eh_visited[v] = 1;
          for (size_t ve = graph_.var_edge_offsets[v]; ve < graph_.var_edge_offsets[v + 1]; ++ve) {
            size_t d2 = graph_.var_edges[ve];
            if (!in_D_local[d2]) {
              in_D_local[d2] = 1;
              d_queue.push_back(d2);
            }
          }
        }
      }
    }

    std::vector<size_t> cand_vars;
    std::vector<uint8_t> seen_var(num_errors, 0);
    for (size_t d : d_queue) {
      for (size_t e = graph_.check_edge_offsets[d]; e < graph_.check_edge_offsets[d + 1]; ++e) {
        size_t v = graph_.check_edges[e];
        if (!seen_var[v]) {
          seen_var[v] = 1;
          cand_vars.push_back(v);
        }
      }
    }
    for (size_t v : cand_vars) {
      if (graph_.var_edge_offsets[v] == graph_.var_edge_offsets[v + 1]) continue;
      bool all_in = true;
      for (size_t ve = graph_.var_edge_offsets[v]; ve < graph_.var_edge_offsets[v + 1]; ++ve) {
        if (!in_D_local[graph_.var_edges[ve]]) {
          all_in = false;
          break;
        }
      }
      if (all_in) {
        in_V_interior[v] = 1;
        v_interior_size++;
      }
    }
  }
  profile_.t_residual += seconds_since(t_phase);

  const size_t default_trunc_cols =
      (osd_truncation_factor_ > 0.0f)
          ? std::min(num_errors, static_cast<size_t>(num_detectors * osd_truncation_factor_))
          : num_errors;
  const size_t trunc_cols = (osd_col_truncation_ && custom_col_cap > 0)
                                ? std::min(default_trunc_cols, custom_col_cap)
                                : default_trunc_cols;
  const size_t max_osd_cols = osd_col_truncation_ ? trunc_cols : num_errors;
  profile_.sum_max_osd_cols += max_osd_cols;

  t_phase = ProfileClock::now();
  std::vector<size_t> sorted_cols(num_errors);
  std::iota(sorted_cols.begin(), sorted_cols.end(), 0);
  if (osd_partial_sort_ && max_osd_cols < num_errors) {
    std::nth_element(sorted_cols.begin(), sorted_cols.begin() + max_osd_cols, sorted_cols.end(),
                     cmp);
    std::sort(sorted_cols.begin(), sorted_cols.begin() + max_osd_cols, cmp);
  } else {
    std::sort(sorted_cols.begin(), sorted_cols.end(), cmp);
  }

  std::vector<size_t> working_cols;
  working_cols.reserve(max_osd_cols + v_interior_size);
  std::vector<uint8_t> in_working;
  if (use_interior_pullin && trunc_cols < num_errors) {
    in_working.assign(num_errors, 0);
    for (size_t i = 0; i < trunc_cols; ++i) {
      size_t v = sorted_cols[i];
      working_cols.push_back(v);
      in_working[v] = 1;
    }
    std::vector<size_t> extra_int;
    for (size_t v = 0; v < num_errors; ++v) {
      if (in_V_interior[v] && !in_working[v]) {
        extra_int.push_back(v);
        in_working[v] = 1;
      }
    }
    std::sort(extra_int.begin(), extra_int.end(), cmp);
    for (size_t v : extra_int) working_cols.push_back(v);
    if (!osd_col_truncation_) {
      for (size_t i = trunc_cols; i < num_errors; ++i) {
        size_t v = sorted_cols[i];
        if (!in_working[v]) {
          working_cols.push_back(v);
        }
      }
    }
  } else {
    working_cols.assign(sorted_cols.begin(), sorted_cols.begin() + max_osd_cols);
  }
  size_t W = working_cols.size();
  size_t W_active = (use_interior_pullin && trunc_cols < num_errors)
                        ? std::min(W, trunc_cols + v_interior_size)
                        : std::min(W, trunc_cols);
  profile_.t_sort += seconds_since(t_phase);

  // Unpacked byte-vector baseline for ablating bit-packed stim::simd_bits in RREF and OSD-CS.
  if (!osd_bitpack_) {
    t_phase = ProfileClock::now();
    std::vector<uint8_t> unpivoted_mask_b(num_detectors, 1);
    std::vector<uint8_t> S_res_b(num_detectors, 0);
    for (size_t d = 0; d < num_detectors; ++d) {
      if (S_res[d]) S_res_b[d] = 1;
    }
    profile_.t_matrix_build += seconds_since(t_phase);

    t_phase = ProfileClock::now();
    size_t num_solved = 0, cols_processed = 0;
    std::vector<size_t> row_to_basis_col;
    row_to_basis_col.reserve(std::min<size_t>(num_detectors, 512));
    std::vector<size_t> pivot_det;
    pivot_det.reserve(std::min<size_t>(num_detectors, 512));
    std::vector<std::vector<uint8_t>> pivot_elim_vec_b;
    pivot_elim_vec_b.reserve(std::min<size_t>(num_detectors, 512));
    std::vector<int32_t> det_to_piv_row(num_detectors, -1);

    std::vector<uint8_t> col_eliminated(W, 0);
    struct FreeCandidate {
      size_t working_idx;
      std::vector<size_t> piv_rows;
    };
    std::vector<FreeCandidate> free_candidates;
    free_candidates.reserve(max_wide_order + 64);

    std::vector<uint8_t> v_b(num_detectors, 0);
    std::vector<uint8_t> v_orig_b(num_detectors, 0);

    auto is_sat_b = [&]() -> bool {
      const uint8_t* sp = S_res_b.data();
      const uint8_t* up = unpivoted_mask_b.data();
      for (size_t d = 0; d < num_detectors; ++d) {
        if (sp[d] & up[d]) return false;
      }
      return true;
    };

    auto eliminate_col_b = [&](size_t i, bool record_free = true) {
      col_eliminated[i] = 1;
      cols_processed++;
      size_t c = working_cols[i];
      std::fill(v_b.begin(), v_b.end(), 0);
      if (osd_early_exit_) {
        for (size_t e = graph_.var_edge_offsets[c]; e < graph_.var_edge_offsets[c + 1]; ++e) {
          size_t d = graph_.var_edges[e];
          int32_t q = det_to_piv_row[d];
          if (q >= 0) {
            const uint8_t* __restrict piv = pivot_elim_vec_b[q].data();
            uint8_t* __restrict vp = v_b.data();
            for (size_t k = 0; k < num_detectors; ++k) vp[k] ^= piv[k];
          } else {
            v_b[d] ^= 1;
          }
        }
      } else {
        std::fill(v_orig_b.begin(), v_orig_b.end(), 0);
        for (size_t e = graph_.var_edge_offsets[c]; e < graph_.var_edge_offsets[c + 1]; ++e) {
          size_t d = graph_.var_edges[e];
          v_orig_b[d] = 1;
          if (unpivoted_mask_b[d]) v_b[d] = 1;
        }
        for (size_t q = 0; q < num_solved; ++q) {
          if (v_orig_b[pivot_det[q]]) {
            const uint8_t* __restrict piv = pivot_elim_vec_b[q].data();
            uint8_t* __restrict vp = v_b.data();
            for (size_t k = 0; k < num_detectors; ++k) vp[k] ^= piv[k];
          }
        }
      }
      size_t d_piv = SIZE_MAX;
      {
        const uint8_t* vp = v_b.data();
        const uint8_t* up = unpivoted_mask_b.data();
        for (size_t d = 0; d < num_detectors; ++d) {
          if (vp[d] & up[d]) {
            d_piv = d;
            break;
          }
        }
      }
      if (d_piv != SIZE_MAX) {
        const size_t piv_idx = num_solved++;
        unpivoted_mask_b[d_piv] = 0;
        det_to_piv_row[d_piv] = static_cast<int32_t>(piv_idx);
        pivot_det.push_back(d_piv);
        row_to_basis_col.push_back(c);
        v_b[d_piv] = 0;
        if (S_res_b[d_piv]) {
          uint8_t* __restrict sp = S_res_b.data();
          const uint8_t* __restrict vp = v_b.data();
          for (size_t k = 0; k < num_detectors; ++k) sp[k] ^= vp[k];
        }
        for (size_t q = 0; q < piv_idx; ++q) {
          if (pivot_elim_vec_b[q][d_piv]) {
            uint8_t* __restrict pq = pivot_elim_vec_b[q].data();
            const uint8_t* __restrict vp = v_b.data();
            for (size_t k = 0; k < num_detectors; ++k) pq[k] ^= vp[k];
          }
        }
        v_b[d_piv] = 1;
        pivot_elim_vec_b.push_back(v_b);
      } else if (record_free && osd_weight_ > 0) {
        std::vector<size_t> rows;
        for (size_t d = 0; d < num_detectors; ++d) {
          if (v_b[d]) {
            rows.push_back(static_cast<size_t>(det_to_piv_row[d]));
          }
        }
        free_candidates.push_back({i, std::move(rows)});
      }
    };

    size_t active_free_cap = eff_order;
    size_t i_sat = 0;
    for (size_t i = 0; i < W_active && num_solved < num_detectors && !is_sat_b(); ++i) {
      eliminate_col_b(i, true);
      i_sat = i + 1;
    }
    if (num_solved < num_detectors && !is_sat_b() && max_osd_cols < default_trunc_cols) {
      if (in_working.empty()) {
        in_working.assign(num_errors, 0);
        for (size_t v_col : working_cols) in_working[v_col] = 1;
      }
      if (osd_partial_sort_ && default_trunc_cols < num_errors) {
        std::nth_element(sorted_cols.begin() + max_osd_cols,
                         sorted_cols.begin() + default_trunc_cols, sorted_cols.end(), cmp);
      }
      std::sort(sorted_cols.begin() + max_osd_cols, sorted_cols.begin() + default_trunc_cols, cmp);
      for (size_t i = max_osd_cols; i < default_trunc_cols; ++i) {
        size_t v_col = sorted_cols[i];
        if (!in_working[v_col]) {
          working_cols.push_back(v_col);
          in_working[v_col] = 1;
        }
      }
      W = working_cols.size();
      W_active = W;
      col_eliminated.resize(W, 0);
      for (size_t i = i_sat; i < W_active && num_solved < num_detectors && !is_sat_b(); ++i) {
        eliminate_col_b(i, true);
        i_sat = i + 1;
      }
    }
    if (out_i_sat != nullptr) *out_i_sat = i_sat;

    if (osd_weight_ > 0) {
      size_t local_osd0_faults = 0;
      double local_osd0_weight = 0.0;
      for (size_t c = 0; c < num_errors; ++c) {
        if (e_hard[c] && (!use_interior_pullin || in_V_interior[c])) {
          local_osd0_faults++;
          local_osd0_weight += var_cost(c);
        }
      }
      for (size_t r = 0; r < num_solved; ++r) {
        if (S_res_b[pivot_det[r]]) {
          size_t bc = row_to_basis_col[r];
          if (e_hard[bc] && (!use_interior_pullin || in_V_interior[bc])) {
            if (local_osd0_faults > 0) local_osd0_faults--;
            local_osd0_weight -= var_cost(bc);
          } else if (!e_hard[bc]) {
            local_osd0_faults++;
            local_osd0_weight += var_cost(bc);
          }
        }
      }
      if (local_osd0_faults >= 3 || local_osd0_weight >= 15.0) {
        active_free_cap = std::max<size_t>((num_observables > 0) ? 80 : eff_order,
                                           std::min<size_t>(eff_order * 2, 120));
      }
      const size_t elim_free_limit = (active_free_cap > eff_order)
                                         ? std::min<size_t>(active_free_cap * 2, max_wide_order)
                                         : eff_order;

      if (use_interior_pullin) {
        size_t last_int_ehard = i_sat;
        for (size_t i = i_sat; i < W_active; ++i) {
          if (in_V_interior[working_cols[i]] && e_hard[working_cols[i]]) last_int_ehard = i + 1;
        }
        size_t int_free = 0;
        for (size_t i = i_sat; i < W_active; ++i) {
          if (!in_V_interior[working_cols[i]] || col_eliminated[i]) continue;
          if (i >= last_int_ehard && int_free >= elim_free_limit) break;
          size_t prev_fc = free_candidates.size();
          eliminate_col_b(i, true);
          if (free_candidates.size() > prev_fc) int_free++;
        }
      }
      for (size_t i = i_sat; i < W_active; ++i) {
        if (col_eliminated[i]) continue;
        if ((cols_processed - num_solved) >= elim_free_limit) break;
        eliminate_col_b(i, true);
      }
    }
    const size_t num_solved_active = num_solved;
    if (!osd_early_exit_) {
      std::vector<uint8_t> S_res_saved = S_res_b;
      for (size_t i = 0; i < W; ++i) {
        if (!col_eliminated[i]) {
          eliminate_col_b(i, false);
        }
      }
      S_res_b = std::move(S_res_saved);
    }

    profile_.t_elimination += seconds_since(t_phase);
    profile_.sum_pivots_found += num_solved;
    profile_.sum_cols_processed += cols_processed;
    num_solved = num_solved_active;

    t_phase = ProfileClock::now();
    double base_hard_cost = 0.0;
    for (size_t c = 0; c < num_errors; ++c) {
      if (e_hard[c]) base_hard_cost += var_cost(c);
    }

    std::vector<double> basis_costs(num_solved, 0.0);
    for (size_t r = 0; r < num_solved; ++r) {
      basis_costs[r] = flip_delta(row_to_basis_col[r]);
    }

    std::vector<uint8_t> S_solved_b(num_solved, 0);
    double osd0_piv_cost = 0.0;
    for (size_t r = 0; r < num_solved; ++r) {
      if (S_res_b[pivot_det[r]]) {
        S_solved_b[r] = 1;
        osd0_piv_cost += basis_costs[r];
      }
    }
    const double osd0_weight = base_hard_cost + osd0_piv_cost;
    double best_weight = osd0_weight;

    std::vector<size_t> free_cols;
    std::vector<std::vector<uint8_t>> F_columns_b;
    std::vector<double> F_costs;
    std::vector<size_t> best_free_indices;

    if (osd_weight_ > 0 && num_solved > 0 && eff_order > 0) {
      std::vector<uint8_t> active_pivot(num_solved, 0);
      for (size_t r = 0; r < num_solved; ++r) {
        size_t bc = row_to_basis_col[r];
        if (S_solved_b[r] ||
            (basis_costs[r] < 0.0 && (!use_interior_pullin || in_V_interior[bc]))) {
          active_pivot[r] = 1;
        }
      }

      free_cols.reserve(active_free_cap);
      F_columns_b.reserve(active_free_cap);
      F_costs.reserve(active_free_cap);

      for (const auto& fc : free_candidates) {
        size_t i = fc.working_idx;
        size_t c = working_cols[i];
        const bool is_int_ehard = e_hard[c] && (!use_interior_pullin || in_V_interior[c]);
        if (free_cols.size() >= active_free_cap && !is_int_ehard) continue;
        bool touches = is_int_ehard;
        for (size_t r : fc.piv_rows) {
          if (r < num_solved && active_pivot[r]) {
            touches = true;
            break;
          }
        }
        if (!touches) continue;
        free_cols.push_back(i);
        std::vector<uint8_t> f_col(num_solved, 0);
        for (size_t r : fc.piv_rows) {
          if (r < num_solved) f_col[r] = 1;
        }
        F_columns_b.push_back(std::move(f_col));
        F_costs.push_back(flip_delta(c));
      }

      const size_t N = free_cols.size();
      struct ImprovingMove {
        double weight;
        uint32_t count;
        size_t f_idx[4];
      };
      std::vector<ImprovingMove> imp_moves;
      imp_moves.reserve(256);

      auto eval_piv_bytes = [&](const uint8_t* vec) -> double {
        double piv_w = 0.0;
        for (size_t r = 0; r < num_solved; ++r) {
          if (vec[r]) piv_w += basis_costs[r];
        }
        return piv_w;
      };

      std::vector<uint8_t> tmp_b(num_solved);
      std::vector<uint8_t> s_i_b(num_solved);
      std::vector<uint8_t> s_ij_b(num_solved);
      std::vector<double> w1_weight(N, osd0_weight);

      for (size_t idx = 0; idx < N; ++idx) {
        for (size_t r = 0; r < num_solved; ++r) {
          tmp_b[r] = S_solved_b[r] ^ F_columns_b[idx][r];
        }
        double total_w = base_hard_cost + F_costs[idx] + eval_piv_bytes(tmp_b.data());
        w1_weight[idx] = total_w;
        if (total_w < osd0_weight - 1e-6) {
          imp_moves.push_back({total_w, 1, {idx, 0, 0, 0}});
        }
        if (total_w < best_weight) {
          best_weight = total_w;
          best_free_indices = {idx};
        }
      }

      if (osd_weight_ >= 2) {
        for (size_t idx = 0; idx < N; ++idx) {
          for (size_t r = 0; r < num_solved; ++r) {
            s_i_b[r] = S_solved_b[r] ^ F_columns_b[idx][r];
          }
          double base_i = base_hard_cost + F_costs[idx];
          double bound_i = std::min(osd0_weight, w1_weight[idx]);
          for (size_t jdx = idx + 1; jdx < N; ++jdx) {
            for (size_t r = 0; r < num_solved; ++r) {
              tmp_b[r] = s_i_b[r] ^ F_columns_b[jdx][r];
            }
            double total_w = base_i + F_costs[jdx] + eval_piv_bytes(tmp_b.data());
            if (total_w < std::min(bound_i, w1_weight[jdx]) - 1e-6) {
              imp_moves.push_back({total_w, 2, {idx, jdx, 0, 0}});
            }
            if (total_w < best_weight) {
              best_weight = total_w;
              best_free_indices = {idx, jdx};
            }
          }
        }

        if (N >= 3) {
          std::vector<size_t> w3_cols;
          w3_cols.reserve(40);
          for (size_t idx = 0; idx < N && w3_cols.size() < 40; ++idx) {
            if (F_costs[idx] < 0.0 ||
                std::abs(llr_int_to_double(posteriors[working_cols[free_cols[idx]]])) < 12.0) {
              w3_cols.push_back(idx);
            }
          }
          const size_t N3 = w3_cols.size();
          for (size_t a3 = 0; a3 < N3; ++a3) {
            size_t idx = w3_cols[a3];
            for (size_t r = 0; r < num_solved; ++r) {
              s_i_b[r] = S_solved_b[r] ^ F_columns_b[idx][r];
            }
            double base_i = base_hard_cost + F_costs[idx];
            double bound_i = std::min(osd0_weight, w1_weight[idx]);
            for (size_t b3 = a3 + 1; b3 < N3; ++b3) {
              size_t jdx = w3_cols[b3];
              for (size_t r = 0; r < num_solved; ++r) {
                s_ij_b[r] = s_i_b[r] ^ F_columns_b[jdx][r];
              }
              double base_ij = base_i + F_costs[jdx];
              double w2_ij = base_ij + eval_piv_bytes(s_ij_b.data());
              double bound_ij = std::min({bound_i, w1_weight[jdx], w2_ij});
              for (size_t c3 = b3 + 1; c3 < N3; ++c3) {
                size_t kdx = w3_cols[c3];
                for (size_t r = 0; r < num_solved; ++r) {
                  tmp_b[r] = s_ij_b[r] ^ F_columns_b[kdx][r];
                }
                double total_w = base_ij + F_costs[kdx] + eval_piv_bytes(tmp_b.data());
                if (total_w < std::min(bound_ij, w1_weight[kdx]) - 1e-6) {
                  imp_moves.push_back({total_w, 3, {idx, jdx, kdx, 0}});
                }
                if (total_w < best_weight) {
                  best_weight = total_w;
                  best_free_indices = {idx, jdx, kdx};
                }
              }
            }
          }
        }
      }

      if (!imp_moves.empty()) {
        std::sort(
            imp_moves.begin(), imp_moves.end(),
            [](const ImprovingMove& a, const ImprovingMove& b) { return a.weight < b.weight; });
        size_t K = std::min<size_t>(imp_moves.size(), 64);
        for (size_t a = 0; a < K; ++a) {
          std::vector<size_t> cur_set(imp_moves[a].f_idx, imp_moves[a].f_idx + imp_moves[a].count);
          double cur_best_w = imp_moves[a].weight;
          for (size_t b = 0; b < K; ++b) {
            if (a == b) continue;
            bool disjoint = true;
            for (uint32_t m = 0; m < imp_moves[b].count; ++m) {
              size_t k = imp_moves[b].f_idx[m];
              if (std::find(cur_set.begin(), cur_set.end(), k) != cur_set.end()) {
                disjoint = false;
                break;
              }
            }
            if (!disjoint) continue;
            std::vector<size_t> u_set = cur_set;
            for (uint32_t m = 0; m < imp_moves[b].count; ++m) {
              u_set.push_back(imp_moves[b].f_idx[m]);
            }
            for (size_t r = 0; r < num_solved; ++r) tmp_b[r] = S_solved_b[r];
            double pert_cost = 0.0;
            for (size_t k : u_set) {
              pert_cost += F_costs[k];
              for (size_t r = 0; r < num_solved; ++r) tmp_b[r] ^= F_columns_b[k][r];
            }
            double total_w = base_hard_cost + pert_cost + eval_piv_bytes(tmp_b.data());
            if (total_w < cur_best_w - 1e-6) {
              cur_best_w = total_w;
              cur_set = std::move(u_set);
              if (total_w < best_weight - 1e-6) {
                best_weight = total_w;
                best_free_indices = cur_set;
              }
            }
          }
        }
      }

      if (N > 0) {
        std::vector<uint8_t> in_best_free(N, 0);
        for (size_t r = 0; r < num_solved; ++r) s_i_b[r] = S_solved_b[r];
        double cur_free_cost = 0.0;
        for (size_t k : best_free_indices) {
          in_best_free[k] = 1;
          cur_free_cost += F_costs[k];
          for (size_t r = 0; r < num_solved; ++r) s_i_b[r] ^= F_columns_b[k][r];
        }
        bool any_refined = false;
        for (size_t pass = 0; pass < 2; ++pass) {
          bool improved = false;
          for (size_t idx = 0; idx < N; ++idx) {
            for (size_t r = 0; r < num_solved; ++r) {
              tmp_b[r] = s_i_b[r] ^ F_columns_b[idx][r];
            }
            double cand_fc =
                in_best_free[idx] ? (cur_free_cost - F_costs[idx]) : (cur_free_cost + F_costs[idx]);
            double cand_total = base_hard_cost + cand_fc + eval_piv_bytes(tmp_b.data());
            if (cand_total < best_weight - 1e-6) {
              best_weight = cand_total;
              cur_free_cost = cand_fc;
              in_best_free[idx] ^= 1;
              for (size_t r = 0; r < num_solved; ++r) s_i_b[r] = tmp_b[r];
              improved = true;
              any_refined = true;
            }
          }
          if (!improved) break;
        }
        if (any_refined) {
          best_free_indices.clear();
          for (size_t idx = 0; idx < N; ++idx) {
            if (in_best_free[idx]) best_free_indices.push_back(idx);
          }
        }
      }
    }

    std::vector<uint8_t> S_best_b = S_solved_b;
    std::vector<uint8_t> e_corr_best(num_errors, 0);
    size_t corr_size = 0;
    for (size_t k : best_free_indices) {
      for (size_t r = 0; r < num_solved; ++r) S_best_b[r] ^= F_columns_b[k][r];
      e_corr_best[working_cols[free_cols[k]]] = 1;
      corr_size++;
    }
    for (size_t r = 0; r < num_solved; ++r) {
      if (S_best_b[r]) {
        e_corr_best[row_to_basis_col[r]] = 1;
        corr_size++;
      }
    }
    if (out_corr_size != nullptr) *out_corr_size = corr_size + local_corr_total;

    if (predicted_errors != nullptr) predicted_errors->clear();
    std::vector<uint8_t> obs_result(num_observables, 0);
    for (size_t c = 0; c < num_errors; ++c) {
      if (e_hard[c] ^ e_corr_best[c]) record_flipped_var(c, obs_result);
    }
    profile_.t_solution += seconds_since(t_phase);
    profile_.t_total += seconds_since(t_osd_start);
    return obs_result;
  }

  t_phase = ProfileClock::now();
  stim::simd_bits<64> unpivoted_mask(det_bits);
  for (size_t d = 0; d < num_detectors; ++d) unpivoted_mask[d] = true;
  profile_.t_matrix_build += seconds_since(t_phase);

  t_phase = ProfileClock::now();
  size_t num_solved = 0, cols_processed = 0;
  std::vector<size_t> row_to_basis_col;
  row_to_basis_col.reserve(std::min<size_t>(num_detectors, 512));
  std::vector<size_t> pivot_det;
  pivot_det.reserve(std::min<size_t>(num_detectors, 512));
  std::vector<stim::simd_bits<64>> pivot_elim_vec;
  pivot_elim_vec.reserve(std::min<size_t>(num_detectors, 512));
  std::vector<int32_t> det_to_piv_row(num_detectors, -1);

  std::vector<uint8_t> col_eliminated(W, 0);
  struct FreeCandidate {
    size_t working_idx;
    std::vector<size_t> piv_rows;
  };
  std::vector<FreeCandidate> free_candidates;
  free_candidates.reserve(max_wide_order + 64);

  stim::simd_bits<64> v(det_bits);
  stim::simd_bits<64> v_orig(det_bits);

  auto eliminate_col = [&](size_t i, bool record_free = true) {
    col_eliminated[i] = 1;
    cols_processed++;
    size_t c = working_cols[i];
    v.clear();
    if (osd_early_exit_) {
      for (size_t e = graph_.var_edge_offsets[c]; e < graph_.var_edge_offsets[c + 1]; ++e) {
        size_t d = graph_.var_edges[e];
        int32_t q = det_to_piv_row[d];
        if (q >= 0) {
          v ^= pivot_elim_vec[q];
        } else {
          v[d] ^= true;
        }
      }
    } else {
      v_orig.clear();
      for (size_t e = graph_.var_edge_offsets[c]; e < graph_.var_edge_offsets[c + 1]; ++e) {
        size_t d = graph_.var_edges[e];
        v_orig[d] = true;
        if (unpivoted_mask[d]) v[d] = true;
      }
      for (size_t q = 0; q < num_solved; ++q) {
        if (v_orig[pivot_det[q]]) {
          v ^= pivot_elim_vec[q];
        }
      }
    }
    size_t d_piv = SIZE_MAX;
    for (size_t w = 0; w < det_words; ++w) {
      uint64_t m = v.u64[w] & unpivoted_mask.u64[w];
      if (m != 0) {
        d_piv = (w << 6) + __builtin_ctzll(m);
        break;
      }
    }
    if (d_piv != SIZE_MAX) {
      const size_t piv_idx = num_solved++;
      unpivoted_mask[d_piv] = false;
      det_to_piv_row[d_piv] = static_cast<int32_t>(piv_idx);
      pivot_det.push_back(d_piv);
      row_to_basis_col.push_back(c);
      v[d_piv] = false;
      if (S_res[d_piv]) {
        S_res ^= v;
      }
      for (size_t q = 0; q < piv_idx; ++q) {
        if (pivot_elim_vec[q][d_piv]) {
          pivot_elim_vec[q] ^= v;
        }
      }
      v[d_piv] = true;
      pivot_elim_vec.push_back(v);
    } else if (record_free && osd_weight_ > 0) {
      std::vector<size_t> rows;
      for (size_t w = 0; w < det_words; ++w) {
        uint64_t word = v.u64[w];
        while (word != 0) {
          size_t d = (w << 6) + __builtin_ctzll(word);
          rows.push_back(static_cast<size_t>(det_to_piv_row[d]));
          word &= word - 1;
        }
      }
      free_candidates.push_back({i, std::move(rows)});
    }
  };

  size_t active_free_cap = eff_order;
  size_t i_sat = 0;
  for (size_t i = 0; i < W_active && num_solved < num_detectors &&
                     !is_residual_syndrome_satisfied(S_res, unpivoted_mask, det_words);
       ++i) {
    eliminate_col(i, true);
    i_sat = i + 1;
  }
  if (num_solved < num_detectors &&
      !is_residual_syndrome_satisfied(S_res, unpivoted_mask, det_words) &&
      max_osd_cols < default_trunc_cols) {
    if (in_working.empty()) {
      in_working.assign(num_errors, 0);
      for (size_t v_col : working_cols) in_working[v_col] = 1;
    }
    if (osd_partial_sort_ && default_trunc_cols < num_errors) {
      std::nth_element(sorted_cols.begin() + max_osd_cols, sorted_cols.begin() + default_trunc_cols,
                       sorted_cols.end(), cmp);
    }
    std::sort(sorted_cols.begin() + max_osd_cols, sorted_cols.begin() + default_trunc_cols, cmp);
    for (size_t i = max_osd_cols; i < default_trunc_cols; ++i) {
      size_t v_col = sorted_cols[i];
      if (!in_working[v_col]) {
        working_cols.push_back(v_col);
        in_working[v_col] = 1;
      }
    }
    W = working_cols.size();
    W_active = W;
    col_eliminated.resize(W, 0);
    for (size_t i = i_sat; i < W_active && num_solved < num_detectors &&
                           !is_residual_syndrome_satisfied(S_res, unpivoted_mask, det_words);
         ++i) {
      eliminate_col(i, true);
      i_sat = i + 1;
    }
  }
  if (out_i_sat != nullptr) *out_i_sat = i_sat;

  if (osd_weight_ > 0) {
    size_t local_osd0_faults = 0;
    double local_osd0_weight = 0.0;
    for (size_t c = 0; c < num_errors; ++c) {
      if (e_hard[c] && (!use_interior_pullin || in_V_interior[c])) {
        local_osd0_faults++;
        local_osd0_weight += var_cost(c);
      }
    }
    for (size_t r = 0; r < num_solved; ++r) {
      if (S_res[pivot_det[r]]) {
        size_t bc = row_to_basis_col[r];
        if (e_hard[bc] && (!use_interior_pullin || in_V_interior[bc])) {
          if (local_osd0_faults > 0) local_osd0_faults--;
          local_osd0_weight -= var_cost(bc);
        } else if (!e_hard[bc]) {
          local_osd0_faults++;
          local_osd0_weight += var_cost(bc);
        }
      }
    }
    if (local_osd0_faults >= 3 || local_osd0_weight >= 15.0) {
      active_free_cap = std::max<size_t>((num_observables > 0) ? 80 : eff_order,
                                         std::min<size_t>(eff_order * 2, 120));
    }
    const size_t elim_free_limit = (active_free_cap > eff_order)
                                       ? std::min<size_t>(active_free_cap * 2, max_wide_order)
                                       : eff_order;

    if (use_interior_pullin) {
      size_t last_int_ehard = i_sat;
      for (size_t i = i_sat; i < W_active; ++i) {
        if (in_V_interior[working_cols[i]] && e_hard[working_cols[i]]) last_int_ehard = i + 1;
      }
      size_t int_free = 0;
      for (size_t i = i_sat; i < W_active; ++i) {
        if (!in_V_interior[working_cols[i]] || col_eliminated[i]) continue;
        if (i >= last_int_ehard && int_free >= elim_free_limit) break;
        size_t prev_fc = free_candidates.size();
        eliminate_col(i, true);
        if (free_candidates.size() > prev_fc) int_free++;
      }
    }
    for (size_t i = i_sat; i < W_active; ++i) {
      if (col_eliminated[i]) continue;
      if ((cols_processed - num_solved) >= elim_free_limit) break;
      eliminate_col(i, true);
    }
  }
  const size_t num_solved_active = num_solved;
  if (!osd_early_exit_) {
    stim::simd_bits<64> S_res_saved = S_res;
    for (size_t i = 0; i < W; ++i) {
      if (!col_eliminated[i]) {
        eliminate_col(i, false);
      }
    }
    S_res = S_res_saved;
  }

  profile_.t_elimination += seconds_since(t_phase);
  profile_.sum_pivots_found += num_solved;
  profile_.sum_cols_processed += cols_processed;
  num_solved = num_solved_active;

  t_phase = ProfileClock::now();
  double base_hard_cost = 0.0;
  for (size_t c = 0; c < num_errors; ++c) {
    if (e_hard[c]) base_hard_cost += var_cost(c);
  }

  const size_t solved_words = (std::max<size_t>(1, num_solved) + 63) / 64;
  const size_t solved_bits = solved_words * 64;
  std::vector<double> basis_costs(solved_bits, 0.0);
  for (size_t r = 0; r < num_solved; ++r) {
    basis_costs[r] = flip_delta(row_to_basis_col[r]);
  }

  stim::simd_bits<64> S_solved(solved_bits);
  double osd0_piv_cost = 0.0;
  for (size_t r = 0; r < num_solved; ++r) {
    if (S_res[pivot_det[r]]) {
      S_solved[r] = true;
      osd0_piv_cost += basis_costs[r];
    }
  }
  const double osd0_weight = base_hard_cost + osd0_piv_cost;
  double best_weight = osd0_weight;

  std::vector<size_t> free_cols;
  std::vector<stim::simd_bits<64>> F_columns;
  std::vector<double> F_costs;
  std::vector<size_t> best_free_indices;

  if (osd_weight_ > 0 && num_solved > 0 && eff_order > 0) {
    std::vector<uint8_t> active_pivot(num_solved, 0);
    for (size_t r = 0; r < num_solved; ++r) {
      size_t bc = row_to_basis_col[r];
      if (S_solved[r] || (basis_costs[r] < 0.0 && (!use_interior_pullin || in_V_interior[bc]))) {
        active_pivot[r] = 1;
      }
    }

    free_cols.reserve(active_free_cap);
    F_columns.reserve(active_free_cap);
    F_costs.reserve(active_free_cap);

    for (const auto& fc : free_candidates) {
      size_t i = fc.working_idx;
      size_t c = working_cols[i];
      const bool is_int_ehard = e_hard[c] && (!use_interior_pullin || in_V_interior[c]);
      if (free_cols.size() >= active_free_cap && !is_int_ehard) continue;
      bool touches = is_int_ehard;
      for (size_t r : fc.piv_rows) {
        if (r < num_solved && active_pivot[r]) {
          touches = true;
          break;
        }
      }
      if (!touches) continue;
      free_cols.push_back(i);
      stim::simd_bits<64> f_col(solved_bits);
      for (size_t r : fc.piv_rows) {
        if (r < num_solved) f_col[r] = true;
      }
      F_columns.push_back(std::move(f_col));
      F_costs.push_back(flip_delta(c));
    }

    const size_t N = free_cols.size();
    struct ImprovingMove {
      double weight;
      uint32_t count;
      size_t f_idx[4];
    };
    std::vector<ImprovingMove> imp_moves;
    imp_moves.reserve(256);

    auto eval_piv_words = [&](const uint64_t* words) -> double {
      double piv_w = 0.0;
      for (size_t w_idx = 0; w_idx < solved_words; ++w_idx) {
        uint64_t w = words[w_idx];
        size_t base_r = w_idx << 6;
        while (w) {
          size_t b = __builtin_ctzll(w);
          piv_w += basis_costs[base_r + b];
          w &= w - 1;
        }
      }
      return piv_w;
    };

    std::vector<uint64_t> tmp_words(solved_words);
    std::vector<uint64_t> s_i_words(solved_words);
    std::vector<uint64_t> s_ij_words(solved_words);
    std::vector<double> w1_weight(N, osd0_weight);

    for (size_t idx = 0; idx < N; ++idx) {
      for (size_t w = 0; w < solved_words; ++w) {
        tmp_words[w] = S_solved.u64[w] ^ F_columns[idx].u64[w];
      }
      double total_w = base_hard_cost + F_costs[idx] + eval_piv_words(tmp_words.data());
      w1_weight[idx] = total_w;
      if (total_w < osd0_weight - 1e-6) {
        imp_moves.push_back({total_w, 1, {idx, 0, 0, 0}});
      }
      if (total_w < best_weight) {
        best_weight = total_w;
        best_free_indices = {idx};
      }
    }

    if (osd_weight_ >= 2) {
      for (size_t idx = 0; idx < N; ++idx) {
        for (size_t w = 0; w < solved_words; ++w) {
          s_i_words[w] = S_solved.u64[w] ^ F_columns[idx].u64[w];
        }
        double base_i = base_hard_cost + F_costs[idx];
        double bound_i = std::min(osd0_weight, w1_weight[idx]);
        for (size_t jdx = idx + 1; jdx < N; ++jdx) {
          for (size_t w = 0; w < solved_words; ++w) {
            tmp_words[w] = s_i_words[w] ^ F_columns[jdx].u64[w];
          }
          double total_w = base_i + F_costs[jdx] + eval_piv_words(tmp_words.data());
          if (total_w < std::min(bound_i, w1_weight[jdx]) - 1e-6) {
            imp_moves.push_back({total_w, 2, {idx, jdx, 0, 0}});
          }
          if (total_w < best_weight) {
            best_weight = total_w;
            best_free_indices = {idx, jdx};
          }
        }
      }

      if (N >= 3) {
        std::vector<size_t> w3_cols;
        w3_cols.reserve(40);
        for (size_t idx = 0; idx < N && w3_cols.size() < 40; ++idx) {
          if (F_costs[idx] < 0.0 ||
              std::abs(llr_int_to_double(posteriors[working_cols[free_cols[idx]]])) < 12.0) {
            w3_cols.push_back(idx);
          }
        }
        const size_t N3 = w3_cols.size();
        for (size_t a3 = 0; a3 < N3; ++a3) {
          size_t idx = w3_cols[a3];
          for (size_t w = 0; w < solved_words; ++w) {
            s_i_words[w] = S_solved.u64[w] ^ F_columns[idx].u64[w];
          }
          double base_i = base_hard_cost + F_costs[idx];
          double bound_i = std::min(osd0_weight, w1_weight[idx]);
          for (size_t b3 = a3 + 1; b3 < N3; ++b3) {
            size_t jdx = w3_cols[b3];
            for (size_t w = 0; w < solved_words; ++w) {
              s_ij_words[w] = s_i_words[w] ^ F_columns[jdx].u64[w];
            }
            double base_ij = base_i + F_costs[jdx];
            double w2_ij = base_ij + eval_piv_words(s_ij_words.data());
            double bound_ij = std::min({bound_i, w1_weight[jdx], w2_ij});
            for (size_t c3 = b3 + 1; c3 < N3; ++c3) {
              size_t kdx = w3_cols[c3];
              for (size_t w = 0; w < solved_words; ++w) {
                tmp_words[w] = s_ij_words[w] ^ F_columns[kdx].u64[w];
              }
              double total_w = base_ij + F_costs[kdx] + eval_piv_words(tmp_words.data());
              if (total_w < std::min(bound_ij, w1_weight[kdx]) - 1e-6) {
                imp_moves.push_back({total_w, 3, {idx, jdx, kdx, 0}});
              }
              if (total_w < best_weight) {
                best_weight = total_w;
                best_free_indices = {idx, jdx, kdx};
              }
            }
          }
        }
      }
    }

    if (!imp_moves.empty()) {
      std::sort(imp_moves.begin(), imp_moves.end(),
                [](const ImprovingMove& a, const ImprovingMove& b) { return a.weight < b.weight; });
      size_t K = std::min<size_t>(imp_moves.size(), 64);
      for (size_t a = 0; a < K; ++a) {
        std::vector<size_t> cur_set(imp_moves[a].f_idx, imp_moves[a].f_idx + imp_moves[a].count);
        double cur_best_w = imp_moves[a].weight;
        for (size_t b = 0; b < K; ++b) {
          if (a == b) continue;
          bool disjoint = true;
          for (uint32_t m = 0; m < imp_moves[b].count; ++m) {
            size_t k = imp_moves[b].f_idx[m];
            if (std::find(cur_set.begin(), cur_set.end(), k) != cur_set.end()) {
              disjoint = false;
              break;
            }
          }
          if (!disjoint) continue;
          std::vector<size_t> u_set = cur_set;
          for (uint32_t m = 0; m < imp_moves[b].count; ++m) {
            u_set.push_back(imp_moves[b].f_idx[m]);
          }
          for (size_t w = 0; w < solved_words; ++w) tmp_words[w] = S_solved.u64[w];
          double pert_cost = 0.0;
          for (size_t k : u_set) {
            pert_cost += F_costs[k];
            for (size_t w = 0; w < solved_words; ++w) tmp_words[w] ^= F_columns[k].u64[w];
          }
          double total_w = base_hard_cost + pert_cost + eval_piv_words(tmp_words.data());
          if (total_w < cur_best_w - 1e-6) {
            cur_best_w = total_w;
            cur_set = std::move(u_set);
            if (total_w < best_weight - 1e-6) {
              best_weight = total_w;
              best_free_indices = cur_set;
            }
          }
        }
      }
    }

    // 2-Pass Greedy Coordinate-Descent Refinement over all N free columns.
    if (N > 0) {
      std::vector<uint8_t> in_best_free(N, 0);
      for (size_t w = 0; w < solved_words; ++w) s_i_words[w] = S_solved.u64[w];
      double cur_free_cost = 0.0;
      for (size_t k : best_free_indices) {
        in_best_free[k] = 1;
        cur_free_cost += F_costs[k];
        for (size_t w = 0; w < solved_words; ++w) s_i_words[w] ^= F_columns[k].u64[w];
      }
      bool any_refined = false;
      for (size_t pass = 0; pass < 2; ++pass) {
        bool improved = false;
        for (size_t idx = 0; idx < N; ++idx) {
          for (size_t w = 0; w < solved_words; ++w) {
            tmp_words[w] = s_i_words[w] ^ F_columns[idx].u64[w];
          }
          double cand_fc =
              in_best_free[idx] ? (cur_free_cost - F_costs[idx]) : (cur_free_cost + F_costs[idx]);
          double cand_total = base_hard_cost + cand_fc + eval_piv_words(tmp_words.data());
          if (cand_total < best_weight - 1e-6) {
            best_weight = cand_total;
            cur_free_cost = cand_fc;
            in_best_free[idx] ^= 1;
            for (size_t w = 0; w < solved_words; ++w) s_i_words[w] = tmp_words[w];
            improved = true;
            any_refined = true;
          }
        }
        if (!improved) break;
      }
      if (any_refined) {
        best_free_indices.clear();
        for (size_t idx = 0; idx < N; ++idx) {
          if (in_best_free[idx]) best_free_indices.push_back(idx);
        }
      }
    }
  }

  stim::simd_bits<64> S_best = S_solved;
  std::vector<uint8_t> e_corr_best(num_errors, 0);
  size_t corr_size = 0;
  for (size_t k : best_free_indices) {
    S_best ^= F_columns[k];
    e_corr_best[working_cols[free_cols[k]]] = 1;
    corr_size++;
  }
  for (size_t r = 0; r < num_solved; ++r) {
    if (S_best[r]) {
      e_corr_best[row_to_basis_col[r]] = 1;
      corr_size++;
    }
  }
  if (out_corr_size != nullptr) *out_corr_size = corr_size + local_corr_total;

  if (predicted_errors != nullptr) predicted_errors->clear();
  std::vector<uint8_t> obs_result(num_observables, 0);
  for (size_t c = 0; c < num_errors; ++c) {
    if (e_hard[c] ^ e_corr_best[c]) record_flipped_var(c, obs_result);
  }
  profile_.t_solution += seconds_since(t_phase);
  profile_.t_total += seconds_since(t_osd_start);
  return obs_result;
}

}  // namespace bp
