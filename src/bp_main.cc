// Copyright 2025 Google LLC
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

#include <algorithm>
#include <argparse/argparse.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <nlohmann/json.hpp>
#include <thread>
#include <unordered_map>
#include <vector>

#include "bp/multi_pass_bp_decoder.h"
#include "bp/osd_post_processor.h"
#include "bp/tesseract_bp_decoder.h"
#include "common.h"
#include "multi_pass/multi_pass_tesseract_decoder.h"
#include "stim.h"
#include "tesseract.h"
#include "utils.h"

using namespace bp;
using namespace tesseract_decoder;

struct Args {
  std::string circuit_path;
  std::string dem_path;

  size_t sample_num_shots = 0;
  size_t max_errors = SIZE_MAX;
  uint64_t sample_seed = 12345;

  std::string in_fname;
  std::string in_format;
  std::string obs_in_fname;
  std::string obs_in_format;
  bool append_observables = false;
  std::string out_fname;
  std::string out_format;

  size_t max_iter = 20;
  size_t num_threads = 1;
  double normalization_factor = 0.75;
  int osd_order = 10;
  int osd_weight = 2;
  int osd_w2_limit = 60;
  bool fast = false;
  bool use_batched_bp = true;
  bool random_schedule = true;
  double osd_truncation_factor = 1.2;
  bool profile = false;
  bool multipass = true;
  size_t num_passes = 2;
  bool multipass_soft_reweight = true;
  std::string bp_mode_str = "full";
  bool bposd_plus = false;
  int fallback_det_beam = 20;
  double fallback_margin = 1.0;

  // Explicit BP-OSD ablation flags
  bool bp_simd_batch = true;
  bool bp_compaction = false;
  bool bp_merge_duplicates = true;
  bool bp_serial_schedule = true;
  BpReweightMode bp_reweight_mode = BpReweightMode::kSoftLlr;
  bool osd_early_exit = true;
  bool osd_col_truncation = true;
  bool osd_partial_sort = true;
  bool osd_min_syndrome_snapshot = true;
  bool osd_relay_legs = true;
  bool osd_cluster_decompose = false;
  bool osd_cycle_recombine = false;
  bool bposd_plus_large_mono = false;

  std::string stats_out_fname;
  std::string sinter_csv_out;
  bool print_stats = false;

  bool has_observables() const {
    return append_observables || !obs_in_fname.empty() || (sample_num_shots > 0);
  }

  void validate() const {
    if (circuit_path.empty() && dem_path.empty()) {
      throw std::invalid_argument("Must provide at least one of --circuit or --dem");
    }
    int num_data_sources = int(sample_num_shots > 0) + int(!in_fname.empty());
    if (num_data_sources != 1) {
      throw std::invalid_argument("Requires exactly 1 source of shots.");
    }
    if (!in_fname.empty() && in_format.empty()) {
      throw std::invalid_argument("If --in is provided, must also specify --in-format.");
    }
    if (!out_fname.empty() && out_format.empty()) {
      throw std::invalid_argument("If --out is provided, must also specify --out-format.");
    }
    if (num_threads == 0) {
      throw std::invalid_argument("--threads must be at least 1.");
    }
    if (bp_mode_str != "full" && bp_mode_str != "wavefront") {
      throw std::invalid_argument("--bp-mode must be one of: full, wavefront");
    }
  }

  void extract(BPParams& params, stim::DetectorErrorModel& dem,
               std::vector<stim::SparseShot>& shots,
               std::unique_ptr<stim::MeasureRecordWriter>& writer) {
    stim::Circuit circuit;
    if (!circuit_path.empty()) {
      FILE* file = fopen(circuit_path.c_str(), "r");
      if (!file) throw std::invalid_argument("Could not open the file: " + circuit_path);
      circuit = stim::Circuit::from_file(file);
      fclose(file);
    }

    if (!dem_path.empty()) {
      FILE* file = fopen(dem_path.c_str(), "r");
      if (!file) throw std::invalid_argument("Could not open the file: " + dem_path);
      dem = stim::DetectorErrorModel::from_file(file);
      fclose(file);
    } else {
      dem = stim::ErrorAnalyzer::circuit_to_detector_error_model(circuit, false, true, true, 1,
                                                                 false, false);
    }

    params.max_iter = max_iter;
    params.normalization_factor = static_cast<float>(normalization_factor);
    params.random_schedule = random_schedule;
    params.random_seed = sample_seed;
    params.osd_truncation_factor = static_cast<float>(osd_truncation_factor);
    params.osd_order = osd_order;
    params.osd_weight = osd_weight;
    params.use_soft_reweighting =
        (bp_reweight_mode == BpReweightMode::kSoft || bp_reweight_mode == BpReweightMode::kSoftLlr ||
         bp_reweight_mode == BpReweightMode::kSoftLlrPure);
    params.bp_mode = (bp_mode_str == "wavefront" && !random_schedule) ? BpMode::kWavefront
                                                                      : BpMode::kFull;
    params.fallback_margin = fallback_margin;

    params.bp_simd_batch = bp_simd_batch;
    params.bp_compaction = bp_compaction;
    params.bp_merge_duplicates = bp_merge_duplicates;
    params.bp_serial_schedule = bp_serial_schedule;
    params.bp_reweight_mode = bp_reweight_mode;
    params.osd_early_exit = osd_early_exit;
    params.osd_col_truncation = osd_col_truncation;
    params.osd_partial_sort = osd_partial_sort;
    params.osd_min_syndrome_snapshot = osd_min_syndrome_snapshot;
    params.osd_relay_legs = osd_relay_legs;
    params.osd_cluster_decompose = osd_cluster_decompose;
    params.osd_cycle_recombine = osd_cycle_recombine;

    if (sample_num_shots > 0) {
      std::mt19937_64 rng(sample_seed);
      if (!circuit_path.empty()) {
        size_t num_detectors = circuit.count_detectors();
        const auto [dets, obs] =
            stim::sample_batch_detection_events<64>(circuit, sample_num_shots, rng);
        stim::simd_bit_table<64> obs_T = obs.transposed();
        shots.resize(sample_num_shots);
        for (size_t k = 0; k < sample_num_shots; k++) {
          shots[k].obs_mask = obs_T[k];
          for (size_t d = 0; d < num_detectors; d++) {
            if (dets[d][k]) shots[k].hits.push_back(d);
          }
        }
      } else {
        stim::DetectorErrorModel flat = dem.flattened();
        size_t num_detectors = flat.count_detectors();
        size_t num_obs = flat.count_observables();
        stim::simd_bit_table<64> dets(num_detectors, sample_num_shots);
        stim::simd_bit_table<64> obs_T(sample_num_shots, std::max<size_t>(1, num_obs));
        std::vector<uint32_t> det_targets;
        std::vector<uint32_t> obs_targets;
        for (const auto& inst : flat.instructions) {
          if (inst.type != stim::DemInstructionType::DEM_ERROR) continue;
          double p = inst.arg_data.empty() ? 0.0 : inst.arg_data[0];
          if (p <= 0.0) continue;
          det_targets.clear();
          obs_targets.clear();
          for (const auto& t : inst.target_data) {
            if (t.is_relative_detector_id()) det_targets.push_back(t.val());
            else if (t.is_observable_id()) obs_targets.push_back(t.val());
          }
          std::geometric_distribution<size_t> geom(p);
          size_t k = geom(rng);
          while (k < sample_num_shots) {
            for (uint32_t d : det_targets) dets[d][k] ^= 1;
            for (uint32_t o : obs_targets) obs_T[k][o] ^= 1;
            k += 1 + geom(rng);
          }
        }
        shots.resize(sample_num_shots);
        for (size_t k = 0; k < sample_num_shots; k++) {
          shots[k].obs_mask = obs_T[k];
          for (size_t d = 0; d < num_detectors; d++) {
            if (dets[d][k]) shots[k].hits.push_back(d);
          }
        }
      }
    }

    if (!in_fname.empty()) {
      FILE* shots_file = fopen(in_fname.c_str(), "r");
      if (!shots_file) throw std::invalid_argument("Could not open the file: " + in_fname);
      stim::FileFormatData shots_in_format = stim::format_name_to_enum_map().at(in_format);
      auto reader = stim::MeasureRecordReader<stim::MAX_BITWORD_WIDTH>::make(
          shots_file, shots_in_format.id, 0, dem.count_detectors(),
          append_observables * dem.count_observables());

      stim::SparseShot sparse_shot;
      while (reader->start_and_read_entire_record(sparse_shot)) {
        shots.push_back(sparse_shot);
        sparse_shot.clear();
      }
      fclose(shots_file);
    }

    if (!obs_in_fname.empty()) {
      FILE* obs_file = fopen(obs_in_fname.c_str(), "r");
      if (!obs_file) throw std::invalid_argument("Could not open the file: " + obs_in_fname);
      stim::FileFormatData shots_obs_in_format = stim::format_name_to_enum_map().at(obs_in_format);
      auto obs_reader = stim::MeasureRecordReader<stim::MAX_BITWORD_WIDTH>::make(
          obs_file, shots_obs_in_format.id, 0, 0, dem.count_observables());
      stim::SparseShot sparse_shot;
      size_t num_obs_shots = 0;
      while (obs_reader->start_and_read_entire_record(sparse_shot)) {
        shots[num_obs_shots++].obs_mask = sparse_shot.obs_mask;
        sparse_shot.clear();
      }
      fclose(obs_file);
    }

    if (!out_fname.empty()) {
      stim::FileFormatData predictions_out_format = stim::format_name_to_enum_map().at(out_format);
      FILE* predictions_file = (out_fname == "-") ? stdout : fopen(out_fname.c_str(), "w");
      writer = stim::MeasureRecordWriter::make(predictions_file, predictions_out_format.id);
      writer->begin_result_type('L');
    }
  }
};

namespace {

struct MonoVarLookup {
  std::map<std::vector<uint32_t>, size_t> dets_to_var;
  std::vector<std::vector<uint32_t>> var_dets;
  std::vector<std::vector<int>> var_obs;
};

MonoVarLookup build_mono_var_lookup(const TesseractBpDecoder& mono_dec) {
  MonoVarLookup lut;
  const auto& g = mono_dec.graph();
  lut.var_dets.resize(g.num_vars);
  lut.var_obs.resize(g.num_vars);
  for (size_t v = 0; v < g.num_vars; ++v) {
    auto& vd = lut.var_dets[v];
    vd.reserve(g.var_edge_offsets[v + 1] - g.var_edge_offsets[v]);
    for (size_t e = g.var_edge_offsets[v]; e < g.var_edge_offsets[v + 1]; ++e) {
      vd.push_back(static_cast<uint32_t>(g.var_edges[e]));
    }
    std::sort(vd.begin(), vd.end());
    lut.dets_to_var.emplace(vd, v);

    auto vo = mono_dec.variable_observables(v);
    std::sort(vo.begin(), vo.end());
    lut.var_obs[v] = std::move(vo);
  }
  return lut;
}

std::vector<int> xor_sorted_ints(const std::vector<int>& a, const std::vector<int>& b) {
  std::vector<int> out;
  out.reserve(a.size() + b.size());
  size_t i = 0, j = 0;
  while (i < a.size() && j < b.size()) {
    if (a[i] < b[j]) {
      out.push_back(a[i++]);
    } else if (b[j] < a[i]) {
      out.push_back(b[j++]);
    } else {
      ++i;
      ++j;
    }
  }
  while (i < a.size()) out.push_back(a[i++]);
  while (j < b.size()) out.push_back(b[j++]);
  return out;
}

// Lifts a shattered multi-pass error list into the unsplit monolithic Tanner graph,
// greedily pairing complementary X/Z halves into cheaper coupled Y-error variables when
// syndrome and observables match, and strictly verifying both syndrome and observables.
bool map_global_errs_to_mono_vars(const TesseractBpDecoder& mono_dec, const MonoVarLookup& lut,
                                  const std::vector<GlobalPredictedError>& errs,
                                  const std::vector<uint64_t>& shot_hits,
                                  const std::vector<uint8_t>& expected_obs,
                                  std::vector<size_t>& out_vars) {
  out_vars.clear();
  const auto& g = mono_dec.graph();
  const size_t n = errs.size();

  std::vector<size_t> single_var(n, SIZE_MAX);
  std::unordered_map<uint32_t, std::vector<size_t>> det_to_e;
  det_to_e.reserve(n * 3);
  for (size_t i = 0; i < n; ++i) {
    if (errs[i].detectors.empty()) continue;
    auto it = lut.dets_to_var.find(errs[i].detectors);
    if (it != lut.dets_to_var.end()) {
      single_var[i] = it->second;
    }
    det_to_e[errs[i].detectors[0]].push_back(i);
  }

  struct MergeCand {
    double gain;
    size_t i;
    size_t j;
    size_t y_var;
  };
  std::vector<MergeCand> cands;
  std::vector<uint32_t> rem;
  for (size_t i = 0; i < n; ++i) {
    const auto& di = errs[i].detectors;
    if (di.empty()) continue;
    const uint32_t d0 = di[0];
    if (d0 >= g.num_checks) return false;
    for (size_t ce = g.check_edge_offsets[d0]; ce < g.check_edge_offsets[d0 + 1]; ++ce) {
      const size_t y = g.check_edges[ce];
      const auto& yd = lut.var_dets[y];
      if (yd.size() <= di.size()) continue;
      // Check if di is a strict subset of yd and extract rem = yd \ di.
      rem.clear();
      size_t p = 0, q = 0;
      bool is_subset = true;
      while (p < di.size() && q < yd.size()) {
        if (yd[q] < di[p]) {
          rem.push_back(yd[q++]);
        } else if (yd[q] == di[p]) {
          ++p;
          ++q;
        } else {
          is_subset = false;
          break;
        }
      }
      if (!is_subset || p != di.size()) continue;
      while (q < yd.size()) rem.push_back(yd[q++]);
      if (rem.empty()) continue;

      auto dit = det_to_e.find(rem[0]);
      if (dit == det_to_e.end()) continue;
      for (size_t j : dit->second) {
        if (j <= i) continue;
        if (errs[j].detectors != rem) continue;
        if (xor_sorted_ints(errs[i].observables, errs[j].observables) != lut.var_obs[y]) continue;
        double gain = (single_var[i] == SIZE_MAX || single_var[j] == SIZE_MAX)
                          ? 1e9
                          : (static_cast<double>(g.priors[single_var[i]]) +
                             static_cast<double>(g.priors[single_var[j]]) -
                             static_cast<double>(g.priors[y]));
        if (gain > 0.0) {
          cands.push_back({gain, i, j, y});
        }
      }
    }
  }

  std::sort(cands.begin(), cands.end(),
            [](const MergeCand& a, const MergeCand& b) { return a.gain > b.gain; });
  std::vector<uint8_t> used(n, 0);
  out_vars.reserve(n);
  for (const auto& c : cands) {
    if (used[c.i] || used[c.j]) continue;
    used[c.i] = 1;
    used[c.j] = 1;
    out_vars.push_back(c.y_var);
  }
  for (size_t i = 0; i < n; ++i) {
    if (used[i] || errs[i].detectors.empty()) continue;
    if (single_var[i] == SIZE_MAX) return false;
    out_vars.push_back(single_var[i]);
  }

  std::sort(out_vars.begin(), out_vars.end());
  size_t vw = 0;
  for (size_t r = 0; r < out_vars.size();) {
    size_t r2 = r + 1;
    while (r2 < out_vars.size() && out_vars[r2] == out_vars[r]) ++r2;
    if ((r2 - r) & 1) out_vars[vw++] = out_vars[r];
    r = r2;
  }
  out_vars.resize(vw);

  // Verify exact syndrome parity against shot_hits.
  std::vector<uint32_t> syn_dets;
  syn_dets.reserve(out_vars.size() * 4);
  for (size_t v : out_vars) {
    for (uint32_t d : lut.var_dets[v]) syn_dets.push_back(d);
  }
  std::sort(syn_dets.begin(), syn_dets.end());
  size_t sw = 0;
  for (size_t r = 0; r < syn_dets.size();) {
    size_t r2 = r + 1;
    while (r2 < syn_dets.size() && syn_dets[r2] == syn_dets[r]) ++r2;
    if ((r2 - r) & 1) syn_dets[sw++] = syn_dets[r];
    r = r2;
  }
  syn_dets.resize(sw);

  std::vector<uint32_t> sorted_hits;
  sorted_hits.reserve(shot_hits.size());
  for (uint64_t h : shot_hits) sorted_hits.push_back(static_cast<uint32_t>(h));
  std::sort(sorted_hits.begin(), sorted_hits.end());
  if (syn_dets != sorted_hits) return false;

  if (mono_dec.observables_from_errors(out_vars) != expected_obs) return false;
  return true;
}

}  // namespace

int main(int argc, char* argv[]) {
  std::cout.precision(16);
  argparse::ArgumentParser program("bp");
  Args args;
  program.add_argument("--circuit").help("Stim circuit file path").store_into(args.circuit_path);
  program.add_argument("--dem").help("Stim dem file path").store_into(args.dem_path);
  program.add_argument("--sample-num-shots")
      .help("Number of shots to sample")
      .store_into(args.sample_num_shots);
  program.add_argument("--max-errors").help("Maximum errors to sample").store_into(args.max_errors);
  program.add_argument("--sample-seed")
      .default_value(static_cast<uint64_t>(12345))
      .store_into(args.sample_seed);

  program.add_argument("--in").help("File to read detection events from").store_into(args.in_fname);
  program.add_argument("--in-format").help("Format of input file").store_into(args.in_format);
  program.add_argument("--obs_in")
      .help("File to read observable flips from")
      .store_into(args.obs_in_fname);
  program.add_argument("--obs-in-format")
      .help("Format of obs input file")
      .store_into(args.obs_in_format);
  program.add_argument("--out").help("File to write predictions to").store_into(args.out_fname);
  program.add_argument("--out-format").help("Format of output file").store_into(args.out_format);

  program.add_argument("--max-iter").default_value(size_t(20)).store_into(args.max_iter);
  program.add_argument("--normalization-factor")
      .default_value(0.75)
      .store_into(args.normalization_factor);
  program.add_argument("--osd-order").default_value(10).store_into(args.osd_order);
  program.add_argument("--osd-weight").default_value(2).store_into(args.osd_weight);
  program.add_argument("--osd-w2-limit").default_value(60).store_into(args.osd_w2_limit);
  program.add_argument("--osd-truncation-factor")
      .help(
          "Multiplier defining the maximum number of free columns for the dense OSD Gaussian "
          "elimination matrix (e.g. 1.2 bounds to 1.2x the number of defect detectors). Use 0.0 to "
          "disable truncation.")
      .default_value(1.2)
      .store_into(args.osd_truncation_factor);
  program.add_argument("--disable-osd-early-exit")
      .help("Disable residual syndrome early stopping in OSD elimination")
      .flag()
      .action([&args](const std::string&) { args.osd_early_exit = false; });
  program.add_argument("--fast")
      .help("Use fast BP-OSD preset (max_iter=10, osd_order=10, osd_weight=0, batched)")
      .flag()
      .store_into(args.fast);
  program.add_argument("--profile")
      .help("Print decode and per-phase OSD timing breakdowns")
      .flag()
      .store_into(args.profile);
  program.add_argument("--batched")
      .help("Use SIMD batching across shots (enabled by default)")
      .flag()
      .action([&args](const std::string&) { args.bp_simd_batch = true; });
  program.add_argument("--bp-simd-batch")
      .help("Enable 16-lane AVX2 SIMD batching across shots in BP (default: enabled)")
      .flag()
      .action([&args](const std::string&) { args.bp_simd_batch = true; });
  program.add_argument("--no-bp-simd-batch")
      .help("Disable 16-lane SIMD batching in BP (force scalar single-shot batch size 1)")
      .flag()
      .action([&args](const std::string&) { args.bp_simd_batch = false; });
  program.add_argument("--bp-compaction")
      .help("Enable 2-stage screening and unconverged survivor compaction in BP (default: disabled)")
      .flag()
      .action([&args](const std::string&) { args.bp_compaction = true; });
  program.add_argument("--no-bp-compaction")
      .help("Disable 2-stage survivor compaction in BP (run all max_iter on uncompacted batch)")
      .flag()
      .action([&args](const std::string&) { args.bp_compaction = false; });
  program.add_argument("--multipass")
      .help("Enable Multi-Pass Shattered BP decoding (default: enabled)")
      .flag()
      .action([&args](const std::string&) { args.multipass = true; });
  program.add_argument("--no-multipass")
      .help("Disable Multi-Pass Shattered BP decoding (use monolithic Tanner graph)")
      .flag()
      .action([&args](const std::string&) { args.multipass = false; });
  program.add_argument("--bp-merge-duplicates")
      .help("Merge DEM error mechanisms with identical detector symptoms (default: enabled)")
      .flag()
      .action([&args](const std::string&) { args.bp_merge_duplicates = true; });
  program.add_argument("--no-bp-merge-duplicates")
      .help("Disable merging of duplicate-symptom DEM columns")
      .flag()
      .action([&args](const std::string&) { args.bp_merge_duplicates = false; });
  program.add_argument("--bp-serial")
      .help("Use layered serial check updates in BP (default: enabled)")
      .flag()
      .action([&args](const std::string&) { args.bp_serial_schedule = true; });
  program.add_argument("--no-bp-serial")
      .help("Use parallel flooding check updates in BP instead of layered serial updates")
      .flag()
      .action([&args](const std::string&) { args.bp_serial_schedule = false; });
  program.add_argument("--bp-schedule")
      .help("BP message-passing schedule: serial or flooding (default: serial)")
      .action([&args](const std::string& val) {
        if (val == "serial") {
          args.bp_serial_schedule = true;
        } else if (val == "flooding" || val == "parallel") {
          args.bp_serial_schedule = false;
        } else {
          throw std::invalid_argument("--bp-schedule must be 'serial' or 'flooding'");
        }
      });
  program.add_argument("--bp-random-order")
      .help("Enable per-iteration randomized check permutation in BP (default: enabled)")
      .flag()
      .action([&args](const std::string&) { args.random_schedule = true; });
  program.add_argument("--no-bp-random-order")
      .help("Disable per-iteration randomized check permutation (use fixed order 0..M-1)")
      .flag()
      .action([&args](const std::string&) { args.random_schedule = false; });
  program.add_argument("--random-schedule")
      .help("Use randomized check node permutation in serial BP to prevent trapping sets (default: enabled)")
      .flag()
      .action([&args](const std::string&) { args.random_schedule = true; });
  program.add_argument("--no-random-schedule")
      .help("Disable randomized check node permutation in serial BP (alias for --no-bp-random-order)")
      .flag()
      .action([&args](const std::string&) { args.random_schedule = false; });
  program.add_argument("--num-passes")
      .help("Number of passes in Multi-Pass BP (default: 2)")
      .default_value(size_t(2))
      .store_into(args.num_passes);
  program.add_argument("--bp-reweight")
      .help(
          "Cross-pass LLR reweighting mode: soft_llr (hybrid OSD+BP LLR, default), "
          "soft_llr_pure (pure BP LLR, no OSD), soft (75/25 blend), hard (100%), or none")
      .action([&args](const std::string& val) {
        if (val == "soft") {
          args.bp_reweight_mode = BpReweightMode::kSoft;
          args.multipass_soft_reweight = true;
        } else if (val == "soft_llr") {
          args.bp_reweight_mode = BpReweightMode::kSoftLlr;
          args.multipass_soft_reweight = true;
        } else if (val == "soft_llr_pure") {
          args.bp_reweight_mode = BpReweightMode::kSoftLlrPure;
          args.multipass_soft_reweight = true;
        } else if (val == "hard") {
          args.bp_reweight_mode = BpReweightMode::kHard;
          args.multipass_soft_reweight = false;
        } else if (val == "none") {
          args.bp_reweight_mode = BpReweightMode::kNone;
          args.multipass_soft_reweight = false;
        } else {
          throw std::invalid_argument(
              "--bp-reweight must be 'soft', 'soft_llr', 'soft_llr_pure', 'hard', or 'none'");
        }
      });
  program.add_argument("--bp-soft-reweight")
      .help("Enable soft (75% conditional / 25% prior) cross-pass LLR reweighting (default: enabled)")
      .flag()
      .action([&args](const std::string&) {
        args.bp_reweight_mode = BpReweightMode::kSoft;
        args.multipass_soft_reweight = true;
      });
  program.add_argument("--no-bp-soft-reweight")
      .help("Disable soft cross-pass LLR reweighting (use hard replacement)")
      .flag()
      .action([&args](const std::string&) {
        args.bp_reweight_mode = BpReweightMode::kHard;
        args.multipass_soft_reweight = false;
      });
  program.add_argument("--multipass-soft-reweight")
      .help("Use soft LLR reweighting across passes (enabled by default)")
      .flag()
      .action([&args](const std::string&) {
        args.bp_reweight_mode = BpReweightMode::kSoft;
        args.multipass_soft_reweight = true;
      });
  program.add_argument("--disable-multipass-soft-reweight")
      .help("Disable soft LLR reweighting across passes")
      .flag()
      .action([&args](const std::string&) {
        args.bp_reweight_mode = BpReweightMode::kHard;
        args.multipass_soft_reweight = false;
      });
  program.add_argument("--osd-early-exit")
      .help("Enable residual-syndrome early exit during OSD Gauss-Jordan RREF (default: enabled)")
      .flag()
      .action([&args](const std::string&) { args.osd_early_exit = true; });
  program.add_argument("--no-osd-early-exit")
      .help("Disable residual-syndrome early exit in OSD RREF (reduce all rank(H) pivots)")
      .flag()
      .action([&args](const std::string&) { args.osd_early_exit = false; });
  program.add_argument("--osd-col-truncation")
      .help("Enable K=1.2*M column truncation in OSD matrix construction/RREF (default: enabled)")
      .flag()
      .action([&args](const std::string&) { args.osd_col_truncation = true; });
  program.add_argument("--no-osd-col-truncation")
      .help("Disable K=1.2*M column truncation in OSD (reduce across all N columns)")
      .flag()
      .action([&args](const std::string&) { args.osd_col_truncation = false; });
  program.add_argument("--osd-partial-sort")
      .help("Use O(N + K log K) std::nth_element partial sort in OSD (default: enabled)")
      .flag()
      .action([&args](const std::string&) { args.osd_partial_sort = true; });
  program.add_argument("--no-osd-partial-sort")
      .help("Disable partial sort in OSD (use full std::sort over all N variables)")
      .flag()
      .action([&args](const std::string&) { args.osd_partial_sort = false; });
  program.add_argument("--osd-min-syndrome")
      .help("Seed OSD from the minimum-syndrome BP snapshot L^(t*) (default: enabled)")
      .flag()
      .action([&args](const std::string&) { args.osd_min_syndrome_snapshot = true; });
  program.add_argument("--no-osd-min-syndrome")
      .help("Seed OSD only from the final BP iteration L^(T) instead of L^(t*)")
      .flag()
      .action([&args](const std::string&) { args.osd_min_syndrome_snapshot = false; });
  program.add_argument("--osd-relay")
      .help("Enable 2 damped BP relay legs (R1, R2) on unconverged shots (default: enabled)")
      .flag()
      .action([&args](const std::string&) { args.osd_relay_legs = true; });
  program.add_argument("--no-osd-relay")
      .help("Disable damped BP relay legs (R1, R2)")
      .flag()
      .action([&args](const std::string&) { args.osd_relay_legs = false; });
  program.add_argument("--osd-cluster-decompose")
      .help("Enable cluster-decomposed local residual OSD for large DEMs (>1024 checks, default: disabled)")
      .flag()
      .action([&args](const std::string&) { args.osd_cluster_decompose = true; });
  program.add_argument("--no-osd-cluster-decompose")
      .help("Disable cluster-decomposed local residual OSD")
      .flag()
      .action([&args](const std::string&) { args.osd_cluster_decompose = false; });
  program.add_argument("--osd-cycle-recombine")
      .help("Enable exact cycle-component recombination across OSD candidates (default: disabled)")
      .flag()
      .action([&args](const std::string&) { args.osd_cycle_recombine = true; });
  program.add_argument("--no-osd-cycle-recombine")
      .help("Disable cycle-component recombination across OSD candidates")
      .flag()
      .action([&args](const std::string&) { args.osd_cycle_recombine = false; });
  program.add_argument("--bposd-plus-large-mono")
      .help("Enable BPOSDPlus Stage-2/3 coupled monolithic cluster OSD on >4 MiB DEMs (default: disabled)")
      .flag()
      .action([&args](const std::string&) { args.bposd_plus_large_mono = true; });
  program.add_argument("--no-bposd-plus-large-mono")
      .help("Disable BPOSDPlus Stage-2/3 coupled monolithic cluster OSD on >4 MiB DEMs")
      .flag()
      .action([&args](const std::string&) { args.bposd_plus_large_mono = false; });
  program.add_argument("--bp-mode")
      .help("BP execution mode: full or wavefront (default: full)")
      .default_value(std::string("full"))
      .store_into(args.bp_mode_str);
  program.add_argument("--bposd-plus")
      .help("Enable BPOSDPlus confidence-gated fallback to Tesseract")
      .flag()
      .store_into(args.bposd_plus);
  program.add_argument("--fallback-det-beam")
      .help("Beam size for Tesseract (default: 20)")
      .default_value(20)
      .store_into(args.fallback_det_beam);
  program.add_argument("--fallback-margin")
      .help("Margin threshold delta_w (default: 1.0)")
      .default_value(1.0)
      .store_into(args.fallback_margin);
  program.add_argument("--threads")
      .default_value(size_t(
          std::thread::hardware_concurrency() == 0 ? 1 : std::thread::hardware_concurrency()))
      .store_into(args.num_threads);

  program.add_argument("--stats-out")
      .help("JSON stats output file")
      .store_into(args.stats_out_fname);
  program.add_argument("--sinter-csv-out")
      .help("Sinter CSV stats output line")
      .store_into(args.sinter_csv_out);
  program.add_argument("--print-stats").flag().store_into(args.print_stats);

  std::vector<std::string> normalized_args;
  normalized_args.reserve(argc);
  for (int i = 0; i < argc; ++i) {
    std::string a(argv[i]);
    if (a.rfind("--", 0) == 0) {
      auto eq_pos = a.find('=');
      if (eq_pos != std::string::npos) {
        normalized_args.push_back(a.substr(0, eq_pos));
        normalized_args.push_back(a.substr(eq_pos + 1));
        continue;
      }
    }
    normalized_args.push_back(std::move(a));
  }

  try {
    program.parse_args(normalized_args);
  } catch (const std::exception& err) {
    std::cerr << err.what() << std::endl;
    std::cerr << program;
    return EXIT_FAILURE;
  }
  if (args.fast) {
    if (!program.is_used("--max-iter")) args.max_iter = 10;
    if (!program.is_used("--osd-order")) args.osd_order = 10;
    if (!program.is_used("--osd-weight")) args.osd_weight = 0;
    args.use_batched_bp = true;
  }
  args.validate();

  BPParams params;
  stim::DetectorErrorModel dem;
  std::vector<stim::SparseShot> shots;
  std::unique_ptr<stim::MeasureRecordWriter> writer;
  args.extract(params, dem, shots, writer);

  std::vector<std::unique_ptr<TesseractBpDecoder>> decoders(args.num_threads);
  std::vector<std::unique_ptr<MultiPassBpDecoder>> mp_decoders(args.num_threads);
  std::vector<std::shared_ptr<OsdPostProcessor>> pps(args.num_threads);
  std::vector<std::unique_ptr<TesseractDecoder>> fallback_decoders(args.num_threads);

  MultiPassBpConfig mp_config{params, args.num_passes, {}, args.multipass_soft_reweight};

  const size_t total_shots = shots.size();
  const size_t num_observables = dem.count_observables();
  const bool has_obs = args.has_observables();
  std::atomic<size_t> num_errors(0);
  std::atomic<size_t> num_discards(0);
  std::atomic<double> total_time_seconds(0);
  std::atomic<size_t> processed_shots(0);
  std::atomic<size_t> num_stage2_triggered(0);
  std::atomic<size_t> num_fallback_triggered(0);
  std::atomic<size_t> num_fallback_substituted(0);
  // Stage-2 trigger counts indexed by the low-confidence reason code (1..5)
  // emitted by MultiPassBpDecoder. Reason 5 is the only one raised on shots
  // where both BP passes converged without OSD (lc0 == 0 && lc1 == 0).
  std::array<size_t, 6> num_stage2_by_reason{};
  double stage1_time_seconds = 0.0;
  double stage2_time_seconds = 0.0;
  double stage3_time_seconds = 0.0;

  const auto start_global_time = std::chrono::high_resolution_clock::now();
  const size_t target_batches = std::max<size_t>(1, args.num_threads * 4);
  const size_t dynamic_chunk =
      ((total_shots + target_batches - 1) / target_batches + 15) & ~size_t(15);
  const size_t batch_size =
      args.use_batched_bp ? std::clamp<size_t>(dynamic_chunk, 16, 256) : 1;
  const size_t num_batches = (total_shots + batch_size - 1) / batch_size;
  const size_t print_stride = args.use_batched_bp ? 1024 : 100;
  std::vector<std::vector<std::vector<uint8_t>>> all_predictions(num_batches);
  std::vector<std::vector<uint8_t>> all_low_conf(num_batches);
  std::vector<std::vector<double>> all_pred_costs(num_batches);
  std::vector<std::vector<MultiPassShotState>> all_shot_states(num_batches);
  std::vector<double> batch_time_seconds(num_batches);
  const bool deferred_bposd_plus = (args.multipass && args.bposd_plus);
  // Hardware cache bound for dense unsplit-DEM RREF bitmatrix (~4 MB per worker).
  // Smaller DEMs use direct monolithic Stage 2 and global monolithic A* Stage 3.
  const size_t raw_num_dets = dem.count_detectors();
  const size_t det_words = (raw_num_dets + 63) / 64;
  const size_t mono_rref_bytes = raw_num_dets * det_words * sizeof(uint64_t);
  constexpr size_t kMaxMonoRrefBytes = 4ULL * 1024 * 1024;
  const bool allow_mono = (mono_rref_bytes <= kMaxMonoRrefBytes);
  // Large DEMs with cluster-decomposed local OSD enabled avoid dense M x M RREF,
  // so Stage 2/3 can run coupled monolithic BP-OSD with exact cycle recombination.
  const bool use_large_cluster_mono =
      args.bposd_plus_large_mono && !allow_mono && params.osd_early_exit &&
      params.osd_col_truncation && raw_num_dets > 1024;
  const bool collect_shot_states = deferred_bposd_plus && use_large_cluster_mono;

  BpDecodeProfile dagg;
  OsdProfile osd_agg;
  size_t stage1_bp_converged_shots = 0;
  size_t primary_bp_converged_shots = 0;
  size_t stage1_osd_shots = 0;
  bool stage1_profiles_merged = false;

  parallel_for_shots_in_order(
      num_batches, args.num_threads,
      [&](size_t thread_idx, size_t batch_idx) {
        if (args.multipass) {
          if (!mp_decoders[thread_idx]) {
            mp_decoders[thread_idx] = std::make_unique<MultiPassBpDecoder>(dem, mp_config);
          }
        }
        if (!args.multipass) {
          if (!decoders[thread_idx]) {
            decoders[thread_idx] = std::make_unique<TesseractBpDecoder>(dem, params);
            if (args.osd_order >= 0) {
              pps[thread_idx] = decoders[thread_idx]->create_post_processor();
            }
          }
          if (args.bposd_plus && !fallback_decoders[thread_idx]) {
            TesseractConfig fb_cfg;
            fb_cfg.dem = dem;
            fb_cfg.det_beam = args.fallback_det_beam;
            fb_cfg.beam_climbing = true;
            fb_cfg.no_revisit_dets = true;
            fb_cfg.pqlimit = (args.fallback_det_beam >= 20) ? 1000000 : 200000;
            fb_cfg.detector_orders = make_detector_orders(
                (args.fallback_det_beam >= 20) ? 21 : 16,
                DetectorOrder::Method::Index, 2384753);
            fallback_decoders[thread_idx] = std::make_unique<TesseractDecoder>(fb_cfg);
          }
        }

        size_t shot_start = batch_idx * batch_size;
        size_t shot_end = std::min(shot_start + batch_size, total_shots);
        std::vector<std::vector<uint64_t>> batch_syndromes;
        batch_syndromes.reserve(shot_end - shot_start);
        for (size_t s = shot_start; s < shot_end; ++s) {
          batch_syndromes.emplace_back(shots[s].hits.begin(), shots[s].hits.end());
        }

        auto start_batch = std::chrono::high_resolution_clock::now();
        std::vector<uint8_t> low_confidence_shots;
        std::vector<std::vector<size_t>> predicted_errors_batch;

        if (args.multipass) {
          all_predictions[batch_idx] = mp_decoders[thread_idx]->decode_batch(
              batch_syndromes,
              args.bposd_plus ? &all_low_conf[batch_idx] : nullptr,
              args.bposd_plus ? &all_pred_costs[batch_idx] : nullptr,
              collect_shot_states ? &all_shot_states[batch_idx] : nullptr);
        } else {
          all_predictions[batch_idx] = decoders[thread_idx]->decode_batch(
              batch_syndromes, pps[thread_idx], /*custom_priors_per_shot=*/nullptr,
              args.bposd_plus ? &predicted_errors_batch : nullptr,
              /*sparse_custom_priors_per_shot=*/nullptr,
              args.bposd_plus ? &low_confidence_shots : nullptr);
          if (args.bposd_plus) {
            size_t actual_size = shot_end - shot_start;
            auto& fb_decoder = *fallback_decoders[thread_idx];
            for (size_t b = 0; b < actual_size; ++b) {
              if (b < low_confidence_shots.size() && low_confidence_shots[b] == 1) {
                num_fallback_triggered++;
                const auto& dets = batch_syndromes[b];
                DecodeResult t_res = fb_decoder.decode_result(dets);
                if (!t_res.low_confidence) {
                  double t_cost = t_res.total_cost;
                  double bp_cost = decoders[thread_idx]->cost_from_errors(predicted_errors_batch[b]);
                  if (t_cost <= bp_cost + 1e-4) {
                    num_fallback_substituted++;
                    std::vector<uint8_t> new_flips(num_observables, 0);
                    for (int obs : t_res.predictions) {
                      if (obs >= 0 && static_cast<size_t>(obs) < num_observables) {
                        new_flips[obs] = 1;
                      }
                    }
                    all_predictions[batch_idx][b] = std::move(new_flips);
                  }
                }
              }
            }
          }
        }
        auto stop_batch = std::chrono::high_resolution_clock::now();
        batch_time_seconds[batch_idx] =
            std::chrono::duration_cast<std::chrono::microseconds>(stop_batch - start_batch)
                .count() /
            1e6;
      },
      [&](size_t batch_idx) {
        total_time_seconds = total_time_seconds + batch_time_seconds[batch_idx];
        stage1_time_seconds += batch_time_seconds[batch_idx];
        if (deferred_bposd_plus) {
          if (collect_shot_states && batch_idx < all_shot_states.size()) {
            const auto& lc_vec = all_low_conf[batch_idx];
            auto& st_vec = all_shot_states[batch_idx];
            for (size_t b = 0; b < st_vec.size(); ++b) {
              const uint8_t lc = (b < lc_vec.size()) ? lc_vec[b] : 0;
              if (lc != 1) {
                st_vec[b] = MultiPassShotState{};
              }
            }
          }
          return true;
        }
        size_t shot_start = batch_idx * batch_size;
        size_t shot_end = std::min(shot_start + batch_size, total_shots);
        size_t actual_size = shot_end - shot_start;

        for (size_t b = 0; b < actual_size; ++b) {
          size_t s = shot_start + b;
          const auto& predicted_flips = all_predictions[batch_idx][b];
          stim::simd_bits<64> predicted_obs(num_observables);
          for (size_t o = 0; o < num_observables; ++o) {
            if (predicted_flips[o]) predicted_obs[o] ^= 1;
          }
          if (writer) {
            writer->write_bits(predicted_obs.u8, num_observables);
            writer->write_end();
          }
          if (has_obs && predicted_obs != shots[s].obs_mask) {
            num_errors++;
          }
          processed_shots++;
          if (args.print_stats && processed_shots % print_stride == 0) {
            std::cout << "Processed " << processed_shots << " shots, errors: "
                      << (has_obs ? std::to_string(num_errors.load()) : std::string("N/A"))
                      << std::endl;
          }
        }
        return !has_obs || num_errors < args.max_errors;
      });

  if (deferred_bposd_plus) {
    struct SuspectRef {
      size_t batch_idx;
      size_t b;
      size_t shot_idx;
      uint8_t lc;
    };
    std::vector<SuspectRef> suspect_refs;
    for (size_t batch_idx = 0; batch_idx < num_batches; ++batch_idx) {
      size_t shot_start = batch_idx * batch_size;
      size_t shot_end = std::min(shot_start + batch_size, total_shots);
      size_t actual_size = shot_end - shot_start;
      for (size_t b = 0; b < actual_size; ++b) {
        if (b < all_low_conf[batch_idx].size()) {
          const uint8_t lc = all_low_conf[batch_idx][b];
          if (lc == 1 || (allow_mono && lc != 0)) {
            suspect_refs.push_back({batch_idx, b, shot_start + b, lc});
          }
        }
      }
    }
    num_stage2_triggered = suspect_refs.size();
    for (const auto& ref : suspect_refs) {
      num_stage2_by_reason[std::min<size_t>(ref.lc, num_stage2_by_reason.size() - 1)]++;
    }

    struct Stage3Ref {
      size_t batch_idx;
      size_t b;
      size_t shot_idx;
      std::vector<uint8_t> stage2_obs;
      double stage2_cost;
      double stage1_cost;
      bool dis12;
      std::vector<size_t> stage2_errs;
    };
    std::vector<Stage3Ref> stage3_refs;

    // Pre-aggregate Stage-1 profiles and release extra Stage-1 decoders on large DEMs
    // before allocating Stage-2/3 decoders to keep peak RSS bounded.
    const MultiPassBpDecoder* mp_ref_decoder = nullptr;
    size_t mp_ref_idx = SIZE_MAX;
    if (!allow_mono && !suspect_refs.empty()) {
      for (size_t t = 0; t < mp_decoders.size(); ++t) {
        if (!mp_decoders[t]) continue;
        dagg.merge(mp_decoders[t]->profile());
        osd_agg.merge(mp_decoders[t]->osd_profile());
        stage1_bp_converged_shots += mp_decoders[t]->stage1_bp_converged_shots();
        primary_bp_converged_shots += mp_decoders[t]->primary_bp_converged_shots();
        stage1_osd_shots += mp_decoders[t]->stage1_osd_shots();
        if (mp_ref_idx == SIZE_MAX) {
          mp_ref_idx = t;
          mp_ref_decoder = mp_decoders[t].get();
        } else {
          mp_decoders[t].reset();
        }
      }
      stage1_profiles_merged = true;
#ifdef __GLIBC__
      malloc_trim(0);
#endif
    } else {
      for (const auto& d : mp_decoders) {
        if (d) {
          mp_ref_decoder = d.get();
          break;
        }
      }
    }

    std::unique_ptr<MonoVarLookup> mono_var_lut;
    std::unique_ptr<TesseractBpDecoder> mono_ref_decoder;
    size_t mono_stage_threads = args.num_threads;
    bool used_s2_full_mono = false;

    if (!suspect_refs.empty()) {
      const size_t s2_batch_size = std::clamp<size_t>(
          (suspect_refs.size() + args.num_threads - 1) / args.num_threads, 16, 256);
      const size_t num_s2_batches = (suspect_refs.size() + s2_batch_size - 1) / s2_batch_size;
      std::vector<std::vector<Stage3Ref>> per_s2_stage3(num_s2_batches);
      std::vector<double> s2_time_seconds(num_s2_batches, 0.0);

      if (allow_mono) {
        std::vector<std::unique_ptr<TesseractBpDecoder>> s2_mono_decoders(args.num_threads);
        std::vector<std::shared_ptr<OsdPostProcessor>> s2_mono_pps(args.num_threads);
        parallel_for_shots_in_order(
            num_s2_batches, args.num_threads,
            [&](size_t thread_idx, size_t s2_idx) {
              size_t k_start = s2_idx * s2_batch_size;
              size_t k_end = std::min(k_start + s2_batch_size, suspect_refs.size());
              std::vector<std::vector<uint64_t>> s2_syndromes;
              s2_syndromes.reserve(k_end - k_start);
              for (size_t k = k_start; k < k_end; ++k) {
                const size_t s = suspect_refs[k].shot_idx;
                s2_syndromes.emplace_back(shots[s].hits.begin(), shots[s].hits.end());
              }
              if (!s2_mono_decoders[thread_idx]) {
                BPParams s2_params = params;
                s2_params.random_schedule = true;
                s2_params.random_seed = params.random_seed ^ 0x5555555555555555ULL;
                s2_params.max_iter = std::max<size_t>(params.max_iter, 20);
                s2_params.normalization_factor = 0.75f;
                s2_params.osd_order = std::max(params.osd_order, 16);
                s2_params.osd_weight = std::max(params.osd_weight, 2);
                s2_params.osd_relay_legs = false;
                s2_mono_decoders[thread_idx] = std::make_unique<TesseractBpDecoder>(dem, s2_params);
                s2_mono_pps[thread_idx] = s2_mono_decoders[thread_idx]->create_post_processor();
              }
              auto t0 = std::chrono::high_resolution_clock::now();
              std::vector<std::vector<size_t>> s2_errs;
              std::vector<uint8_t> s2_lc;
              auto s2_preds = s2_mono_decoders[thread_idx]->decode_batch(
                  s2_syndromes, s2_mono_pps[thread_idx], nullptr, &s2_errs, nullptr, &s2_lc);
              for (size_t loc = 0; loc < k_end - k_start; ++loc) {
                const auto& ref = suspect_refs[k_start + loc];
                const auto& stage1_obs = all_predictions[ref.batch_idx][ref.b];
                const auto& stage2_obs = s2_preds[loc];
                const uint8_t m_lc = (loc < s2_lc.size()) ? s2_lc[loc] : 0;
                const bool dis12 = (stage1_obs != stage2_obs);
                if (dis12 || (ref.lc == 1 && m_lc == 1)) {
                  const double m_cost =
                      s2_mono_decoders[thread_idx]->cost_from_errors(s2_errs[loc]);
                  const double s1_cost =
                      (ref.b < all_pred_costs[ref.batch_idx].size())
                          ? all_pred_costs[ref.batch_idx][ref.b]
                          : 1e9;
                  per_s2_stage3[s2_idx].push_back(
                      {ref.batch_idx, ref.b, ref.shot_idx, stage2_obs, m_cost, s1_cost, dis12, {}});
                }
              }
              auto t1 = std::chrono::high_resolution_clock::now();
              s2_time_seconds[s2_idx] =
                  std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1e6;
            },
            [&](size_t s2_idx) {
              total_time_seconds = total_time_seconds + s2_time_seconds[s2_idx];
              stage2_time_seconds += s2_time_seconds[s2_idx];
              for (auto& item : per_s2_stage3[s2_idx]) {
                stage3_refs.push_back(std::move(item));
              }
              return true;
            });
      } else if (use_large_cluster_mono) {
        used_s2_full_mono = true;
        BPParams s2_params = params;
        s2_params.random_schedule = true;
        s2_params.random_seed = params.random_seed ^ 0x5555555555555555ULL;
        s2_params.max_iter = std::max<size_t>(params.max_iter, 30);
        s2_params.normalization_factor = 0.75f;
        s2_params.osd_order = std::max(params.osd_order, 24);
        s2_params.osd_weight = std::max(params.osd_weight, 2);
        s2_params.osd_relay_legs = false;
        s2_params.osd_cluster_decompose = true;
        s2_params.osd_cycle_recombine = true;

        // Build worker 0 once to measure exact sparse graph memory and cap worker count
        // within a bounded RAM budget (cluster-decomposed OSD needs no M x M RREF matrix).
        auto worker0 = std::make_unique<TesseractBpDecoder>(dem, s2_params);
        const auto& mg0 = worker0->graph();
        const size_t est_worker_bytes =
            mg0.num_edges * 96ULL + mg0.num_vars * 320ULL + mg0.num_checks * 64ULL;
        constexpr size_t kMonoStageRamBudget = 6ULL * 1024 * 1024 * 1024;
        mono_stage_threads = std::clamp<size_t>(
            kMonoStageRamBudget / std::max<size_t>(1, est_worker_bytes), 1, args.num_threads);
        mono_var_lut = std::make_unique<MonoVarLookup>(build_mono_var_lookup(*worker0));

        const size_t m_batch_size = std::clamp<size_t>(
            (suspect_refs.size() + mono_stage_threads - 1) / mono_stage_threads, 16, 128);
        const size_t num_m_batches = (suspect_refs.size() + m_batch_size - 1) / m_batch_size;
        const size_t active_s2_threads = std::min(mono_stage_threads, std::max<size_t>(1, num_m_batches));
        std::vector<std::vector<Stage3Ref>> per_m_stage3(num_m_batches);
        std::vector<double> m_time_seconds(num_m_batches, 0.0);

        std::vector<std::unique_ptr<TesseractBpDecoder>> s2_mono_decoders(active_s2_threads);
        std::vector<std::shared_ptr<OsdPostProcessor>> s2_mono_pps(active_s2_threads);
        s2_mono_decoders[0] = std::move(worker0);
        s2_mono_pps[0] = s2_mono_decoders[0]->create_post_processor();

        parallel_for_shots_in_order(
            num_m_batches, active_s2_threads,
            [&](size_t thread_idx, size_t s2_idx) {
              size_t k_start = s2_idx * m_batch_size;
              size_t k_end = std::min(k_start + m_batch_size, suspect_refs.size());
              std::vector<std::vector<uint64_t>> s2_syndromes;
              s2_syndromes.reserve(k_end - k_start);
              for (size_t k = k_start; k < k_end; ++k) {
                const size_t s = suspect_refs[k].shot_idx;
                s2_syndromes.emplace_back(shots[s].hits.begin(), shots[s].hits.end());
              }
              if (!s2_mono_decoders[thread_idx]) {
                s2_mono_decoders[thread_idx] = std::make_unique<TesseractBpDecoder>(dem, s2_params);
                s2_mono_pps[thread_idx] = s2_mono_decoders[thread_idx]->create_post_processor();
              }
              auto t0 = std::chrono::high_resolution_clock::now();
              std::vector<std::vector<size_t>> s2_errs;
              std::vector<uint8_t> s2_lc;
              auto s2_preds = s2_mono_decoders[thread_idx]->decode_batch(
                  s2_syndromes, s2_mono_pps[thread_idx], nullptr, &s2_errs, nullptr, &s2_lc);
              for (size_t loc = 0; loc < k_end - k_start; ++loc) {
                const auto& ref = suspect_refs[k_start + loc];
                const auto& stage1_obs = all_predictions[ref.batch_idx][ref.b];
                const auto& stage2_obs = s2_preds[loc];
                const uint8_t m_lc = (loc < s2_lc.size()) ? s2_lc[loc] : 0;
                const bool dis12 = (stage1_obs != stage2_obs);
                if (dis12 || (ref.lc == 1 && m_lc == 1)) {
                  const double m_cost =
                      s2_mono_decoders[thread_idx]->cost_from_errors(s2_errs[loc]);
                  const double s1_cost =
                      (ref.b < all_pred_costs[ref.batch_idx].size())
                          ? all_pred_costs[ref.batch_idx][ref.b]
                          : 1e9;
                  per_m_stage3[s2_idx].push_back({ref.batch_idx, ref.b, ref.shot_idx, stage2_obs,
                                                  m_cost, s1_cost, dis12,
                                                  std::move(s2_errs[loc])});
                }
              }
              auto t1 = std::chrono::high_resolution_clock::now();
              m_time_seconds[s2_idx] =
                  std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1e6;
            },
            [&](size_t s2_idx) {
              total_time_seconds = total_time_seconds + m_time_seconds[s2_idx];
              stage2_time_seconds += m_time_seconds[s2_idx];
              for (auto& item : per_m_stage3[s2_idx]) {
                stage3_refs.push_back(std::move(item));
              }
              return true;
            });
        // Keep one reference decoder for Stage-3 cycle recombination; release all other workers.
        mono_ref_decoder = std::move(s2_mono_decoders[0]);
      } else {
        std::vector<std::unique_ptr<MultiPassBpDecoder>> s2_mp_decoders(args.num_threads);
        parallel_for_shots_in_order(
            num_s2_batches, args.num_threads,
            [&](size_t thread_idx, size_t s2_idx) {
              size_t k_start = s2_idx * s2_batch_size;
              size_t k_end = std::min(k_start + s2_batch_size, suspect_refs.size());
              std::vector<std::vector<uint64_t>> s2_syndromes;
              s2_syndromes.reserve(k_end - k_start);
              for (size_t k = k_start; k < k_end; ++k) {
                const size_t s = suspect_refs[k].shot_idx;
                s2_syndromes.emplace_back(shots[s].hits.begin(), shots[s].hits.end());
              }
              if (!s2_mp_decoders[thread_idx]) {
                BPParams s2_params = params;
                s2_params.random_schedule = true;
                s2_params.random_seed = params.random_seed ^ 0x5555555555555555ULL;
                s2_params.max_iter = std::max<size_t>(params.max_iter, 40);
                s2_params.normalization_factor = 0.75f;
                s2_params.osd_order = std::max(params.osd_order, 30);
                s2_params.osd_weight = std::max(params.osd_weight, 2);
                MultiPassBpConfig s2_cfg{
                    s2_params, args.num_passes, {}, args.multipass_soft_reweight};
                s2_mp_decoders[thread_idx] = std::make_unique<MultiPassBpDecoder>(dem, s2_cfg);
              }
              auto t0 = std::chrono::high_resolution_clock::now();
              std::vector<uint8_t> s2_lc;
              std::vector<double> s2_costs;
              auto s2_preds =
                  s2_mp_decoders[thread_idx]->decode_batch(s2_syndromes, &s2_lc, &s2_costs);
              for (size_t loc = 0; loc < k_end - k_start; ++loc) {
                const auto& ref = suspect_refs[k_start + loc];
                const auto& stage1_obs = all_predictions[ref.batch_idx][ref.b];
                const auto& stage2_obs = s2_preds[loc];
                const bool dis12 = (stage1_obs != stage2_obs);
                if (dis12) {
                  const double s2_cost = (loc < s2_costs.size()) ? s2_costs[loc] : 1e9;
                  const double s1_cost =
                      (ref.b < all_pred_costs[ref.batch_idx].size())
                          ? all_pred_costs[ref.batch_idx][ref.b]
                          : 1e9;
                  per_s2_stage3[s2_idx].push_back(
                      {ref.batch_idx, ref.b, ref.shot_idx, stage2_obs, s2_cost, s1_cost, dis12,
                       {}});
                }
              }
              auto t1 = std::chrono::high_resolution_clock::now();
              s2_time_seconds[s2_idx] =
                  std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1e6;
            },
            [&](size_t s2_idx) {
              total_time_seconds = total_time_seconds + s2_time_seconds[s2_idx];
              stage2_time_seconds += s2_time_seconds[s2_idx];
              for (auto& item : per_s2_stage3[s2_idx]) {
                stage3_refs.push_back(std::move(item));
              }
              return true;
            });
      }
    }

    if (!stage3_refs.empty()) {
      constexpr double kCostTieMargin = 0.05;
      num_fallback_triggered = stage3_refs.size();
      std::vector<Stage3Ref> mp_astar_refs;
      std::vector<Stage3Ref> deep_bp_refs;

      if (allow_mono) {
        std::vector<double> s3_astar_time_seconds(stage3_refs.size(), 0.0);
        std::vector<uint8_t> mono_fallback_mp(stage3_refs.size(), 0);
        parallel_for_shots_in_order(
            stage3_refs.size(), args.num_threads,
            [&](size_t thread_idx, size_t idx) {
              const auto& ref = stage3_refs[idx];
              if (!fallback_decoders[thread_idx]) {
                TesseractConfig fb_cfg;
                fb_cfg.dem = dem;
                fb_cfg.det_beam = 12;
                fb_cfg.beam_climbing = false;
                fb_cfg.no_revisit_dets = true;
                fb_cfg.pqlimit = 25000;
                fb_cfg.detector_orders =
                    make_detector_orders(4, DetectorOrder::Method::Index, 2384753);
                fallback_decoders[thread_idx] = std::make_unique<TesseractDecoder>(fb_cfg);
              }
              auto t0 = std::chrono::high_resolution_clock::now();
              std::vector<uint64_t> dets(shots[ref.shot_idx].hits.begin(),
                                         shots[ref.shot_idx].hits.end());
              DecodeResult t_res = fallback_decoders[thread_idx]->decode_result(dets);
              if (!t_res.low_confidence) {
                std::vector<uint8_t> t_obs(num_observables, 0);
                for (int obs : t_res.predictions) {
                  if (obs >= 0 && static_cast<size_t>(obs) < t_obs.size()) {
                    t_obs[obs] = 1;
                  }
                }
                const auto& s1_obs = all_predictions[ref.batch_idx][ref.b];
                if (ref.dis12 && t_obs == ref.stage2_obs) {
                  num_fallback_substituted++;
                  all_predictions[ref.batch_idx][ref.b] = ref.stage2_obs;
                } else if (t_obs != s1_obs &&
                           t_res.total_cost + kCostTieMargin < ref.stage2_cost) {
                  num_fallback_substituted++;
                  all_predictions[ref.batch_idx][ref.b] = std::move(t_obs);
                }
              } else if (ref.dis12) {
                mono_fallback_mp[idx] = 1;
              }
              auto t1 = std::chrono::high_resolution_clock::now();
              s3_astar_time_seconds[idx] =
                  std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1e6;
            },
            [&](size_t idx) {
              total_time_seconds = total_time_seconds + s3_astar_time_seconds[idx];
              stage3_time_seconds += s3_astar_time_seconds[idx];
              return true;
            });
        for (size_t idx = 0; idx < stage3_refs.size(); ++idx) {
          if (mono_fallback_mp[idx]) {
            mp_astar_refs.push_back(std::move(stage3_refs[idx]));
          }
        }
      } else if (used_s2_full_mono && mono_ref_decoder && mono_var_lut) {
        const size_t num_s3 = stage3_refs.size();
        // Keep a 16-shot batch floor so 16-lane AVX2 SIMD BP runs at full lane utilization.
        const size_t s3_batch_size =
            std::clamp<size_t>((num_s3 + mono_stage_threads - 1) / mono_stage_threads, 16, 64);
        const size_t num_s3_batches = (num_s3 + s3_batch_size - 1) / s3_batch_size;
        const size_t s3_threads = std::min(mono_stage_threads, std::max<size_t>(1, num_s3_batches));

        struct MonoSeedSpec {
          uint64_t seed_xor;
          size_t max_iter;
          int osd_order;
          float norm_factor;
        };
        const MonoSeedSpec seed_specs[2] = {
            {0xAAAAAAAAAAAAAAAAULL, std::max<size_t>(params.max_iter, 35),
             std::max(params.osd_order, 30), 0.75f},
            {0x3333333333333333ULL, std::max<size_t>(params.max_iter, 40),
             std::max(params.osd_order, 30), 0.875f},
        };
        constexpr size_t kNumMonoSeeds = 2;
        std::vector<std::vector<std::vector<size_t>>> s3_mono_cands(
            kNumMonoSeeds, std::vector<std::vector<size_t>>(num_s3));

        for (size_t si = 0; si < kNumMonoSeeds; ++si) {
          BPParams s3_params = params;
          s3_params.random_schedule = true;
          s3_params.random_seed = params.random_seed ^ seed_specs[si].seed_xor;
          s3_params.max_iter = seed_specs[si].max_iter;
          s3_params.normalization_factor = seed_specs[si].norm_factor;
          s3_params.osd_order = seed_specs[si].osd_order;
          s3_params.osd_weight = std::max(params.osd_weight, 2);
          s3_params.osd_relay_legs = true;

          std::vector<std::unique_ptr<TesseractBpDecoder>> s3_decoders(s3_threads);
          std::vector<std::shared_ptr<OsdPostProcessor>> s3_pps(s3_threads);
          std::vector<double> s3_seed_time(num_s3_batches, 0.0);

          parallel_for_shots_in_order(
              num_s3_batches, s3_threads,
              [&](size_t thread_idx, size_t b_idx) {
                size_t k_start = b_idx * s3_batch_size;
                size_t k_end = std::min(k_start + s3_batch_size, num_s3);
                std::vector<std::vector<uint64_t>> batch_syn;
                batch_syn.reserve(k_end - k_start);
                for (size_t k = k_start; k < k_end; ++k) {
                  const size_t s = stage3_refs[k].shot_idx;
                  batch_syn.emplace_back(shots[s].hits.begin(), shots[s].hits.end());
                }
                if (!s3_decoders[thread_idx]) {
                  s3_decoders[thread_idx] = std::make_unique<TesseractBpDecoder>(dem, s3_params);
                  s3_pps[thread_idx] = s3_decoders[thread_idx]->create_post_processor();
                }
                auto t0 = std::chrono::high_resolution_clock::now();
                std::vector<std::vector<size_t>> batch_errs;
                s3_decoders[thread_idx]->decode_batch(batch_syn, s3_pps[thread_idx], nullptr,
                                                      &batch_errs);
                for (size_t loc = 0; loc < k_end - k_start; ++loc) {
                  s3_mono_cands[si][k_start + loc] = std::move(batch_errs[loc]);
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                s3_seed_time[b_idx] =
                    std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1e6;
              },
              [&](size_t b_idx) {
                total_time_seconds = total_time_seconds + s3_seed_time[b_idx];
                stage3_time_seconds += s3_seed_time[b_idx];
                return true;
              });
        }

        // Add one fast hard-reweighted Multi-Pass candidate lifted into the monolithic graph
        // for cross-architecture diversity during exact cycle-component recombination.
        std::vector<std::vector<GlobalPredictedError>> s3_mp_hard_errs(num_s3);
        std::vector<std::vector<uint8_t>> s3_mp_hard_obs(num_s3);
        {
          const size_t mp_bs =
              std::clamp<size_t>((num_s3 + args.num_threads - 1) / args.num_threads, 16, 64);
          const size_t num_mp_batches = (num_s3 + mp_bs - 1) / mp_bs;
          const size_t mp_threads = std::min(args.num_threads, std::max<size_t>(1, num_mp_batches));
          std::vector<std::unique_ptr<MultiPassBpDecoder>> s3_mph_dec(mp_threads);
          std::vector<double> s3_mph_time(num_mp_batches, 0.0);

          BPParams mph_params = params;
          mph_params.random_schedule = true;
          mph_params.random_seed = params.random_seed ^ 0x7777777777777777ULL;
          mph_params.max_iter = std::max<size_t>(params.max_iter, 40);
          mph_params.normalization_factor = 0.75f;
          mph_params.osd_order = std::max(params.osd_order, 30);
          mph_params.osd_weight = std::max(params.osd_weight, 2);
          mph_params.bp_reweight_mode = BpReweightMode::kHard;
          mph_params.use_soft_reweighting = false;
          mph_params.osd_relay_legs = true;
          MultiPassBpConfig mph_cfg{mph_params, args.num_passes, {}, /*use_soft_reweighting=*/false};

          parallel_for_shots_in_order(
              num_mp_batches, mp_threads,
              [&](size_t thread_idx, size_t b_idx) {
                size_t k_start = b_idx * mp_bs;
                size_t k_end = std::min(k_start + mp_bs, num_s3);
                std::vector<std::vector<uint64_t>> batch_syn;
                batch_syn.reserve(k_end - k_start);
                for (size_t k = k_start; k < k_end; ++k) {
                  const size_t s = stage3_refs[k].shot_idx;
                  batch_syn.emplace_back(shots[s].hits.begin(), shots[s].hits.end());
                }
                if (!s3_mph_dec[thread_idx]) {
                  s3_mph_dec[thread_idx] = std::make_unique<MultiPassBpDecoder>(dem, mph_cfg);
                }
                auto t0 = std::chrono::high_resolution_clock::now();
                std::vector<MultiPassShotState> mph_states;
                auto mph_preds = s3_mph_dec[thread_idx]->decode_batch(batch_syn, nullptr, nullptr,
                                                                      &mph_states);
                for (size_t loc = 0; loc < k_end - k_start; ++loc) {
                  s3_mp_hard_obs[k_start + loc] = std::move(mph_preds[loc]);
                  s3_mp_hard_errs[k_start + loc] =
                      s3_mph_dec[thread_idx]->extract_global_errors(mph_states[loc].comp_var_ids);
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                s3_mph_time[b_idx] =
                    std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1e6;
              },
              [&](size_t b_idx) {
                total_time_seconds = total_time_seconds + s3_mph_time[b_idx];
                stage3_time_seconds += s3_mph_time[b_idx];
                return true;
              });
        }

        // Exact monolithic cycle-component recombination across Stage 1, Stage 2, and Stage 3.
        auto t_recomb_start = std::chrono::high_resolution_clock::now();
        for (size_t k = 0; k < num_s3; ++k) {
          const auto& ref = stage3_refs[k];
          const auto& s1_obs = all_predictions[ref.batch_idx][ref.b];
          const std::vector<uint64_t> shot_hits_u64(shots[ref.shot_idx].hits.begin(),
                                                    shots[ref.shot_idx].hits.end());

          std::vector<size_t> best_errs;
          bool have_best = false;
          if (mp_ref_decoder && ref.batch_idx < all_shot_states.size() &&
              ref.b < all_shot_states[ref.batch_idx].size()) {
            const auto& st1 = all_shot_states[ref.batch_idx][ref.b];
            auto s1_gerrs = mp_ref_decoder->extract_global_errors(st1.comp_var_ids);
            std::vector<size_t> s1_mono_vars;
            if (map_global_errs_to_mono_vars(*mono_ref_decoder, *mono_var_lut, s1_gerrs,
                                             shot_hits_u64, s1_obs, s1_mono_vars)) {
              best_errs = std::move(s1_mono_vars);
              have_best = true;
            }
          }

          auto absorb_candidate = [&](const std::vector<size_t>& cand) {
            if (cand.empty() && !shot_hits_u64.empty()) return;
            if (!have_best) {
              best_errs = cand;
              have_best = true;
              return;
            }
            mono_ref_decoder->recombine_error_sets(best_errs, cand, nullptr);
          };

          absorb_candidate(ref.stage2_errs);
          for (size_t si = 0; si < kNumMonoSeeds; ++si) {
            absorb_candidate(s3_mono_cands[si][k]);
          }
          {
            std::vector<size_t> mph_mono_vars;
            if (map_global_errs_to_mono_vars(*mono_ref_decoder, *mono_var_lut, s3_mp_hard_errs[k],
                                             shot_hits_u64, s3_mp_hard_obs[k], mph_mono_vars)) {
              absorb_candidate(mph_mono_vars);
            }
          }

          if (have_best) {
            std::vector<uint8_t> best_obs = mono_ref_decoder->observables_from_errors(best_errs);
            if (best_obs != all_predictions[ref.batch_idx][ref.b]) {
              num_fallback_substituted++;
              all_predictions[ref.batch_idx][ref.b] = std::move(best_obs);
            }
          }
        }
        auto t_recomb_end = std::chrono::high_resolution_clock::now();
        double recomb_secs =
            std::chrono::duration_cast<std::chrono::microseconds>(t_recomb_end - t_recomb_start)
                .count() /
            1e6;
        total_time_seconds = total_time_seconds + recomb_secs;
        stage3_time_seconds += recomb_secs;
      } else {
        mp_astar_refs = std::move(stage3_refs);
      }

      if (!mp_astar_refs.empty()) {
        const std::vector<int> s3_comps = classify_detector_components(dem);
        int first_comp = -1;
        int second_comp = -1;
        bool use_mp_astar = false;
        for (int c : s3_comps) {
          if (c < 0) {
            use_mp_astar = false;
            break;
          }
          if (first_comp < 0) {
            first_comp = c;
          } else if (c != first_comp) {
            if (second_comp < 0) {
              second_comp = c;
              use_mp_astar = true;
            } else if (c != second_comp) {
              use_mp_astar = false;
              break;
            }
          }
        }
        if (use_mp_astar) {
          try {
            tesseract_decoder::prepare_two_component_dem(dem, s3_comps);
          } catch (const std::invalid_argument&) {
            use_mp_astar = false;
          }
        }

        if (use_mp_astar) {
          std::vector<std::unique_ptr<MultiPassTesseractDecoder>> s3_mp_decoders(args.num_threads);
          std::vector<double> s3_mp_time_seconds(mp_astar_refs.size(), 0.0);
          std::vector<uint8_t> mp_fallback_bp(mp_astar_refs.size(), 0);
          parallel_for_shots_in_order(
              mp_astar_refs.size(), args.num_threads,
              [&](size_t thread_idx, size_t idx) {
                const auto& ref = mp_astar_refs[idx];
                if (!s3_mp_decoders[thread_idx]) {
                  MultiPassTesseractConfig mp_t_cfg;
                  mp_t_cfg.num_passes = args.num_passes;
                  mp_t_cfg.strategy = SchedulingStrategy::Causal;
                  mp_t_cfg.detector_components = s3_comps;
                  mp_t_cfg.component_config.dem = dem;
                  mp_t_cfg.component_config.merge_errors = true;
                  mp_t_cfg.component_config.beam_climbing = false;
                  mp_t_cfg.component_config.no_revisit_dets = true;
                  mp_t_cfg.component_config.det_beam = 12;
                  mp_t_cfg.component_config.pqlimit = 50000;
                  mp_t_cfg.component_config.detector_orders =
                      make_detector_orders(4, DetectorOrder::Method::Index, 2384753);
                  s3_mp_decoders[thread_idx] =
                      std::make_unique<MultiPassTesseractDecoder>(mp_t_cfg);
                }
                auto t0 = std::chrono::high_resolution_clock::now();
                std::vector<uint64_t> dets(shots[ref.shot_idx].hits.begin(),
                                           shots[ref.shot_idx].hits.end());
                DecodeResult t_res = s3_mp_decoders[thread_idx]->decode_result(dets);
                if (!t_res.low_confidence) {
                  std::vector<uint8_t> t_obs(num_observables, 0);
                  for (int obs : t_res.predictions) {
                    if (obs >= 0 && static_cast<size_t>(obs) < t_obs.size()) {
                      t_obs[obs] = 1;
                    }
                  }
                  if (t_obs == ref.stage2_obs) {
                    num_fallback_substituted++;
                    all_predictions[ref.batch_idx][ref.b] = ref.stage2_obs;
                  } else if (t_obs != all_predictions[ref.batch_idx][ref.b]) {
                    mp_fallback_bp[idx] = 1;
                  }
                } else {
                  mp_fallback_bp[idx] = 1;
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                s3_mp_time_seconds[idx] =
                    std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1e6;
              },
              [&](size_t idx) {
                total_time_seconds = total_time_seconds + s3_mp_time_seconds[idx];
                stage3_time_seconds += s3_mp_time_seconds[idx];
                return true;
              });
          for (size_t idx = 0; idx < mp_astar_refs.size(); ++idx) {
            if (mp_fallback_bp[idx]) {
              deep_bp_refs.push_back(std::move(mp_astar_refs[idx]));
            }
          }
        } else {
          for (auto& item : mp_astar_refs) {
            deep_bp_refs.push_back(std::move(item));
          }
        }
      }

      if (!deep_bp_refs.empty()) {
        std::vector<std::unique_ptr<MultiPassBpDecoder>> s3_bp_decoders(args.num_threads);
        const size_t s3_batch_size = std::clamp<size_t>(
            (deep_bp_refs.size() + args.num_threads - 1) / args.num_threads, 16, 256);
        const size_t num_s3_batches = (deep_bp_refs.size() + s3_batch_size - 1) / s3_batch_size;
        std::vector<double> s3_bp_time_seconds(num_s3_batches, 0.0);
        parallel_for_shots_in_order(
            num_s3_batches, args.num_threads,
            [&](size_t thread_idx, size_t s3_idx) {
              if (!s3_bp_decoders[thread_idx]) {
                BPParams s3_params = params;
                s3_params.random_schedule = true;
                s3_params.random_seed = params.random_seed ^ 0xAAAAAAAAAAAAAAAAULL;
                s3_params.max_iter = std::max<size_t>(params.max_iter, 80);
                s3_params.normalization_factor = 0.75f;
                s3_params.osd_order = std::max(params.osd_order, 60);
                s3_params.osd_weight = std::max(params.osd_weight, 2);
                MultiPassBpConfig s3_cfg{
                    s3_params, args.num_passes, {}, args.multipass_soft_reweight};
                s3_bp_decoders[thread_idx] = std::make_unique<MultiPassBpDecoder>(dem, s3_cfg);
              }
              size_t k_start = s3_idx * s3_batch_size;
              size_t k_end = std::min(k_start + s3_batch_size, deep_bp_refs.size());
              std::vector<std::vector<uint64_t>> s3_syndromes;
              s3_syndromes.reserve(k_end - k_start);
              for (size_t k = k_start; k < k_end; ++k) {
                const size_t s = deep_bp_refs[k].shot_idx;
                s3_syndromes.emplace_back(shots[s].hits.begin(), shots[s].hits.end());
              }
              auto t0 = std::chrono::high_resolution_clock::now();
              std::vector<uint8_t> s3_lc;
              std::vector<double> s3_costs;
              auto s3_preds =
                  s3_bp_decoders[thread_idx]->decode_batch(s3_syndromes, &s3_lc, &s3_costs);
              for (size_t loc = 0; loc < k_end - k_start; ++loc) {
                const auto& ref = deep_bp_refs[k_start + loc];
                const double s3_cost = (loc < s3_costs.size()) ? s3_costs[loc] : 1e9;
                double best_cost = ref.stage1_cost;
                const std::vector<uint8_t>* best_obs = &all_predictions[ref.batch_idx][ref.b];
                if (!allow_mono && ref.stage2_cost + kCostTieMargin < best_cost) {
                  best_cost = ref.stage2_cost;
                  best_obs = &ref.stage2_obs;
                }
                if (s3_cost + kCostTieMargin < best_cost) {
                  best_obs = &s3_preds[loc];
                }
                if (*best_obs != all_predictions[ref.batch_idx][ref.b]) {
                  num_fallback_substituted++;
                  all_predictions[ref.batch_idx][ref.b] = *best_obs;
                }
              }
              auto t1 = std::chrono::high_resolution_clock::now();
              s3_bp_time_seconds[s3_idx] =
                  std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1e6;
            },
            [&](size_t s3_idx) {
              total_time_seconds = total_time_seconds + s3_bp_time_seconds[s3_idx];
              stage3_time_seconds += s3_bp_time_seconds[s3_idx];
              return true;
            });
      }
    }

    for (size_t batch_idx = 0; batch_idx < num_batches; ++batch_idx) {
      size_t shot_start = batch_idx * batch_size;
      size_t shot_end = std::min(shot_start + batch_size, total_shots);
      size_t actual_size = shot_end - shot_start;
      for (size_t b = 0; b < actual_size; ++b) {
        size_t s = shot_start + b;
        const auto& predicted_flips = all_predictions[batch_idx][b];
        stim::simd_bits<64> predicted_obs(num_observables);
        for (size_t o = 0; o < num_observables; ++o) {
          if (predicted_flips[o]) predicted_obs[o] ^= 1;
        }
        if (writer) {
          writer->write_bits(predicted_obs.u8, num_observables);
          writer->write_end();
        }
        if (has_obs && predicted_obs != shots[s].obs_mask) {
          num_errors++;
        }
        processed_shots++;
      }
      if (has_obs && num_errors >= args.max_errors) {
        break;
      }
    }
  }

  auto stop_global_time = std::chrono::high_resolution_clock::now();
  double global_elapsed =
      std::chrono::duration_cast<std::chrono::microseconds>(stop_global_time - start_global_time)
          .count() /
      1e6;
  double cpu_time = total_time_seconds.load();
  size_t final_shots = processed_shots.load();
  double wall_throughput = (global_elapsed > 0) ? (double)final_shots / global_elapsed : 0.0;
  double cpu_throughput = (cpu_time > 0) ? (double)final_shots / cpu_time : 0.0;

  std::string decoder_name = std::string(args.multipass ? "multipass-" : "") +
                             std::string(args.use_batched_bp ? "batched-" : "scalar-") +
                             (params.random_schedule ? "random-" : "") + "serial-bp";
  if (args.multipass || args.osd_order >= 0) {
    decoder_name += "+osd";
  }
  if (args.bposd_plus) {
    decoder_name += "+bposd-plus";
  }

  if (!stage1_profiles_merged) {
    if (args.multipass) {
      for (const auto& d : mp_decoders) {
        if (d) {
          dagg.merge(d->profile());
          osd_agg.merge(d->osd_profile());
          stage1_bp_converged_shots += d->stage1_bp_converged_shots();
          primary_bp_converged_shots += d->primary_bp_converged_shots();
          stage1_osd_shots += d->stage1_osd_shots();
        }
      }
    } else {
      for (const auto& d : decoders) {
        if (d) {
          dagg.merge(d->profile());
        }
      }
      for (const auto& pp : pps) {
        if (pp) {
          osd_agg.merge(pp->profile());
        }
      }
      stage1_bp_converged_shots = dagg.num_converged;
      primary_bp_converged_shots = dagg.num_primary_bp_converged;
      stage1_osd_shots =
          (dagg.num_shots >= dagg.num_converged) ? (dagg.num_shots - dagg.num_converged) : 0;
    }
  }

  std::string reweight_str = "soft_llr";
  if (args.bp_reweight_mode == BpReweightMode::kSoft) reweight_str = "soft";
  else if (args.bp_reweight_mode == BpReweightMode::kHard) reweight_str = "hard";
  else if (args.bp_reweight_mode == BpReweightMode::kNone) reweight_str = "none";
  else if (args.bp_reweight_mode == BpReweightMode::kSoftLlrPure) reweight_str = "soft_llr_pure";

  if (!args.stats_out_fname.empty()) {
    nlohmann::json stats_json = {
        {"circuit_path", args.circuit_path},
        {"dem_path", args.dem_path},
        {"max_errors", args.max_errors},
        {"sample_seed", args.sample_seed},
        {"num_threads", args.num_threads},
        {"sample_num_shots", args.sample_num_shots},
        {"num_shots", final_shots},
        {"num_errors", has_obs ? nlohmann::json(num_errors.load()) : nullptr},
        {"num_discards", num_discards.load()},
        {"primary_bp_converged_shots", primary_bp_converged_shots},
        {"final_comp_primary_bp_converged_shots", dagg.num_primary_bp_converged},
        {"stage1_bp_converged_shots", stage1_bp_converged_shots},
        {"stage1_osd_shots", stage1_osd_shots},
        {"osd_calls", osd_agg.num_calls},
        {"t_osd_total", osd_agg.t_total},
        {"t_osd_sort", osd_agg.t_sort},
        {"t_osd_matrix_build", osd_agg.t_matrix_build},
        {"t_osd_elimination", osd_agg.t_elimination},
        {"t_osd_solution", osd_agg.t_solution},
        {"osd_cols_processed", osd_agg.sum_cols_processed},
        {"osd_pivots_found", osd_agg.sum_pivots_found},
        {"num_stage2_triggered", num_stage2_triggered.load()},
        {"num_stage2_by_reason", num_stage2_by_reason},
        {"num_stage2_from_bp_converged", num_stage2_by_reason[5]},
        {"num_fallback_triggered", num_fallback_triggered.load()},
        {"num_fallback_substituted", num_fallback_substituted.load()},
        {"stage1_time_seconds", stage1_time_seconds},
        {"stage2_time_seconds", stage2_time_seconds},
        {"stage3_time_seconds", stage3_time_seconds},
        {"t_bp", dagg.t_bp},
        {"t_post", dagg.t_post},
        {"t_construct", dagg.t_construct},
        {"t_deinterleave", dagg.t_deinterleave},
        {"ablation_config",
         {{"multipass", args.multipass},
          {"bp_simd_batch", args.bp_simd_batch},
          {"bp_compaction", args.bp_compaction},
          {"bp_merge_duplicates", args.bp_merge_duplicates},
          {"bp_serial_schedule", args.bp_serial_schedule},
          {"bp_random_order", args.random_schedule},
          {"bp_reweight_mode", reweight_str},
          {"osd_early_exit", args.osd_early_exit},
          {"osd_col_truncation", args.osd_col_truncation},
          {"osd_partial_sort", args.osd_partial_sort},
          {"osd_min_syndrome_snapshot", args.osd_min_syndrome_snapshot},
          {"osd_relay_legs", args.osd_relay_legs},
          {"osd_cluster_decompose", args.osd_cluster_decompose},
          {"osd_cycle_recombine", args.osd_cycle_recombine},
          {"bposd_plus_large_mono", args.bposd_plus_large_mono},
          {"osd_order", args.osd_order},
          {"osd_weight", args.osd_weight}}},
        {"decoder", decoder_name},
        {"total_time_seconds", cpu_time},
        {"cpu_time_seconds", cpu_time},
        {"wall_time_seconds", global_elapsed},
        {"shots_per_second", wall_throughput},
        {"shots_per_cpu_second", cpu_throughput}};

    if (args.stats_out_fname == "-") {
      std::cout << stats_json << std::endl;
    } else {
      std::ofstream out(args.stats_out_fname);
      out << stats_json << std::endl;
    }
  }

  if (!args.sinter_csv_out.empty()) {
    std::stringstream csv_line;
    csv_line << final_shots << ",";
    if (has_obs) csv_line << num_errors.load();
    csv_line << "," << num_discards.load() << "," << std::fixed << std::setprecision(4)
             << global_elapsed << "," << decoder_name << ",none,\"{\"\"path\"\":\"\""
             << args.circuit_path << "\"\"}\",";
    if (args.sinter_csv_out == "-") {
      std::cout << csv_line.str() << std::endl;
    } else {
      std::ofstream out(args.sinter_csv_out, std::ios::app);
      out << csv_line.str() << std::endl;
    }
  }

  if (args.print_stats || (args.stats_out_fname.empty() && args.sinter_csv_out.empty())) {
    std::cout << "num_shots = " << final_shots << " num_errors = "
              << (has_obs ? std::to_string(num_errors.load()) : std::string("N/A"))
              << " wall_time_seconds = " << global_elapsed << " total_time_seconds = " << cpu_time
              << " (wall shots/sec = " << std::fixed << std::setprecision(1) << wall_throughput
              << ")" << std::endl;
    if (args.bposd_plus) {
      double pct = final_shots > 0 ? (100.0 * num_fallback_triggered.load() / final_shots) : 0.0;
      std::cout << "fallback_triggered = " << num_fallback_triggered.load() << " (" << std::fixed
                << std::setprecision(2) << pct << "%) fallback_substituted = "
                << num_fallback_substituted.load() << std::endl;
    }
  }

  if (args.profile) {
    if (dagg.num_shots == 0) {
      std::cout << "\n[decode-profile] No shots were decoded.\n";
    } else {
      const double decode_total = dagg.t_construct + dagg.t_bp + dagg.t_deinterleave + dagg.t_post;
      const double slop = global_elapsed - decode_total;
      const double denom = (decode_total > 0) ? decode_total : 1.0;
      const double shots_d = static_cast<double>(dagg.num_shots);

      auto drow = [&](const char* name, double secs) {
        std::cout << "  " << std::left << std::setw(22) << name << std::right << std::setw(12)
                  << std::fixed << std::setprecision(6) << secs << " s " << std::setw(7)
                  << std::setprecision(2) << (100.0 * secs / denom) << " %  " << std::setw(12)
                  << std::setprecision(3) << (secs / shots_d * 1e6) << " us/shot\n";
      };

      auto conv_quantile = [&](double q) -> size_t {
        if (dagg.num_converged == 0) return 0;
        const uint64_t target =
            std::max<uint64_t>(1, static_cast<uint64_t>(std::ceil(q * (double)dagg.num_converged)));
        uint64_t cum = 0;
        for (size_t b = 0; b < BpDecodeProfile::kNumIterBuckets; ++b) {
          cum += dagg.conv_iter_hist[b];
          if (cum >= target) return b;
        }
        return BpDecodeProfile::kNumIterBuckets - 1;
      };

      std::cout << "\n=== Decode profile ===\n";
      std::cout << "  shots                 " << dagg.num_shots << "\n";
      std::cout << "  decode calls          " << dagg.num_decode_calls << "\n";
      std::cout << "  converged             " << dagg.num_converged << " (" << std::fixed
                  << std::setprecision(2) << (100.0 * (double)dagg.num_converged / shots_d)
                  << " %)\n";
      std::cout << "  mean BP iterations    " << std::setprecision(3)
                  << ((double)dagg.sum_iters / shots_d) << "\n";
      if (dagg.num_converged > 0) {
        std::cout << "  converged iters       p50=" << conv_quantile(0.50)
                  << " p90=" << conv_quantile(0.90) << " max=" << conv_quantile(1.00) << "\n";
      }
      std::cout << "  ---------------------------------------------------------------\n";
      drow("construction", dagg.t_construct);
      drow("bp", dagg.t_bp);
      drow("deinterleave", dagg.t_deinterleave);
      drow("post_processing", dagg.t_post);
      std::cout << "  ---------------------------------------------------------------\n";
      drow("DECODE TOTAL", decode_total);
      std::cout << std::defaultfloat;
      std::cout << "  wall total            " << std::fixed << std::setprecision(6)
                << global_elapsed << " s, of which " << slop << " s is scheduler slop\n";

      std::cout << "\n  BP iterations histogram (shots):\n";
      for (size_t b = 0; b < BpDecodeProfile::kNumIterBuckets; ++b) {
        if (dagg.iter_hist[b] == 0) continue;
        const bool last = (b == BpDecodeProfile::kNumIterBuckets - 1);
        std::cout << "    " << std::setw(3) << b << (last ? "+ " : "  ") << std::setw(10)
                  << dagg.iter_hist[b] << "  " << std::fixed << std::setprecision(2)
                  << (100.0 * (double)dagg.iter_hist[b] / shots_d) << " %\n";
      }
      std::cout << std::defaultfloat;
    }

    if (osd_agg.num_calls == 0) {
      std::cout << "\n[profile] No OSD post-processor was used "
                   "(pass --osd-order >= 0 to enable OSD).\n";
    } else {
      osd_agg.report(stdout);
    }
  }

  return 0;
}
