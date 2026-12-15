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
#include <limits>
#include <nlohmann/json.hpp>
#include <random>
#include <sstream>
#include <thread>
#include <vector>

#include "bp/multi_pass_bp_decoder.h"
#include "bp/osd_post_processor.h"
#include "bp/tesseract_bp_decoder.h"
#include "common.h"
#include "stim.h"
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

  size_t max_iter = DEFAULT_MAX_ITER;
  size_t num_threads = 1;
  double normalization_factor = DEFAULT_NORMALIZATION_FACTOR;
  int osd_order = DEFAULT_OSD_ORDER;
  int osd_weight = DEFAULT_OSD_WEIGHT;
  bool fast = false;
  bool use_batched_bp = true;
  bool random_schedule = DEFAULT_RANDOM_SCHEDULE;
  double osd_truncation_factor = DEFAULT_OSD_TRUNCATION_FACTOR;
  bool profile = false;
  bool multipass = DEFAULT_MULTIPASS;
  bool multipass_explicit_false = false;
  MultipassDecomposition multipass_decomposition = MultipassDecomposition::kBasis;
  size_t num_passes = DEFAULT_NUM_PASSES;
  bool multipass_soft_reweight = false;
  std::string bp_mode_str = "full";

  // BP and OSD configuration flags
  bool bp_simd_batch = true;
  bool bp_compaction = false;
  bool bp_merge_duplicates = true;
  bool bp_serial_schedule = true;
  BpReweightMode bp_reweight_mode = DEFAULT_BP_REWEIGHT_MODE;
  bool osd_early_exit = true;
  bool osd_col_truncation = true;
  bool osd_partial_sort = true;
  bool osd_cluster_decompose = false;
  bool osd_bitpack = true;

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
    if (multipass_decomposition == MultipassDecomposition::kBasisAndFlag &&
        (multipass_explicit_false || !multipass)) {
      throw std::invalid_argument(
          "--multipass-decomposition basis-and-flag cannot be combined with --no-multipass.");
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
    params.use_soft_reweighting = (bp_reweight_mode == BpReweightMode::kSoft ||
                                   bp_reweight_mode == BpReweightMode::kSoftLlr ||
                                   bp_reweight_mode == BpReweightMode::kSoftLlrPure);
    params.bp_mode =
        (bp_mode_str == "wavefront" && !random_schedule) ? BpMode::kWavefront : BpMode::kFull;

    params.bp_simd_batch = bp_simd_batch;
    params.bp_compaction = bp_compaction;
    params.bp_merge_duplicates = bp_merge_duplicates;
    params.bp_serial_schedule = bp_serial_schedule;
    params.bp_reweight_mode = bp_reweight_mode;
    params.osd_early_exit = osd_early_exit;
    params.osd_col_truncation = osd_col_truncation;
    params.osd_partial_sort = osd_partial_sort;
    params.osd_cluster_decompose = osd_cluster_decompose;
    params.osd_bitpack = osd_bitpack;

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
            if (t.is_relative_detector_id())
              det_targets.push_back(t.val());
            else if (t.is_observable_id())
              obs_targets.push_back(t.val());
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

// BPParams stores these as float; printing the widened double would record e.g. 1.2f as
// 1.2000000476837158, so round-trip through the shortest float decimal form instead.
static double float_param_for_json(float x) {
  std::ostringstream ss;
  ss << std::setprecision(std::numeric_limits<float>::digits10) << x;
  return std::stod(ss.str());
}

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

  program.add_argument("--max-iter").default_value(DEFAULT_MAX_ITER).store_into(args.max_iter);
  program.add_argument("--normalization-factor")
      .default_value(static_cast<double>(DEFAULT_NORMALIZATION_FACTOR))
      .store_into(args.normalization_factor);
  program.add_argument("--osd-order")
      .help("OSD order (negative disables OSD in monolithic mode)")
      .default_value(DEFAULT_OSD_ORDER)
      .store_into(args.osd_order);
  program.add_argument("--osd-weight")
      .default_value(DEFAULT_OSD_WEIGHT)
      .store_into(args.osd_weight);
  program.add_argument("--osd-truncation-factor")
      .help(
          "Multiplier bounding the number of columns in the dense OSD Gaussian elimination matrix "
          "to this factor times the number of checks M in the decoding graph (e.g. 1.2 keeps at "
          "most 1.2*M columns). Only applies with --osd-col-truncation. Use 0.0 to disable "
          "truncation.")
      .default_value(static_cast<double>(DEFAULT_OSD_TRUNCATION_FACTOR))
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
      .help(
          "Enable 2-stage screening and unconverged survivor compaction in BP (default: disabled)")
      .flag()
      .action([&args](const std::string&) { args.bp_compaction = true; });
  program.add_argument("--no-bp-compaction")
      .help("Disable 2-stage survivor compaction in BP (run all max_iter on uncompacted batch)")
      .flag()
      .action([&args](const std::string&) { args.bp_compaction = false; });
  program.add_argument("--multipass")
      .help("Enable Multi-Pass Shattered BP decoding (default: disabled)")
      .flag()
      .action([&args](const std::string&) {
        args.multipass = true;
        args.multipass_explicit_false = false;
      });
  program.add_argument("--no-multipass")
      .help("Disable Multi-Pass Shattered BP decoding (use monolithic Tanner graph, default)")
      .flag()
      .action([&args](const std::string&) {
        args.multipass = false;
        args.multipass_explicit_false = true;
      });
  program.add_argument("--multipass-decomposition", "--multipass_decomposition")
      .help(
          "Multi-pass detector decomposition: basis (default) or basis-and-flag "
          "(partitions detectors into disjoint (measure_basis, is_flag) passes with two-sided "
          "flag conditioning; implies --multipass)")
      .default_value(std::string("basis"))
      .action([&args](const std::string& val) {
        args.multipass_decomposition = parse_multipass_decomposition(val);
        if (args.multipass_decomposition == MultipassDecomposition::kBasisAndFlag) {
          args.multipass = true;
        }
      });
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
      .help(
          "Use randomized check node permutation in serial BP to prevent trapping sets (default: "
          "enabled)")
      .flag()
      .action([&args](const std::string&) { args.random_schedule = true; });
  program.add_argument("--no-random-schedule")
      .help(
          "Disable randomized check node permutation in serial BP (alias for --no-bp-random-order)")
      .flag()
      .action([&args](const std::string&) { args.random_schedule = false; });
  program.add_argument("--num-passes")
      .help("Number of passes in Multi-Pass BP (default: 2)")
      .default_value(DEFAULT_NUM_PASSES)
      .store_into(args.num_passes);
  program.add_argument("--bp-reweight")
      .help(
          "Cross-pass LLR reweighting mode: hard (100%, default), "
          "soft (75/25 blend), soft_llr (hybrid OSD+BP LLR), "
          "soft_llr_pure (pure BP LLR, no OSD), or none")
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
      .help(
          "Enable soft (75% conditional / 25% prior) cross-pass LLR reweighting (default: "
          "disabled)")
      .flag()
      .action([&args](const std::string&) {
        args.bp_reweight_mode = BpReweightMode::kSoft;
        args.multipass_soft_reweight = true;
      });
  program.add_argument("--no-bp-soft-reweight")
      .help("Disable soft cross-pass LLR reweighting (use hard replacement, default)")
      .flag()
      .action([&args](const std::string&) {
        args.bp_reweight_mode = BpReweightMode::kHard;
        args.multipass_soft_reweight = false;
      });
  program.add_argument("--multipass-soft-reweight")
      .help("Use soft LLR reweighting across passes (disabled by default)")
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
  program.add_argument("--osd-cluster-decompose")
      .help(
          "Enable cluster-decomposed local residual OSD for large DEMs (>1024 checks, default: "
          "disabled)")
      .flag()
      .action([&args](const std::string&) { args.osd_cluster_decompose = true; });
  program.add_argument("--no-osd-cluster-decompose")
      .help("Disable cluster-decomposed local residual OSD")
      .flag()
      .action([&args](const std::string&) { args.osd_cluster_decompose = false; });
  program.add_argument("--osd-bitpack")
      .help("Use bit-packed stim::simd_bits in OSD RREF and combination search (default: enabled)")
      .flag()
      .action([&args](const std::string&) { args.osd_bitpack = true; });
  program.add_argument("--no-osd-bitpack")
      .help("Disable OSD bit-packing (use unpacked uint8_t vectors for RREF and OSD-CS)")
      .flag()
      .action([&args](const std::string&) { args.osd_bitpack = false; });
  program.add_argument("--bp-mode")
      .help("BP execution mode: full or wavefront (default: full)")
      .default_value(std::string("full"))
      .store_into(args.bp_mode_str);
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

  MultiPassBpConfig mp_config;
  mp_config.params = params;
  mp_config.num_passes = args.num_passes;
  mp_config.soft_reweight = args.multipass_soft_reweight;
  mp_config.multipass_decomposition = args.multipass_decomposition;

  const size_t total_shots = shots.size();
  const size_t num_observables = dem.count_observables();
  const bool has_obs = args.has_observables();
  std::atomic<size_t> num_errors(0);
  std::atomic<size_t> num_discards(0);
  std::atomic<double> total_time_seconds(0);
  std::atomic<size_t> processed_shots(0);

  const auto start_global_time = std::chrono::high_resolution_clock::now();
  const size_t target_batches = std::max<size_t>(1, args.num_threads * 4);
  const size_t dynamic_chunk =
      ((total_shots + target_batches - 1) / target_batches + 15) & ~size_t(15);
  const size_t batch_size = args.use_batched_bp ? std::clamp<size_t>(dynamic_chunk, 16, 256) : 1;
  const size_t num_batches = (total_shots + batch_size - 1) / batch_size;
  const size_t print_stride = args.use_batched_bp ? 1024 : 100;
  std::vector<std::vector<std::vector<uint8_t>>> all_predictions(num_batches);
  std::vector<double> batch_time_seconds(num_batches);

  parallel_for_shots_in_order(
      num_batches, args.num_threads,
      [&](size_t thread_idx, size_t batch_idx) {
        if (args.multipass) {
          if (!mp_decoders[thread_idx]) {
            mp_decoders[thread_idx] = std::make_unique<MultiPassBpDecoder>(dem, mp_config);
          }
        } else if (!decoders[thread_idx]) {
          decoders[thread_idx] = std::make_unique<TesseractBpDecoder>(dem, params);
          if (args.osd_order >= 0) {
            pps[thread_idx] = decoders[thread_idx]->create_post_processor();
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
        if (args.multipass) {
          all_predictions[batch_idx] = mp_decoders[thread_idx]->decode_batch(batch_syndromes);
        } else {
          all_predictions[batch_idx] =
              decoders[thread_idx]->decode_batch(batch_syndromes, pps[thread_idx]);
        }
        auto stop_batch = std::chrono::high_resolution_clock::now();
        batch_time_seconds[batch_idx] =
            std::chrono::duration_cast<std::chrono::microseconds>(stop_batch - start_batch)
                .count() /
            1e6;
      },
      [&](size_t batch_idx) {
        total_time_seconds = total_time_seconds + batch_time_seconds[batch_idx];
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
  if (args.osd_order >= 0) {
    decoder_name += "+osd";
  }

  BpDecodeProfile dagg;
  OsdProfile osd_agg;
  if (args.multipass) {
    for (const auto& d : mp_decoders) {
      if (d) {
        dagg.merge(d->profile());
        osd_agg.merge(d->osd_profile());
      }
    }
  } else {
    for (const auto& d : decoders) {
      if (d) dagg.merge(d->profile());
    }
    for (const auto& pp : pps) {
      if (pp) osd_agg.merge(pp->profile());
    }
  }
  const size_t bp_converged_shots = dagg.num_converged;
  const size_t osd_shots =
      (dagg.num_shots >= dagg.num_converged) ? (dagg.num_shots - dagg.num_converged) : 0;

  std::string reweight_str = "hard";
  if (args.bp_reweight_mode == BpReweightMode::kSoft)
    reweight_str = "soft";
  else if (args.bp_reweight_mode == BpReweightMode::kSoftLlr)
    reweight_str = "soft_llr";
  else if (args.bp_reweight_mode == BpReweightMode::kNone)
    reweight_str = "none";
  else if (args.bp_reweight_mode == BpReweightMode::kSoftLlrPure)
    reweight_str = "soft_llr_pure";

  if (!args.stats_out_fname.empty()) {
    const char* bp_mode_effective = (params.bp_mode == BpMode::kWavefront) ? "wavefront" : "full";
    nlohmann::json config_json = {
        {"multipass", args.multipass},
        {"multipass_decomposition", multipass_decomposition_name(args.multipass_decomposition)},
        {"num_passes", args.num_passes},
        {"max_iter", params.max_iter},
        {"normalization_factor", float_param_for_json(params.normalization_factor)},
        {"stop_at_convergence", params.stop_at_convergence},
        {"random_seed", params.random_seed},
        {"bp_mode", bp_mode_effective},
        {"bp_mode_requested", args.bp_mode_str},
        {"bp_simd_batch", params.bp_simd_batch},
        {"bp_compaction", params.bp_compaction},
        {"bp_merge_duplicates", params.bp_merge_duplicates},
        {"bp_serial_schedule", params.bp_serial_schedule},
        {"bp_random_order", params.random_schedule},
        {"bp_reweight_mode", reweight_str},
        {"osd_early_exit", params.osd_early_exit},
        {"osd_col_truncation", params.osd_col_truncation},
        {"osd_partial_sort", params.osd_partial_sort},
        {"osd_truncation_factor", float_param_for_json(params.osd_truncation_factor)},
        {"osd_cluster_decompose", params.osd_cluster_decompose},
        {"osd_bitpack", params.osd_bitpack},
        {"osd_order", params.osd_order},
        {"osd_weight", params.osd_weight},
        {"fast", args.fast},
        {"num_threads", args.num_threads},
        {"sample_seed", args.sample_seed},
    };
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
        {"bp_converged_shots", bp_converged_shots},
        {"osd_shots", osd_shots},
        {"osd_calls", osd_agg.num_calls},
        {"t_osd_total", osd_agg.t_total},
        {"t_osd_sort", osd_agg.t_sort},
        {"t_osd_matrix_build", osd_agg.t_matrix_build},
        {"t_osd_elimination", osd_agg.t_elimination},
        {"t_osd_solution", osd_agg.t_solution},
        {"osd_cols_processed", osd_agg.sum_cols_processed},
        {"osd_pivots_found", osd_agg.sum_pivots_found},
        {"t_bp", dagg.t_bp},
        {"t_post", dagg.t_post},
        {"t_construct", dagg.t_construct},
        {"t_deinterleave", dagg.t_deinterleave},
        {"config", config_json},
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
