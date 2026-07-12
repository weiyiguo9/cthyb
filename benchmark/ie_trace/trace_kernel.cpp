#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <triqs/operators/many_body_operator.hpp>

#include <triqs_cthyb/configuration.hpp>
#include <triqs_cthyb/impurity_trace.hpp>
#include <triqs_cthyb/types.hpp>

namespace {

using clock_type = std::chrono::steady_clock;
using request_t  = triqs_cthyb::impurity_trace::single_replacement_request;
using result_t   = std::vector<triqs_cthyb::h_scalar_t>;

constexpr int n_quartets        = 24;
constexpr int n_nodes           = 4 * n_quartets;
constexpr int timing_iterations = 3;
constexpr double tolerance      = 1.e-11;
constexpr double speedup_gate   = 2.0;

struct fixture {
  static triqs::operators::many_body_operator_real make_hamiltonian() {
    using namespace triqs::operators;
    many_body_operator_real result;
    result += -0.2 * (n("up", 0) + n("dn", 0)) + 1.3 * n("up", 0) * n("dn", 0);
    result += 0.17 * (c_dag("up", 0) * c("dn", 0) + c_dag("dn", 0) * c("up", 0));
    return result;
  }

  static constexpr double beta = 2.0;
  triqs_cthyb::gf_struct_t gf_struct{{"up", 1}, {"dn", 1}};
  triqs::hilbert_space::fundamental_operator_set fops{gf_struct};
  triqs_cthyb::atom_diag atom_diag{make_hamiltonian(), fops};
  triqs_cthyb::impurity_trace trace;
  std::vector<request_t> requests;

  fixture() : trace(beta, atom_diag, nullptr, true) {
    using namespace triqs::operators;

    auto linear_up = fops[{"up", 0}];
    auto linear_dn = fops[{"dn", 0}];
    triqs_cthyb::op_desc cdag_up{0, 0, true, linear_up};
    triqs_cthyb::op_desc cdag_dn{1, 0, true, linear_dn};
    triqs_cthyb::op_desc c_up{0, 0, false, linear_up};
    triqs_cthyb::op_desc c_dn{1, 0, false, linear_dn};
    auto replacement = trace.attach_aux_operator(0.25 * c("dn", 0) + n("up", 0) * c("dn", 0));

    triqs_cthyb::time_segment time_segment(beta);
    for (int quartet = 0; quartet < n_quartets; ++quartet) {
      std::array<triqs_cthyb::op_desc, 4> operators{cdag_up, cdag_dn, c_dn, c_up};
      for (int offset = 0; offset < 4; ++offset) {
        int index = 4 * quartet + offset;
        auto tau  = time_segment.make_time_pt(beta * double(index + 1) / double(n_nodes + 1));
        trace.try_insert(tau, operators[offset]);
        trace.confirm_insert();
        if (offset == 2) requests.push_back({tau, replacement});
      }
    }

    auto [weight, reweighting] = trace.compute();
    if (!triqs_cthyb::isfinite(weight * reweighting))
      throw std::runtime_error("fixed high-order configuration has a non-finite trace");
  }
};

int parse_repetitions(int argc, char **argv) {
  int repetitions = 7;
  for (int i = 1; i < argc; ++i) {
    std::string argument = argv[i];
    if (argument == "--help") {
      std::cout << "usage: trace_kernel [--repetitions N]\n";
      std::exit(0);
    }
    if (argument != "--repetitions" || i + 1 == argc) throw std::invalid_argument("expected --repetitions N");
    repetitions = std::stoi(argv[++i]);
  }
  if (repetitions < 5) throw std::invalid_argument("--repetitions must be at least 5");
  return repetitions;
}

result_t evaluate_oracle(fixture &input) {
  result_t result;
  result.reserve(input.requests.size());
  for (auto const &request : input.requests) {
    input.trace.try_replace(request.key, request.replacement);
    try {
      auto [weight, reweighting] = input.trace.compute();
      result.push_back(weight * reweighting);
    } catch (...) {
      input.trace.cancel_replace();
      throw;
    }
    input.trace.cancel_replace();
  }
  return result;
}

result_t evaluate_batch(fixture &input) { return input.trace.compute_single_replacement_traces(input.requests); }

double assert_close(result_t const &oracle, result_t const &batch) {
  if (oracle.size() != batch.size()) throw std::runtime_error("oracle and batch result sizes differ");
  double max_scaled_error = 0.0;
  for (std::size_t i = 0; i < oracle.size(); ++i) {
    double scale        = std::max(1.0, std::abs(oracle[i]));
    double scaled_error = std::abs(batch[i] - oracle[i]) / scale;
    max_scaled_error    = std::max(max_scaled_error, scaled_error);
    if (scaled_error > tolerance)
      throw std::runtime_error("batch result disagrees with the path-only single-key oracle at request " + std::to_string(i));
  }
  return max_scaled_error;
}

template <typename Function> std::pair<double, double> time_average(Function &&function) {
  double checksum = 0.0;
  auto started    = clock_type::now();
  for (int iteration = 0; iteration < timing_iterations; ++iteration)
    for (auto const &value : function()) checksum += std::abs(value);
  auto elapsed = std::chrono::duration<double>(clock_type::now() - started).count();
  return {elapsed / timing_iterations, checksum};
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  auto middle = values.size() / 2;
  if (values.size() % 2 == 1) return values[middle];
  return 0.5 * (values[middle - 1] + values[middle]);
}

} // namespace

int main(int argc, char **argv) {
  try {
    int repetitions = parse_repetitions(argc, argv);
    fixture input;

    auto oracle_reference = evaluate_oracle(input);
    auto batch_reference  = evaluate_batch(input);
    double max_error      = assert_close(oracle_reference, batch_reference);
    std::cout << std::setprecision(17)
              << "{\"event\":\"validation\",\"nodes\":" << n_nodes << ",\"requests\":" << input.requests.size()
              << ",\"relative_tolerance\":" << tolerance << ",\"max_scaled_error\":" << max_error << "}\n";

    std::vector<double> speedups;
    double total_checksum = 0.0;
    for (int repetition = 0; repetition < repetitions; ++repetition) {
      std::pair<double, double> oracle_timing;
      std::pair<double, double> batch_timing;
      if (repetition % 2 == 0) {
        oracle_timing = time_average([&] { return evaluate_oracle(input); });
        batch_timing  = time_average([&] { return evaluate_batch(input); });
      } else {
        batch_timing  = time_average([&] { return evaluate_batch(input); });
        oracle_timing = time_average([&] { return evaluate_oracle(input); });
      }
      assert_close(evaluate_oracle(input), evaluate_batch(input));
      double speedup = oracle_timing.first / batch_timing.first;
      speedups.push_back(speedup);
      total_checksum += oracle_timing.second + batch_timing.second;
      std::cout << "{\"event\":\"timing\",\"repetition\":" << repetition << ",\"oracle_seconds\":" << oracle_timing.first
                << ",\"batch_seconds\":" << batch_timing.first << ",\"speedup\":" << speedup << "}\n";
    }

    double median_speedup = median(speedups);
    bool passed           = median_speedup >= speedup_gate;
    std::cout << "{\"event\":\"summary\",\"repetitions\":" << repetitions
              << ",\"timing_iterations\":" << timing_iterations << ",\"median_speedup\":" << median_speedup
              << ",\"gate\":" << speedup_gate << ",\"pass\":" << (passed ? "true" : "false")
              << ",\"checksum\":" << total_checksum << "}\n";
    return passed ? 0 : 2;
  } catch (std::exception const &error) {
    std::cerr << "{\"event\":\"error\",\"message\":\"" << error.what() << "\"}\n";
    return 1;
  }
}
