// CPU simulation of the arithmetic structure of rel_l1_accum_kernel (old FP64 scalar vs new
// float4 + FP32 pairwise) in tela native/src/plan/cache.cu, to verify the new reduction keeps
// the rel_l1 metric accurate enough for the TeaCache/TaylorSeer skip decision.
//
// The per-thread accumulation, tail handling, pairwise FP32->FP64 combine, and the block tree
// are replicated exactly as the CUDA source does them, on true IEEE fp32/fp64 hardware ops.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static constexpr int k_block = 256;              // threads per block (as launched)
static constexpr int k_grid = 256;                // max blocks (as launched)

struct Sums {
  double diff = 0.0, ref = 0.0;
};

// ---- old kernel: per-thread FP64 accumulation over the grid-stride element loop ------------
static Sums sim_old(const float* curr, const float* prev, std::size_t count) {
  std::vector<std::vector<Sums>> per_block(std::min<std::size_t>(k_grid, (count + k_block - 1) / k_block),
                                          std::vector<Sums>(k_block));
  const std::size_t grid = per_block.size();
  for (std::size_t b = 0; b < grid; ++b)
    for (int t = 0; t < k_block; ++t) {
      const std::size_t tid = b * k_block + t, stride = grid * k_block;
      double d = 0.0, r = 0.0;
      for (std::size_t i = tid; i < count; i += stride) {
        const double p = double(prev[i]);
        d += std::fabs(double(curr[i]) - p);
        r += std::fabs(p);
      }
      per_block[b][t] = {d, r};
    }
  // Block tree: for (w = 128; w > 0; w >>= 1) s[t] += s[t + w]
  std::vector<Sums> block_sums(grid);
  for (std::size_t b = 0; b < grid; ++b) {
    std::vector<double> sd(k_block), sr(k_block);
    for (int t = 0; t < k_block; ++t) sd[t] = per_block[b][t].diff, sr[t] = per_block[b][t].ref;
    for (int w = k_block / 2; w > 0; w >>= 1)
      for (int t = 0; t < w; ++t) sd[t] += sd[t + w], sr[t] += sr[t + w];
    block_sums[b] = {sd[0], sr[0]};
  }
  Sums out{0.0, 0.0};
  for (const Sums& s : block_sums) out.diff += s.diff, out.ref += s.ref;
  return out;
}

// ---- new kernel: float4 vectorized + FP32 pairwise partials, FP64 combine --------------------
static Sums sim_new(const float* curr, const float* prev, std::size_t count) {
  const std::size_t grid = std::min<std::size_t>(k_grid, (count + k_block - 1) / k_block);
  std::vector<std::vector<Sums>> per_block(grid, std::vector<Sums>(k_block));
  for (std::size_t b = 0; b < grid; ++b)
    for (int t = 0; t < k_block; ++t) {
      const std::size_t tid = b * k_block + t, stride = grid * k_block;
      float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
      float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
      const std::size_t groups = count >> 2;
      for (std::size_t g = tid; g < groups; g += stride) {
        const float cx = curr[4 * g + 0], cy = curr[4 * g + 1], cz = curr[4 * g + 2], cw = curr[4 * g + 3];
        const float px = prev[4 * g + 0], py = prev[4 * g + 1], pz = prev[4 * g + 2], pw = prev[4 * g + 3];
        d0 += std::fabs(cx - px), d1 += std::fabs(cy - py);
        d2 += std::fabs(cz - pz), d3 += std::fabs(cw - pw);
        r0 += std::fabs(px), r1 += std::fabs(py);
        r2 += std::fabs(pz), r3 += std::fabs(pw);
      }
      for (std::size_t i = (groups << 2) + tid; i < count; i += stride) {
        const float p = prev[i];
        d0 += std::fabs(curr[i] - p);
        r0 += std::fabs(p);
      }
      const double d = double(double(d0 + d1) + double(d2 + d3));
      const double r = double(double(r0 + r1) + double(r2 + r3));
      per_block[b][t] = {d, r};
    }
  std::vector<Sums> block_sums(grid);
  for (std::size_t b = 0; b < grid; ++b) {
    std::vector<double> sd(k_block), sr(k_block);
    for (int t = 0; t < k_block; ++t) sd[t] = per_block[b][t].diff, sr[t] = per_block[b][t].ref;
    for (int w = k_block / 2; w > 0; w >>= 1)
      for (int t = 0; t < w; ++t) sd[t] += sd[t + w], sr[t] += sr[t + w];
    block_sums[b] = {sd[0], sr[0]};
  }
  Sums out{0.0, 0.0};
  for (const Sums& s : block_sums) out.diff += s.diff, out.ref += s.ref;
  return out;
}

// ---- exact reference (80-bit long double) ----------------------------------------------------
static Sums sim_exact(const float* curr, const float* prev, std::size_t count) {
  long double d = 0.0L, r = 0.0L;
  for (std::size_t i = 0; i < count; ++i) {
    const long double p = (long double)prev[i];
    d += std::fabs((long double)curr[i] - p);
    r += std::fabs(p);
  }
  return {double(d), double(r)};
}

static int failures = 0;

static void check(const std::vector<float>& curr, const std::vector<float>& prev, const char* tag) {
  const std::size_t count = curr.size();
  const Sums old_s = sim_old(curr.data(), prev.data(), count);
  const Sums new_s = sim_new(curr.data(), prev.data(), count);
  const Sums exact = sim_exact(curr.data(), prev.data(), count);
  const double ro = old_s.diff / (old_s.ref + 1e-8);
  const double rn = new_s.diff / (new_s.ref + 1e-8);
  const double re = exact.diff / (exact.ref + 1e-8);
  const double err_old = std::fabs(ro - re), err_new = std::fabs(rn - re);
  // The skip decision compares rel_l1 against tea_threshold (default granularity ~0.01-0.15).
  // A 1e-5 relative-metric error is orders of magnitude below any decision margin that matters.
  const double bar = 1e-5;
  std::printf("%-16s count=%9zu  rel_l1 ref=%.9f  old err=%.2e  new err=%.2e  %s\n", tag, count, re, err_old,
              err_new, err_new <= bar ? "ok" : "OVER BAR");
  if (err_new > bar) ++failures;
  // Decision-boundary agreement: at a typical tea threshold the old/new skip decisions must
  // match whenever the metric is not within epsilon of the threshold itself.
  for (double thresh : {0.02, 0.05, 0.10, 0.15}) {
    if (std::fabs(ro - thresh) > 1e-4 && std::fabs(rn - thresh) > 1e-4) {
      const bool skip_old = ro <= thresh, skip_new = rn <= thresh;
      if (skip_old != skip_new) {
        std::printf("  DECISION FLIP at thresh=%.3f (old=%.9f new=%.9f)\n", thresh, ro, rn);
        ++failures;
      }
    }
  }
}

int main() {
  std::mt19937 rng(20261219);
  auto gen = [&](auto&& dist) { return dist(rng); };

  // 1. Typical latent noise steps: N(0, 1) vs N(0, 1) (rel_l1 ~ 1.4).
  {
    std::normal_distribution<float> n(0.f, 1.f);
    std::vector<float> a(1 << 22), b(1 << 22);
    for (float& v : a) v = n(rng);
    for (float& v : b) v = n(rng);
    check(a, b, "normal");
  }
  // 2. Near-identical steps (rel_l1 ~ 1e-3): the actual skip regime.
  {
    std::normal_distribution<float> n(0.f, 1.f);
    std::vector<float> b(1 << 22), a(1 << 22);
    for (float& v : b) v = n(rng);
    std::normal_distribution<float> dn(0.f, 5e-4f);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = b[i] + dn(rng);
    check(a, b, "near-skip");
  }
  // 3. Large dynamic range mix (worst FP32 cancellation-free but wide magnitudes).
  {
    std::vector<float> a(1 << 21), b(1 << 21);
    for (std::size_t i = 0; i < a.size(); ++i) {
      const float scale = (i % 512 == 0) ? 1e5f : ((i % 64 == 0) ? 1e-5f : 1.f);
      a[i] = scale * std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
      b[i] = scale * std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
    }
    check(a, b, "wide-range");
  }
  // 4. Constant + zeros (degenerate denominator).
  {
    std::vector<float> a(1 << 20, 0.5f), b(1 << 20, 0.5f);
    for (std::size_t i = 0; i < a.size(); i += 97) a[i] = 0.f;
    check(a, b, "const-zeros");
  }
  // 5. Odd counts exercising the vectorized tail (count % 4 != 0), plus tiny counts.
  {
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (std::size_t count : {std::size_t(3), std::size_t(5), std::size_t(127), std::size_t(1021),
                              std::size_t(65539), std::size_t(1 << 20) + 3}) {
      std::vector<float> a(count), b(count);
      for (std::size_t i = 0; i < count; ++i) a[i] = u(rng), b[i] = u(rng);
      check(a, b, "odd-count");
    }
  }
  // 6. Audio-scale counts (audio_floats is typically ~10^5-10^6).
  {
    std::normal_distribution<float> n(0.f, 0.1f);
    const std::size_t count = 261120;  // 242 audio rows x 1080
    std::vector<float> a(count), b(count);
    for (std::size_t i = 0; i < count; ++i) a[i] = n(rng), b[i] = n(rng);
    check(a, b, "audio-scale");
  }

  std::printf("%s: %d failures\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
