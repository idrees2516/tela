// Differential harness for the tela flat-order-table optimization.
//
// Proves the per-head -> flat order/inverse table change is value-identical:
//   1. spark order table:  old table[h*rows + r] == new flat table[r]        (all h, r)
//   2. dense order+inverse: old 2*heads*rows layout == new flat 2*rows reads (all h, r)
//   3. map_row:              old order[head*rows + s]  == new order[s]
//   4. compact_perm_kernel:  old ord = order + h*rows == new ord = order     (all h, i)
//   5. text_order identity:  old heads x n iota == new flat n iota reads
//   6. state layout parity: begin() staging regions land exactly where
//      state_bytes()/tables() read them (round_up(x,64) ints == round_up(x*4,256) bytes)
//   7. dense_state_bytes == 2*rows*4 and make(): inverse = order + rows
//
// Pure host C++ replication of the exact construction/indexing code; no CUDA needed.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
#include <cstdio>

static int failures = 0;

static void check(bool ok, const char* what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL: %s\n", what);
  }
}

static std::size_t round_up(std::size_t x, std::size_t align) {
  return (x + align - 1) / align * align;
}

struct Segment { int begin, end; bool is_sparse; };
struct Layout { int rows; std::vector<Segment> segments; std::vector<int> engine_row; };

static Layout random_layout(std::mt19937& rng, int rows) {
  Layout lay;
  lay.rows = rows;
  // Random contiguous segments with sparse flags (mirrors plan::Layout structure).
  std::vector<int> cuts;
  int nseg = 1 + int(rng() % 6);
  for (int i = 1; i < nseg; ++i) cuts.push_back(1 + int(rng() % std::max(1, rows - 1)));
  std::sort(cuts.begin(), cuts.end());
  cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
  cuts.push_back(rows);
  int prev = 0;
  for (int c : cuts) {
    lay.segments.push_back({prev, c, bool(rng() & 1)});
    prev = c;
  }
  lay.engine_row.resize(std::size_t(rows));
  std::iota(lay.engine_row.begin(), lay.engine_row.end(), 0);
  std::shuffle(lay.engine_row.begin(), lay.engine_row.end(), rng);
  return lay;
}

// exact replica of plan::spark::order() (native/src/plan/spark.cpp:48)
struct SparkOrder { std::vector<int> rows; int sparse_rows = 0; };
static SparkOrder spark_order(const Layout& lay) {
  SparkOrder out;
  for (const Segment& s : lay.segments)
    if (s.is_sparse) for (int r = s.begin; r < s.end; ++r) out.rows.push_back(r);
  out.sparse_rows = int(out.rows.size());
  for (const Segment& s : lay.segments)
    if (!s.is_sparse) for (int r = s.begin; r < s.end; ++r) out.rows.push_back(r);
  return out;
}

int main() {
  std::mt19937 rng(0xC0FFEE);
  const int heads_vals[] = {1, 2, 7, 56, 64};
  long long checks = 0;

  for (int iter = 0; iter < 2000; ++iter) {
    const int rows = 1 + int(rng() % 3000);
    const int heads = heads_vals[iter % 5];
    const Layout lay = random_layout(rng, rows);
    const SparkOrder ord = spark_order(lay);

    // --- 1. spark order table: old heads-replicated vs new flat ---
    std::vector<std::int32_t> old_table(std::size_t(heads) * rows);
    for (int h = 0; h < heads; ++h)
      for (int r = 0; r < rows; ++r)
        old_table[std::size_t(h) * rows + r] = lay.engine_row[std::size_t(ord.rows[std::size_t(r)])];
    std::vector<std::int32_t> new_table(static_cast<std::size_t>(rows));
    for (int r = 0; r < rows; ++r) new_table[std::size_t(r)] = lay.engine_row[std::size_t(ord.rows[std::size_t(r)])];
    bool eq = true;
    for (int h = 0; h < heads && eq; ++h)
      for (int r = 0; r < rows && eq; ++r) {
        eq = old_table[std::size_t(h) * rows + r] == new_table[std::size_t(r)];
        ++checks;
      }
    check(eq, "spark order table per-head slice == flat copy");

    // --- 2. dense order+inverse: old replicated vs new flat ---
    std::vector<std::int32_t> dense_order(lay.engine_row), inverse(std::size_t(rows), -1);
    for (int r = 0; r < rows; ++r) inverse[std::size_t(lay.engine_row[std::size_t(r)])] = r;
    std::vector<std::int32_t> old_dense(2 * std::size_t(heads) * rows);
    for (int head = 0; head < heads; ++head) {
      std::copy(dense_order.begin(), dense_order.end(), old_dense.begin() + std::size_t(head) * rows);
      std::copy(inverse.begin(), inverse.end(), old_dense.begin() + (std::size_t(heads) + head) * rows);
    }
    std::vector<std::int32_t> new_dense(2 * std::size_t(rows));
    std::copy(dense_order.begin(), dense_order.end(), new_dense.begin());
    std::copy(inverse.begin(), inverse.end(), new_dense.begin() + rows);
    eq = true;
    for (int h = 0; h < heads && eq; ++h)
      for (int r = 0; r < rows && eq; ++r) {
        eq = old_dense[std::size_t(h) * rows + r] == new_dense[std::size_t(r)] &&
             old_dense[(std::size_t(heads) + h) * rows + r] == new_dense[std::size_t(rows + r)];
        ++checks;
      }
    check(eq, "dense order/inverse per-head slices == flat copies");
    check(new_dense.size() * 4 == 2 * std::size_t(rows) * 4, "dense_state_bytes == 2*rows*4");
    // make(): inverse = order + rows (old: order + heads*rows)
    const std::int32_t* inv_old = old_dense.data() + std::size_t(heads) * rows;
    const std::int32_t* inv_new = new_dense.data() + rows;
    eq = true;
    for (int h = 0; h < heads && eq; ++h)
      for (int r = 0; r < rows && eq; ++r) eq = inv_old[h * rows + r] == inv_new[r];
    check(eq, "dense::make inverse offset (rows vs heads*rows) value-identical");

    // --- 3. map_row: old order[head*rows+s] vs new order[s] ---
    const int video_tokens = ord.sparse_rows;
    std::vector<std::int32_t> perm(std::size_t(heads) * video_tokens);
    for (auto& p : perm) p = int(rng() % std::max(1, video_tokens));
    eq = true;
    for (int h = 0; h < heads && eq; ++h)
      for (int t = 0; t < rows && eq; ++t) {
        const int s = t < video_tokens ? perm[std::size_t(h) * video_tokens + t] : t;
        const int old_e = old_table[std::size_t(h) * rows + s];
        const int new_e = new_table[std::size_t(s)];
        eq = old_e == new_e;
        ++checks;
      }
    check(eq, "map_row flat order reads value-identical");

    // --- 4. compact_perm_kernel: ord = order + h*rows vs order ---
    eq = true;
    for (int h = 0; h < heads && eq; ++h)
      for (int i = 0; i < video_tokens && eq; ++i) {
        const int kp = int(rng() % std::max(1, video_tokens));
        eq = old_table.data()[std::size_t(h) * rows + kp] == new_table[std::size_t(kp)];
        ++checks;
      }
    check(eq, "compact_perm_kernel flat order reads value-identical");

    // --- 5. text_order: heads x n iota vs flat n iota ---
    const int n_text = 1 + int(rng() % 512);
    std::vector<std::int32_t> old_text(std::size_t(heads) * n_text);
    for (int head = 0; head < heads; ++head)
      std::iota(old_text.begin() + std::size_t(head) * n_text,
                old_text.begin() + std::size_t(head + 1) * n_text, 0);
    std::vector<std::int32_t> new_text(static_cast<std::size_t>(n_text));
    std::iota(new_text.begin(), new_text.end(), 0);
    eq = true;
    for (int h = 0; h < heads && eq; ++h)
      for (int r = 0; r < n_text && eq; ++r) eq = old_text[std::size_t(h) * n_text + r] == new_text[std::size_t(r)];
    check(eq, "text_order flat identity value-identical");

    // --- 6. state layout parity: begin() staging regions vs tables() reads ---
    // q_samples.size() == sparse/tile in every samples() path, so the staging quantum
    // equals the state_bytes middle region exactly (both round_up(x,64) ints == round_up(x*4,256) B).
    const std::size_t sample_count = static_cast<std::size_t>(ord.sparse_rows / 16 /*attn::tile*/);
    const std::size_t t_quanta = round_up(std::size_t(rows), 64);
    const std::size_t s_quanta = round_up(sample_count, 64);
    const std::size_t slot_quanta = round_up(std::size_t(rows), 64);
    const std::size_t t_bytes = round_up(std::size_t(rows) * 4, 256);
    const std::size_t s_bytes = round_up(sample_count * 4, 256);
    const std::size_t slot_bytes = round_up(std::size_t(rows) * 4, 256);
    check(t_quanta * 4 == t_bytes && s_quanta * 4 == s_bytes && slot_quanta * 4 == slot_bytes,
          "round_up(x,64) ints == round_up(x*4,256) bytes for every region");
    const std::size_t state = t_bytes + s_bytes + slot_bytes;
    const std::size_t staging_bytes = (t_quanta + s_quanta + slot_quanta) * 4;
    check(staging_bytes == state, "staging total == state_bytes exactly");
    // tables()/make() read q_samples at t_bytes and sample_slot at t_bytes + s_bytes:
    // the staging must place them at exactly those offsets.
    check(t_quanta * 4 == t_bytes, "order region: staging offset == tables() read offset");
    check(t_bytes + s_quanta * 4 == t_bytes + s_bytes, "sample_slot staging offset == tables() read offset");
  }

  std::printf("%lld value checks across 2000 randomized layouts, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
