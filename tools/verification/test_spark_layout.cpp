// Verifies the packed [table | q_samples | sample_slot] staging written by the rewritten
// tela plan::spark::begin() (native/src/plan/spark.cpp) lands each region exactly where the
// readers state_bytes()/tables()/make() compute it, for every (heads, rows, sparse, tile)
// shape -- including the active-samples path.
//
// Replicates: state_bytes(), tables()' offsets, make()'s q_samples offset, and the packing
// quanta from begin(), then round-trips a synthetic layout through the packer and asserts the
// reader views see the bytes each region was written with.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static std::size_t round_up_sz(std::size_t value, std::size_t multiple) {
  return (value + multiple - 1) / multiple * multiple;
}

static int failures = 0;
static void require(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL %s\n", what);
    ++failures;
  }
}

// The three reader-side offset formulas, verbatim from spark.cpp / make().
struct ReaderLayout {
  std::size_t t_bytes, s_bytes, state_bytes;
  std::size_t table_off = 0, samples_off, slot_off;
};
static ReaderLayout reader_layout(int heads, int rows, int sparse, int tile) {
  ReaderLayout l;
  l.t_bytes = round_up_sz(std::size_t(heads) * rows * sizeof(std::int32_t), 256);
  l.s_bytes = round_up_sz(std::size_t(sparse / tile) * sizeof(std::int32_t), 256);
  l.state_bytes = l.t_bytes + l.s_bytes + round_up_sz(std::size_t(rows) * sizeof(std::int32_t), 256);
  l.samples_off = l.t_bytes;                    // tables() and make()
  l.slot_off = l.t_bytes + l.s_bytes;            // tables()
  return l;
}

// The packer from the rewritten begin(): quanta in int32 units.
static void pack(const std::vector<std::int32_t>& table, const std::vector<std::int32_t>& q_samples,
                 const std::vector<std::int32_t>& sample_slot, int heads, int rows, std::vector<std::int32_t>& out) {
  const std::size_t t_quanta = round_up_sz(std::size_t(heads) * rows, 64);
  const std::size_t s_quanta = round_up_sz(q_samples.size(), 64);
  const std::size_t slot_quanta = round_up_sz(std::size_t(rows), 64);
  out.assign(t_quanta + s_quanta + slot_quanta, -1);
  std::memcpy(out.data(), table.data(), table.size() * sizeof(std::int32_t));
  std::memcpy(out.data() + t_quanta, q_samples.data(), q_samples.size() * sizeof(std::int32_t));
  std::memcpy(out.data() + t_quanta + s_quanta, sample_slot.data(), sample_slot.size() * sizeof(std::int32_t));
}

int main() {
  // tile = 64 (attn::tile), heads/rows/sparse swept over realistic shapes.
  const int tile = 64;
  const int shapes[][3] = {
      // {heads, rows, sparse}  (sparse must be a multiple of tile as hilbert/leaves require)
      {32, 8192, 8192},    {64, 12288, 12288}, {64, 24576, 24000}, {48, 30720, 28672},
      {64, 45056, 43008},  {96, 65536, 65024}, {32, 1024, 768},    {8, 256, 128},
      {64, 12288, 12288},  {40, 5000, 4096},   {16, 1, 64},        {64, 3, 64},
  };
  for (const auto& shape : shapes) {
    const int heads = shape[0], rows = shape[1], sparse = shape[2];
    const ReaderLayout rl = reader_layout(heads, rows, sparse, tile);

    // Synthetic payloads with region-identifiable bytes.
    std::vector<std::int32_t> table(std::size_t(heads) * rows);
    for (std::size_t i = 0; i < table.size(); ++i) table[i] = std::int32_t(0x5A000000 + i);
    const std::size_t sample_count = std::size_t(sparse / tile);  // both sample paths produce this
    std::vector<std::int32_t> q_samples(sample_count);
    for (std::size_t i = 0; i < q_samples.size(); ++i) q_samples[i] = std::int32_t(0x3C000000 + i);
    std::vector<std::int32_t> sample_slot(std::size_t(rows), -1);
    for (std::size_t i = 0; i < sample_slot.size(); ++i) sample_slot[i] = -1;
    for (std::size_t i = 0; i < sample_count; ++i) sample_slot[i % sample_slot.size()] = std::int32_t(i);

    std::vector<std::int32_t> staging;
    pack(table, q_samples, sample_slot, heads, rows, staging);

    // 1. The staging total is exactly the region state_bytes() reserves.
    require(staging.size() * sizeof(std::int32_t) == rl.state_bytes, "staging size == state_bytes");

    // 2. Each reader view lands on the region it was written for.
    const auto* base = reinterpret_cast<const char*>(staging.data());
    const auto* table_view = reinterpret_cast<const std::int32_t*>(base + rl.table_off);
    const auto* samples_view = reinterpret_cast<const std::int32_t*>(base + rl.samples_off);
    const auto* slot_view = reinterpret_cast<const std::int32_t*>(base + rl.slot_off);
    require(std::memcmp(table_view, table.data(), table.size() * sizeof(std::int32_t)) == 0, "table view bytes");
    require(std::memcmp(samples_view, q_samples.data(), q_samples.size() * sizeof(std::int32_t)) == 0,
            "q_samples view bytes");
    require(std::memcmp(slot_view, sample_slot.data(), sample_slot.size() * sizeof(std::int32_t)) == 0,
            "sample_slot view bytes");

    // 3. The identity round_up(N, 64) * 4 == round_up(N * 4, 256) holds for every region size,
    //    so quanta-based packing equals the byte-rounded offsets readers compute.
    for (std::size_t n : {std::size_t(0), std::size_t(1), std::size_t(63), std::size_t(64), std::size_t(65),
                          std::size_t(255), std::size_t(256), std::size_t(1000), std::size_t(12288),
                          std::size_t(45056), std::size_t(65536)}) {
      require(round_up_sz(n, 64) * 4 == round_up_sz(n * 4, 256), "quantum identity");
    }
  }

  // 4. Single copy covers the whole reserved region: the copy length equals state_bytes.
  {
    const ReaderLayout rl = reader_layout(64, 12288, 12288, tile);
    std::vector<std::int32_t> staging(round_up_sz(std::size_t(64) * 12288, 64) + round_up_sz(192, 64) +
                                      round_up_sz(12288, 64));
    require(staging.size() * sizeof(std::int32_t) == rl.state_bytes, "single copy covers state_bytes");
  }

  std::printf("%s: %d failures\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
