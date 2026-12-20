// Differential equivalence + validity + performance test for the arena::pack_slots
// sorted-event-sweep rewrite in tela native/src/core/arena.cpp.
//
// old_pack_slots: verbatim reference from git HEAD (rival-scan + per-slot sort).
// new_pack_slots: verbatim copy of the new implementation in the working tree.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace tela {
struct Slot {
  std::size_t bytes = 0;
  int first = 0, last = 0;
};
struct Placement {
  std::vector<std::size_t> offsets;
  std::size_t peak = 0;
};
constexpr bool is_pow2(std::size_t value) noexcept { return value != 0 && (value & (value - 1)) == 0; }
}  // namespace tela

using tela::Placement;
using tela::Slot;

static bool is_overlapping(const Slot& a, const Slot& b) { return a.first <= b.last && b.first <= a.last; }

// ---------------------------------------------------------------- old (reference, git HEAD)
namespace old_impl {
Placement pack_slots(std::span<const Slot> slots, std::size_t align_bytes) {
  if (!tela::is_pow2(align_bytes))
    throw std::invalid_argument("arena::pack_slots: alignment must be a power of two");
  for (const Slot& slot : slots)
    if (slot.first > slot.last) throw std::invalid_argument("arena::pack_slots: a slot ends before it starts");

  auto align_checked = [&](std::size_t value) {
    if (value > std::numeric_limits<std::size_t>::max() - (align_bytes - 1))
      throw std::overflow_error("arena::pack_slots: offset overflow");
    return (value + (align_bytes - 1)) & ~(align_bytes - 1);
  };

  std::vector<std::size_t> order(slots.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return slots[a].bytes != slots[b].bytes ? slots[a].bytes > slots[b].bytes : slots[a].first < slots[b].first;
  });

  Placement result;
  result.offsets.assign(slots.size(), 0);
  std::vector<std::size_t> placed;
  placed.reserve(slots.size());
  std::vector<std::size_t> rivals;
  rivals.reserve(slots.size());
  for (std::size_t i : order) {
    rivals.clear();
    for (std::size_t j : placed)
      if (is_overlapping(slots[i], slots[j])) rivals.push_back(j);
    std::sort(rivals.begin(), rivals.end(),
              [&](std::size_t a, std::size_t b) { return result.offsets[a] < result.offsets[b]; });
    std::size_t offset = 0;
    for (std::size_t j : rivals) {
      const std::size_t aligned = align_checked(offset);
      if (slots[i].bytes <= result.offsets[j] && aligned <= result.offsets[j] - slots[i].bytes) break;
      offset = std::max(offset, result.offsets[j] + slots[j].bytes);
    }
    offset = align_checked(offset);
    if (slots[i].bytes > std::numeric_limits<std::size_t>::max() - offset)
      throw std::overflow_error("arena::pack_slots: size overflow");
    result.offsets[i] = offset;
    result.peak = std::max(result.peak, offset + slots[i].bytes);
    placed.push_back(i);
  }
  return result;
}
}  // namespace old_impl

// ---------------------------------------------------------------- new (working tree)
namespace new_impl {
Placement pack_slots(std::span<const Slot> slots, std::size_t align_bytes) {
  if (!tela::is_pow2(align_bytes))
    throw std::invalid_argument("arena::pack_slots: alignment must be a power of two");
  for (const Slot& slot : slots)
    if (slot.first > slot.last) throw std::invalid_argument("arena::pack_slots: a slot ends before it starts");

  auto align_checked = [&](std::size_t value) {
    if (value > std::numeric_limits<std::size_t>::max() - (align_bytes - 1))
      throw std::overflow_error("arena::pack_slots: offset overflow");
    return (value + (align_bytes - 1)) & ~(align_bytes - 1);
  };

  std::vector<std::size_t> order(slots.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return slots[a].bytes != slots[b].bytes ? slots[a].bytes > slots[b].bytes : slots[a].first < slots[b].first;
  });

  Placement result;
  result.offsets.assign(slots.size(), 0);
  // Sorted-event sweep: `placed` is kept sorted by offset, so placing a slot walks the offset
  // axis exactly once and skips non-overlapping lifetimes in O(1). This replaces the previous
  // O(n^2 log n) rival scan, which materialized a rivals vector and re-sorted it by offset for
  // every slot. The walk is order-equivalent: rivals appear in the same offset order, and the
  // break condition depends only on the rival's offset, so ties cannot change the outcome.
  const auto by_offset = [&](std::size_t a, std::size_t b) { return result.offsets[a] < result.offsets[b]; };
  std::vector<std::size_t> placed;
  placed.reserve(slots.size());
  for (std::size_t i : order) {
    std::size_t offset = 0;
    for (std::size_t j : placed) {
      if (!is_overlapping(slots[i], slots[j])) continue;
      const std::size_t aligned = align_checked(offset);
      if (slots[i].bytes <= result.offsets[j] && aligned <= result.offsets[j] - slots[i].bytes) break;
      offset = std::max(offset, result.offsets[j] + slots[j].bytes);
    }
    offset = align_checked(offset);
    if (slots[i].bytes > std::numeric_limits<std::size_t>::max() - offset)
      throw std::overflow_error("arena::pack_slots: size overflow");
    result.offsets[i] = offset;
    result.peak = std::max(result.peak, offset + slots[i].bytes);
    placed.insert(std::upper_bound(placed.begin(), placed.end(), i, by_offset), i);
  }
  return result;
}
}  // namespace new_impl

// ---------------------------------------------------------------- validity checker (from tests/cpu/core_arena.cpp)
static std::size_t most_alive(const std::vector<Slot>& slots) {
  std::size_t most = 0;
  for (int phase = 0; phase <= 20; ++phase) {
    std::size_t alive = 0;
    for (const Slot& slot : slots)
      if (slot.first <= phase && phase <= slot.last) alive += slot.bytes;
    most = std::max(most, alive);
  }
  return most;
}

static int failures = 0;

static void check_placement(const std::vector<Slot>& slots, const Placement& placement, std::size_t align,
                            const char* tag) {
  const std::string where = std::string(" [") + tag + "]";
  auto require = [&](bool ok, const char* what) {
    if (!ok) {
      std::printf("FAIL %s%s\n", what, where.c_str());
      ++failures;
    }
  };
  require(placement.offsets.size() == slots.size(), "one offset per slot");
  std::size_t end = 0;
  for (std::size_t i = 0; i < slots.size(); ++i) {
    require(placement.offsets[i] % align == 0, "offset not aligned");
    end = std::max(end, placement.offsets[i] + slots[i].bytes);
    for (std::size_t j = i + 1; j < slots.size(); ++j) {
      const bool is_alive_together = slots[i].first <= slots[j].last && slots[j].first <= slots[i].last;
      const bool is_disjoint = placement.offsets[i] + slots[i].bytes <= placement.offsets[j] ||
                               placement.offsets[j] + slots[j].bytes <= placement.offsets[i];
      require(!is_alive_together || is_disjoint, "two live slots share a byte");
    }
  }
  require(placement.peak == end, "peak is not the end of the highest slot");
  require(placement.peak >= most_alive(slots), "peak below the bytes alive at one phase");
}

template <class F>
static std::string error_of(F&& fn) {
  try {
    fn();
    return {};
  } catch (const std::exception&) {
    return "threw";
  }
}

static void compare(const std::vector<Slot>& slots, std::size_t align, const char* tag) {
  const Placement a = old_impl::pack_slots(slots, align);
  const Placement b = new_impl::pack_slots(slots, align);
  if (a.offsets != b.offsets || a.peak != b.peak) {
    std::printf("MISMATCH %s: old peak=%zu new peak=%zu\n", tag, a.peak, b.peak);
    for (std::size_t i = 0; i < slots.size(); ++i)
      if (a.offsets[i] != b.offsets[i])
        std::printf("  slot %zu (bytes=%zu first=%d last=%d): old offset=%zu new offset=%zu\n", i, slots[i].bytes,
                    slots[i].first, slots[i].last, a.offsets[i], b.offsets[i]);
    ++failures;
  }
  check_placement(slots, b, align, tag);
}

int main() {
  std::mt19937 random(20261127);
  auto draw = [&](int low, int high) { return std::uniform_int_distribution<int>(low, high)(random); };

  // 1. Same distribution as tests/cpu/core_arena.cpp set 0: random sizes/lifetimes, default align.
  for (int set = 0; set < 2000; ++set) {
    std::vector<Slot> slots(draw(1, 60));
    for (Slot& slot : slots) {
      slot.bytes = draw(0, 100000);
      slot.first = draw(0, 20);
      slot.last = draw(slot.first, 20);
    }
    compare(slots, 256, "rand");
  }
  // 2. Equal-size sets (all placements alias one region when lifetimes allow).
  for (int set = 0; set < 2000; ++set) {
    const std::size_t bytes = 256 * draw(1, 40);
    std::vector<Slot> slots(draw(1, 60));
    for (Slot& slot : slots) {
      slot.bytes = bytes;
      slot.first = draw(0, 20);
      slot.last = draw(slot.first, 20);
    }
    compare(slots, 256, "equal");
  }
  // 3. Adversarial: every slot alive at the same phase (all mutual rivals), decreasing sizes.
  for (int set = 0; set < 300; ++set) {
    std::vector<Slot> slots(draw(2, 60));
    for (std::size_t i = 0; i < slots.size(); ++i) {
      slots[i].bytes = 256 * draw(0, 50) + (set % 7);  // mixed alignment quantum
      slots[i].first = 0;
      slots[i].last = 7;
    }
    compare(slots, 256, "all-rivals");
  }
  // 4. Adversarial: point lifetimes that chain (i alive only at phase i) -> zero overlap.
  for (int set = 0; set < 300; ++set) {
    const int n = draw(1, 60);
    std::vector<Slot> slots(n);
    for (int i = 0; i < n; ++i) {
      slots[i].bytes = 256 * draw(1, 30);
      slots[i].first = slots[i].last = i;
    }
    compare(slots, 256, "chain");
  }
  // 5. Adversarial: many zero-byte slots (bytes==0 aliases at offset of first placed rival).
  for (int set = 0; set < 300; ++set) {
    std::vector<Slot> slots(draw(2, 40));
    for (Slot& slot : slots) {
      slot.bytes = draw(0, 2) == 0 ? 0 : 256 * draw(1, 10);
      slot.first = draw(0, 5);
      slot.last = draw(slot.first, 20);
    }
    compare(slots, 256, "zero-bytes");
  }
  // 6. Non-default alignments (512, 1024, 4096, 1).
  for (int set = 0; set < 300; ++set) {
    std::vector<Slot> slots(draw(1, 40));
    for (Slot& slot : slots) {
      slot.bytes = draw(0, 100000);
      slot.first = draw(0, 20);
      slot.last = draw(slot.first, 20);
    }
    compare(slots, std::size_t(1) << draw(0, 12), "align");
  }
  // 7. Single-slot and duplicate-lifetime heavy sets.
  compare({{4096, 0, 0}}, 256, "single");
  for (int set = 0; set < 200; ++set) {
    const int n = draw(2, 30);
    std::vector<Slot> slots(n);
    const int f = draw(0, 3), l = draw(f, 6);
    for (int i = 0; i < n; ++i) {
      slots[i].bytes = 256 * draw(1, 20);
      slots[i].first = f;
      slots[i].last = l;
    }
    compare(slots, 256, "same-lifetime");
  }
  // 8. Wide phase range (stress the sweep ordering with long lifetimes).
  for (int set = 0; set < 300; ++set) {
    std::vector<Slot> slots(draw(1, 60));
    for (Slot& slot : slots) {
      slot.bytes = draw(0, 100000);
      slot.first = draw(0, 200);
      slot.last = draw(slot.first, 200);
    }
    compare(slots, 256, "wide");
  }

  // 9. Error parity: both implementations must throw on the same malformed inputs.
  {
    const std::vector<Slot> bad_range = {{64, 2, 1}};
    if (error_of([&] { (void)old_impl::pack_slots(bad_range, 256); }).empty() ||
        error_of([&] { (void)new_impl::pack_slots(bad_range, 256); }).empty()) {
      std::printf("FAIL inverted lifetime must throw\n");
      ++failures;
    }
    const std::vector<Slot> one_slot = {{64, 0, 1}};
    if (!error_of([&] { (void)old_impl::pack_slots(one_slot, 0); }).empty() !=
        !error_of([&] { (void)new_impl::pack_slots(one_slot, 0); }).empty()) {
      std::printf("FAIL align=0 parity\n");
      ++failures;
    }
    if (!error_of([&] { (void)old_impl::pack_slots(one_slot, 3); }).empty() !=
        !error_of([&] { (void)new_impl::pack_slots(one_slot, 3); }).empty()) {
      std::printf("FAIL align=3 parity\n");
      ++failures;
    }
    const std::vector<Slot> huge = {{std::numeric_limits<std::size_t>::max(), 0, 0}, {256, 0, 0}};
    if (error_of([&] { (void)old_impl::pack_slots(huge, 256); }).empty() !=
        error_of([&] { (void)new_impl::pack_slots(huge, 256); }).empty()) {
      std::printf("FAIL SIZE_MAX parity\n");
      ++failures;
    }
  }

  // 10. Performance: dense rival case (worst-case for the old scan) + typical sampler sizes.
  {
    auto bench = [&](const char* tag, int n, int phases, int reps) {
      std::mt19937 r(99);
      std::vector<Slot> slots(n);
      for (int i = 0; i < n; ++i) {
        slots[i].bytes = 256 * (1 + r() % 400);
        slots[i].first = r() % phases;
        slots[i].last = slots[i].first + r() % phases;
      }
      const auto t0 = std::chrono::steady_clock::now();
      for (int k = 0; k < reps; ++k) (void)old_impl::pack_slots(slots, 256);
      const auto t1 = std::chrono::steady_clock::now();
      for (int k = 0; k < reps; ++k) (void)new_impl::pack_slots(slots, 256);
      const auto t2 = std::chrono::steady_clock::now();
      std::printf("bench %-14s n=%4d phases=%3d: old %8.1f us  new %8.1f us  speedup %5.2fx\n", tag, n, phases,
                  std::chrono::duration<double, std::micro>(t1 - t0).count() / reps,
                  std::chrono::duration<double, std::micro>(t2 - t1).count() / reps,
                  std::chrono::duration<double, std::micro>(t1 - t0).count() /
                      std::chrono::duration<double, std::micro>(t2 - t1).count());
    };
    bench("sampler-size", 24, 7, 2000);
    bench("qwen-layout", 64, 12, 500);
    bench("dense-rivals", 512, 4, 20);
    bench("wide-phases", 2048, 64, 3);
  }

  std::printf("%s: %d failures\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
