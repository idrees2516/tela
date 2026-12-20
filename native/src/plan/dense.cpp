#include "plan/plan.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace tela::plan::dense {

std::vector<std::int32_t> order(const plan::Layout& layout, int heads) {
  const std::size_t rows = layout.rows;
  if (layout.engine_row.size() != rows) throw std::runtime_error("layout: engine_row has " + std::to_string(layout.engine_row.size()) + " rows, the layout " + std::to_string(rows));

  std::vector<std::int32_t> order(layout.engine_row), inverse(rows, -1);
  for (std::size_t r = 0; r < rows; ++r) {
    const std::int32_t engine = order[r];
    if (engine < 0 || std::size_t(engine) >= rows || inverse[engine] >= 0) throw std::runtime_error("layout: engine_row is not a permutation (row " + std::to_string(r) + ")");
    inverse[engine] = std::int32_t(r);
  }
  // One flat [order | inverse] pair: the former per-head replication stored `heads`
  // bit-identical copies of each table (no kernel ever reads a head-strided slice with
  // differing values), so a single copy carries the full mapping. `heads` is accepted
  // for API compatibility and deliberately unused.
  (void)heads;
  std::vector<std::int32_t> tables(2 * rows);
  std::copy(order.begin(), order.end(), tables.begin());
  std::copy(inverse.begin(), inverse.end(), tables.begin() + rows);
  return tables;
}

attn::Plan make(const Position& at, const attn::Args& args, void* state) {
  if (args.rows != at.layout->rows) throw std::runtime_error("dense plan: attention has " + std::to_string(args.rows) + " rows, the layout " + std::to_string(at.layout->rows));
  attn::Plan plan;
  plan.order = static_cast<const std::int32_t*>(state);
  plan.inverse = plan.order + args.rows;
  return plan;
}

}
