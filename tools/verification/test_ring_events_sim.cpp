// Discrete-event model checker for the tela Ring per-slot timeline-event discipline.
//
// Replays the exact host-side operation sequence that Ring::acquire/release/issue enqueue
// (native/src/core/ring.cpp), models cudaEventRecord / cudaStreamWaitEvent capture-at-call
// semantics (a wait captures the record enqueued at call time; later records never affect a
// pending wait) plus per-stream FIFO execution, and runs both streams under randomized
// interleavings. A schedule fails if any compute read observes slot bytes other than its
// own piece's bytes (overwrite hazard), or if the system deadlocks.
//
// Controls: a positive control (per-piece events) and a negative control (freed wait
// dropped from upload_piece) prove the checker can tell sound from unsound disciplines.
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

enum class Op { WaitCopied, ReadSlot, RecordFreed, WaitFreed, WriteSlot, RecordCopied, Nop };

struct EvRec {
  bool completed = false;
};

struct Event {
  std::vector<EvRec> records;
  int latest_enqueued() const { return int(records.size()) - 1; }
};

struct StreamOp {
  Op op;
  int piece;
  Event* ev = nullptr;
  int rec_idx = -1;  // record this op completes (record ops) or waits on (wait ops)
};

struct Model {
  int slots, count;
  bool per_piece_events;  // positive control: unique event per piece
  bool drop_freed_wait;   // negative control: omit the freed wait in upload_piece
  bool pair_leases;       // dit.cpp linear_2slot lease_pair(p, p+1) pattern
  bool skip_reads;        // skip_blk pattern: lease then release without reading
  std::vector<Event> copied_ev, freed_ev;
  std::vector<StreamOp> compute_q, copy_q;
  std::vector<int> slot_content;  // piece id per slot, or -1
  bool deadlocked = false, corrupted = false;

  Event& copied_for(int piece) { return copied_ev[size_t(per_piece_events ? piece : piece % slots)]; }
  Event& freed_for(int piece) { return freed_ev[size_t(per_piece_events ? piece : piece % slots)]; }

  void record(Event& ev, std::vector<StreamOp>& q, int piece, Op op) {
    ev.records.push_back({});
    q.push_back({op, piece, &ev, int(ev.records.size()) - 1});
  }

  void wait(Event& ev, std::vector<StreamOp>& q, int piece, Op op) {
    const int target = ev.latest_enqueued();
    if (target < 0) {
      deadlocked = true;  // wait on a never-recorded event hangs (never happens in the protocol)
      return;
    }
    q.push_back({op, piece, &ev, target});
  }

  // Host program mirroring ring.cpp (no-feeder path: issue() runs inline on the compute thread).
  void build_host_sequence() {
    copied_ev.resize(size_t(per_piece_events ? count : slots));
    freed_ev.resize(size_t(per_piece_events ? count : slots));
    slot_content.assign(size_t(slots), -1);
    int issued = 0, released = 0;
    auto issue = [&] {
      while (issued < count && issued < released + slots) {
        const int p = issued;
        if (p >= slots && !drop_freed_wait) {
          // ring.cpp upload_piece: freed_[piece - slots].wait_on(copy_) -- under per-slot events
          // that event is the same slot's event, whose latest record is release(p - slots).
          wait(freed_for(p - slots), copy_q, p, Op::WaitFreed);
        } else if (p >= slots) {
          copy_q.push_back({Op::Nop, p, nullptr, -1});
        }
        copy_q.push_back({Op::WriteSlot, p, nullptr, -1});
        record(copied_for(p), copy_q, p, Op::RecordCopied);
        ++issued;
      }
    };
    for (int p = 0; p < count; ++p) {
      if (skip_reads && p % 5 == 3) {
        issue();
        wait(copied_for(p), compute_q, p, Op::WaitCopied);
        record(freed_for(p), compute_q, p, Op::RecordFreed);
        ++released;
        issue();
        continue;
      }
      if (pair_leases && p % 2 == 0 && p + 1 < count) {
        issue();
        wait(copied_for(p), compute_q, p, Op::WaitCopied);
        wait(copied_for(p + 1), compute_q, p + 1, Op::WaitCopied);
        compute_q.push_back({Op::ReadSlot, p, nullptr, -1});
        compute_q.push_back({Op::ReadSlot, p + 1, nullptr, -1});
        record(freed_for(p), compute_q, p, Op::RecordFreed);
        ++released;
        issue();
        record(freed_for(p + 1), compute_q, p + 1, Op::RecordFreed);
        ++released;
        issue();
        ++p;  // the pair consumed both pieces
        continue;
      }
      issue();
      wait(copied_for(p), compute_q, p, Op::WaitCopied);
      compute_q.push_back({Op::ReadSlot, p, nullptr, -1});
      record(freed_for(p), compute_q, p, Op::RecordFreed);
      ++released;
      issue();
    }
  }

  static bool runnable(const StreamOp& op) {
    if (op.op == Op::WaitCopied || op.op == Op::WaitFreed) return op.ev->records[size_t(op.rec_idx)].completed;
    return true;
  }

  static void execute(StreamOp& op) {
    switch (op.op) {
      case Op::RecordCopied:
      case Op::RecordFreed:
        op.ev->records[size_t(op.rec_idx)].completed = true;
        break;
      default:
        break;
      case Op::WriteSlot:
        break;
    }
  }

  void observe(const StreamOp& op) {  // data checks, host-side view of stream effects
    if (op.op == Op::WriteSlot) slot_content[size_t(op.piece % slots)] = op.piece;
    if (op.op == Op::ReadSlot && slot_content[size_t(op.piece % slots)] != op.piece) corrupted = true;
  }

  bool run(std::mt19937& rng) {
    std::size_t ci = 0, pi = 0, done = 0;
    const std::size_t total = compute_q.size() + copy_q.size();
    int stalled = 0;
    while (done < total) {
      const bool can_compute = ci < compute_q.size(), can_copy = pi < copy_q.size();
      if (!can_compute && !can_copy) break;
      const bool compute_ok = can_compute && runnable(compute_q[ci]);
      const bool copy_ok = can_copy && runnable(copy_q[pi]);
      if (!compute_ok && !copy_ok) {
        if (++stalled > 4) {
          deadlocked = true;
          return false;
        }
        continue;
      }
      stalled = 0;
      const bool pick_compute = compute_ok && (!copy_ok || rng() % 2 == 0);
      StreamOp& op = pick_compute ? compute_q[ci] : copy_q[pi];
      execute(op);
      observe(op);
      if (pick_compute) ++ci; else ++pi;
      ++done;
    }
    return done == total;
  }
};

static int failures = 0;

static void run_config(int slots, int count, bool per_piece, bool drop_freed, bool pair, bool skip_reads,
                        int trials, const char* tag) {
  int bad = 0;
  for (int t = 0; t < trials; ++t) {
    std::mt19937 rng(t * 7919 + slots * 1000 + count + (pair ? 77 : 0) + (skip_reads ? 31 : 0));
    Model m{slots, count, per_piece, drop_freed, pair, skip_reads, {}, {}, {}, {}, {}, false, false};
    m.build_host_sequence();
    if (!m.run(rng) || m.deadlocked || m.corrupted) ++bad;
  }
  if (bad > 0) {
    std::printf("FAIL %s slots=%d count=%d: %d/%d bad schedules\n", tag, slots, count, bad, trials);
    ++failures;
  }
}

int main() {
  // Positive control: per-piece events are trivially sound across all shapes.
  for (int slots : {1, 2, 3, 4})
    for (int count : {1, 2, 5, 8, 24}) run_config(slots, count, true, false, false, false, 200, "per-piece");
  // New implementation: per-slot timeline events across the same shapes.
  for (int slots : {1, 2, 3, 4})
    for (int count : {1, 2, 5, 8, 24}) run_config(slots, count, false, false, false, false, 600, "per-slot");
  // dit.cpp linear_2slot lease_pair(p, p+1) pattern.
  for (int slots : {2, 3, 4}) run_config(slots, 12, false, false, true, false, 600, "pair-lease");
  run_config(2, 12, true, false, true, false, 200, "pair-lease-old");
  // skip_blk pattern: lease + release with no read.
  for (int slots : {1, 2}) run_config(slots, 16, false, false, false, true, 600, "skip-reads");
  // Odd counts and pieces > slots roundtrips.
  run_config(2, 7, false, false, false, false, 600, "odd");
  run_config(3, 10, false, false, true, false, 600, "odd-pair");

  // Negative control: dropping the freed wait from upload_piece must corrupt data.
  int bad_negative = 0;
  for (int t = 0; t < 400; ++t) {
    std::mt19937 rng(t * 104729 + 17);
    Model m{2, 8, false, true, false, false, {}, {}, {}, {}, {}, false, false};
    m.build_host_sequence();
    if (!m.run(rng) || m.deadlocked || m.corrupted) ++bad_negative;
  }
  std::printf("negative control (no freed wait): %d/400 schedules caught the hazard\n", bad_negative);
  if (bad_negative == 0) {
    std::printf("checker failed to detect the known-bad discipline -- checker is broken\n");
    ++failures;
  }

  std::printf("%s: %d failures\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
