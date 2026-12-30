#pragma once

#include <cstdint>

namespace basalt::models::qwen4exp::serve {

// Verify windows stage offset + cell and capture the base table. Only prompt reads
// index by the raw cell and need the table itself moved to the slot's rows.
template <class SetSlotTable, class WindowRead, class PromptReader>
bool slot_read_with_mrope(bool window, bool own_table, SetSlotTable set_slot_table,
                          WindowRead read_window, PromptReader read_prompt) {
    if (window) return read_window();
    if (!own_table) return read_prompt();
    set_slot_table(true);
    struct Restore {
        SetSlotTable& set;
        ~Restore() { set(false); }
    } restore{set_slot_table};
    return read_prompt();
}

// The drafter's prompt prefill stages offset + cell, as a window does, and its prefill graphs keep the table
// pointer they were given. A picture read has the table moved to the slot's rows, so the prefill runs with the
// base put back and the slot's rows restored after: a graph captured under the moved pointer would bake it and
// read the row twice as far, past the table.
template <class SetTable, class Prefill>
bool drafter_prefill_at_base(int32_t slot_off, SetTable set_table, Prefill prefill) {
    if (slot_off != 0) set_table(0);
    const bool ok = prefill();
    if (slot_off != 0) set_table(slot_off);
    return ok;
}

// Whether a single-card between-rounds prompt read keeps its borrowed expert-cache tail across
// intervening decode rounds instead of refilling and re-evicting those slots on every chunk.
// Every lent expert must have a RAM copy so decode windows never read a lent expert from disk.
constexpr bool keep_between_loan(bool reproducible, bool diag_fixed_experts, int adapt_swaps, bool turns,
                                 bool has_stages, bool has_peer, bool has_xpeers, bool tp_active, bool no_pool,
                                 bool loan_cpu_misses, size_t n_parts, bool has_lent, bool has_own,
                                 bool lent_in_ram) {
    return !reproducible && !diag_fixed_experts && adapt_swaps > 0 && !turns && !has_stages && !has_peer &&
           !has_xpeers && !tp_active && !no_pool && loan_cpu_misses && n_parts == 1 && has_lent && !has_own &&
           lent_in_ram;
}

}  // namespace basalt::models::qwen4exp::serve
