// tests/models/museglimmer/batch_draft_test.cpp - the drafter in batch rounds on a pack: four slots decode a window
// together (the drafter's context of every segment committed in one pass) and four others the same windows alone; then
// the first four draft in one shared pass (draft_batch) and their twins in two passes of two. The batch's next tokens,
// and every slot's draft ids and confidences, must be its twin's bit for bit: the rings the batch wrote are the ones each
// slot's own commit writes, and a block's path does not depend on the blocks beside it in its pass. A twin's block drafted
// alone (draft_begin) offers the solo window's tree: its nodes marked by the chance 2, the first the path's first draft.
// Needs a Muse Glimmer pack with its drafter (argument or BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either.
#include "models/museglimmer/adapter.hpp"

#include "basalt/core/start_refusal.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need(const model::Result& e, const char* what) {
    if (!e.ok()) {
        std::fprintf(stderr, "%s: %s\n", what, e.message.c_str());
        std::exit(1);
    }
}

constexpr int kSlots = 4, kDrafts = 15, kWindow = 3;

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    {
        program::CommonOptions o;
        o.model = pack;
        if (a->planned_spec(o) == 0) {
            std::printf("skip: %s carries no drafter\n", pack.c_str());
            return 77;
        }
    }
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 2 * kSlots;
    req.draft = true;
    req.spec = 16;
    model::Started started;
    need(a->start(req, started), "start");
    check((int) started.sessions.size() == 2 * kSlots, "eight slots start");
    if (g_failures) return 1;
    // slot i and its twin kSlots + i hold the same prompt; the prompts differ in length and in tokens
    const std::vector<std::vector<int32_t>> prompts = {
        {954, 7963, 323, 11698, 373}, {954, 7963, 323, 6996, 373, 310}, {26, 589, 3168, 373}, {702, 1574, 954, 6996, 323, 290, 6996}};
    std::vector<model::ModelSession*> s;
    for (auto& p : started.sessions) s.push_back(p.get());
    int32_t next[2 * kSlots] = {};
    int64_t pos[2 * kSlots] = {};
    for (int i = 0; i < 2 * kSlots; ++i) {
        const std::vector<int32_t>& p = prompts[(size_t) (i % kSlots)];
        need(s[(size_t) i]->prepare(), "prepare");
        need(s[(size_t) i]->kv_back(256), "kv_back");
        model::DecodeRequest r;
        r.tokens = p.data(), r.n_tokens = (int) p.size(), r.pos = 0, r.next_token = &next[i];
        need(s[(size_t) i]->decode_window(r), "prompt");
        pos[i] = (int64_t) p.size();
    }
    // a window of three rows each: the pick and two fixed tokens; the first four together, their twins alone
    int32_t win[2 * kSlots][kWindow];
    model::DecodeRequest w[2 * kSlots];
    for (int i = 0; i < 2 * kSlots; ++i) {
        win[i][0] = next[i], win[i][1] = 323, win[i][2] = 290;
        w[i].tokens = win[i], w[i].n_tokens = kWindow, w[i].pos = pos[i], w[i].next_token = &next[i];
    }
    need(s[0]->decode_batch(s.data(), w, kSlots), "decode_batch");
    for (int i = kSlots; i < 2 * kSlots; ++i) need(s[(size_t) i]->decode_window(w[i]), "decode_window");
    bool same_next = true;
    for (int i = 0; i < kSlots; ++i) same_next = same_next && next[i] == next[kSlots + i];
    check(same_next, "the batch window's picks are the lone windows'");
    for (int i = 0; i < 2 * kSlots; ++i) pos[i] += kWindow;
    // the first four draft in one pass, their twins in two passes of two
    int n_want[2 * kSlots];
    for (int i = 0; i < 2 * kSlots; ++i) n_want[i] = kDrafts;
    int32_t ids[2 * kSlots][16] = {};
    float conf[2 * kSlots][16] = {};
    int n[2 * kSlots] = {};
    need(s[0]->draft_batch(s.data(), next, pos, n_want, kSlots), "draft_batch");
    for (int i = 0; i < kSlots; ++i) need(s[(size_t) i]->draft_end(ids[i], conf[i], kDrafts, n[i], {}), "draft_end");
    for (int i = kSlots; i < 2 * kSlots; i += 2) {
        need(s[(size_t) i]->draft_batch(s.data() + i, next + i, pos + i, n_want + i, 2), "draft_batch");
        for (int k = i; k < i + 2; ++k) need(s[(size_t) k]->draft_end(ids[k], conf[k], kDrafts, n[k], {}), "draft_end");
    }
    for (int i = 0; i < kSlots; ++i) {
        const int t = kSlots + i;
        std::printf("  slot %d: %d drafts, first %d %.4f (twin: %d drafts, first %d %.4f)\n", i, n[i], ids[i][0], conf[i][0], n[t],
                    ids[t][0], conf[t][0]);
        check(n[i] == kDrafts && n[t] == kDrafts && std::memcmp(ids[i], ids[t], sizeof ids[i]) == 0 &&
                  std::memcmp(conf[i], conf[t], sizeof conf[i]) == 0,
              "slot " + std::to_string(i) + "'s drafts in the pass of four are its twin's in a pass of two, bit for bit");
    }
    // each twin alone: the solo window's tree
    for (int i = kSlots; i < 2 * kSlots; ++i) {
        int32_t tids[16] = {};
        float tconf[16] = {};
        int tn = 0;
        need(s[(size_t) i]->draft_begin(next[i], pos[i], kDrafts), "draft_begin");
        need(s[(size_t) i]->draft_end(tids, tconf, kDrafts, tn, {}), "draft_end");
        bool marked = tn == kDrafts;
        for (int k = 0; k < tn; ++k) marked = marked && tconf[k] == 2.0f;
        check(marked && tids[0] == ids[i][0],
              "slot " + std::to_string(i) + " alone offers a tree of " + std::to_string(kDrafts) + " marked nodes led by its path's first draft");
    }
    // Test a partial trim even on a card without space for the larger batch.
    int32_t offer[16] = {323}, picks[16] = {};
    int offered = 0;
    auto make_offer = [&] {
        model::DecodeRequest prefix;
        prefix.tokens = prompts[0].data(), prefix.n_tokens = (int) prompts[0].size();
        need(s[1]->decode_window(prefix), "prefix before a solo offer");
        need(s[1]->draft_begin(offer[0], prefix.n_tokens, kDrafts), "solo offer");
        need(s[1]->draft_end(offer + 1, conf[1], kDrafts, offered, {}), "take the solo offer");
        check(offered == kDrafts, "the solo offer fills a window");
    };
    auto no_tree = [&](int64_t at, const char* label) {
        int accepted = -1;
        model::DecodeRequest old;
        old.tokens = offer, old.n_tokens = offered + 1, old.pos = at;
        old.tree_accepted = &accepted, old.row_tokens = picks;
        need(s[1]->decode_window(old), "reuse the previously offered tokens");
        check(accepted == -1, label);
    };
    {
        const int64_t cut = (int64_t) prompts[0].size() - 1;
        make_offer();
        s[1]->kv_trim(cut);
        no_tree(cut, "a partial trim invalidates a later tree");
        make_offer();
        model::PrefillRequest q;
        q.tokens = prompts[0].data(), q.n_tokens = q.total_tokens = (int) prompts[0].size();
        q.stop = [] { return true; };
        need(s[1]->prefill_chunk(q), "interrupt a replacement prompt before its first row");
        no_tree(0, "an interrupted replacement invalidates the previous tree");
    }

    // A round of one-row windows, one a slot, at the slot count that leaves out the drafter's context.
    s.clear();
    started.sessions.clear();
    started.model.reset();
    req.sessions = 16;
    const auto large = a->start(req, started);
    if (!large.ok() && (large.status == model::Status::Refused || core::settings_refused().load())) {
        std::printf("skip: one-row round refused: %s\n", large.message.c_str());
        return g_failures ? 1 : 0;
    }
    need(large, "start for the one-row round");
    for (auto& session : started.sessions) s.push_back(session.get());
    bool enough = (int) s.size() == req.sessions;
    for (int i = 0; enough && i < req.sessions; ++i) {
        const auto result = s[(size_t) i]->kv_back(32);
        if (result.status == model::Status::Refused) enough = false;
        else need(result, "back the other anchors");
    }
    if (!enough) {
        std::printf("skip: insufficient KV space for the one-row round\n");
        return g_failures ? 1 : 0;
    }
    // A round with no draft context replaces rows without projecting them.
    model::DecodeRequest text;
    text.tokens = prompts[0].data(), text.n_tokens = (int) prompts[0].size();
    need(s[0]->decode_window(text), "seed the ring before the skipped row");
    make_offer();
    std::vector<model::DecodeRequest> anchors((size_t) req.sessions);
    for (auto& r : anchors) r.tokens = prompts[1].data(), r.n_tokens = 1;
    need(s[0]->decode_batch(s.data(), anchors.data(), req.sessions), "rewind with one anchor per slot");
    int after = -1;
    need(s[0]->draft_begin(323, 1, kDrafts), "draft after a skipped row");
    need(s[0]->draft_end(ids[0], conf[0], kDrafts, after, {}), "finish after a skipped row");
    check(after == 0, "a skipped row invalidates the previous ring");
    no_tree(1, "a skipped row invalidates the previous tree");
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
