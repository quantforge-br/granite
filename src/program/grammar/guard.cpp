// src/program/grammar/guard.cpp - the pack's vocabulary and the per-request window check.
#include "granite/program/grammar/guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <unordered_map>

#include "granite/program/grammar/schema.hpp"
#include "granite/program/json_scan.hpp"
#include "granite/log.hpp"

namespace granite::program::grammar {

namespace {

using json::next_cp;
using json::put_utf8;
using json::Scan;

// the byte-level BPE spelling: a printable byte stands for itself, the others for U+0100 upward in byte order
const std::unordered_map<uint32_t, uint8_t>& char_to_byte() {
    static const std::unordered_map<uint32_t, uint8_t> table = [] {
        std::unordered_map<uint32_t, uint8_t> t;
        uint32_t next = 256;
        for (int b = 0; b < 256; ++b) {
            const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            t[plain ? (uint32_t) b : next++] = (uint8_t) b;
        }
        return t;
    }();
    return table;
}

ReplyForm g_reply_form;

}  // namespace

void set_reply_form(const ReplyForm& form) { g_reply_form = form; }
const ReplyForm& reply_form() { return g_reply_form; }

bool vocab_from_pack(std::string_view vocab_json, std::string_view types_json, size_t n_vocab,
                     const std::vector<int32_t>& end_ids, PackVocab& out, std::string& err) {
    std::vector<int8_t> types(n_vocab, -1);
    {
        Scan sc{types_json};
        if (!sc.eat('[')) { err = "token_type.json: not an array"; return false; }
        size_t id = 0;
        if (!sc.eat(']')) {
            do {
                int64_t t = 0;
                if (!sc.integer(t)) { err = "token_type.json: bad entry"; return false; }
                if (id < n_vocab) types[id] = (int8_t) t;
                ++id;
            } while (sc.eat(','));
            if (!sc.eat(']')) { err = "token_type.json: unterminated"; return false; }
        }
    }
    std::vector<std::string> bytes(n_vocab);
    out.think_open = out.think_close = out.block_header = out.answer_open = out.message = out.body = out.call_open = -1;
    out.form = reply_form();
    out.tool_tags.clear();
    const ToolForm& call = tool_form();
    const std::string form_texts = call.call_open + '\n' + call.fn_open + '\n' + call.fn_mid + '\n' + call.fn_close + '\n' + call.param_open + '\n' +
                                   call.param_mid_text + '\n' + call.param_mid_value + '\n' + call.param_close + '\n' + call.call_close;
    std::string call_open;   // out.call_open's text
    const ReplyForm& form = out.form;
    const bool messages = !form.body.empty(), blocks = !form.header.empty() && !messages;
    const auto& to_byte = char_to_byte();
    Scan sc{vocab_json};
    if (!sc.eat('{')) { err = "vocab.json: not an object"; return false; }
    std::string key;
    if (!sc.eat('}')) {
        do {
            int64_t id = 0;
            if (!sc.str(key) || !sc.eat(':') || !sc.integer(id)) { err = "vocab.json: bad entry"; return false; }
            if (id < 0 || (size_t) id >= n_vocab) continue;
            const int ty = types[(size_t) id];
            std::string& b = bytes[(size_t) id];
            if (blocks && (ty == 3 || ty == 4)) {   // a reply of blocks: its tokens may be control tokens
                if (key == form.header) out.block_header = (int32_t) id;
                else if (key == form.think_open) out.think_open = (int32_t) id;
                else if (key == form.think_close) out.think_close = (int32_t) id;
                else if (key == form.answer_open) out.answer_open = (int32_t) id;
            }
            if (messages && (ty == 3 || ty == 4)) {
                if (key == form.header) out.message = (int32_t) id;
                else if (key == form.think_close) out.think_close = (int32_t) id;
                else if (key == form.body) out.body = (int32_t) id;
            }
            if (!blocks && !messages && (ty == 3 || ty == 4)) {   // packs differ in what they call these two
                if (key == form.think_open) out.think_open = (int32_t) id;
                else if (key == form.think_close) out.think_close = (int32_t) id;
            }
            if ((ty == 3 || ty == 4) && key.size() > call_open.size() && call.call_open.compare(0, key.size(), key) == 0) {
                call_open = key;
                out.call_open = (int32_t) id;
            }
            if (ty == 3 && !key.empty() && form_texts.find(key) != std::string::npos) out.tool_tags.emplace_back(key, (int32_t) id);
            if (ty == 3 || ty == 5 || ty == 6) continue;   // control, unused and byte entries never appear as text
            if (ty == 4) {
                b = key;   // an added token keeps its literal text
                continue;
            }
            for (size_t i = 0; i < key.size();) {
                const uint32_t cp = next_cp(key, i);
                const auto it = to_byte.find(cp);
                if (it != to_byte.end()) b += (char) it->second;
                else put_utf8(b, cp);
            }
        } while (sc.eat(','));
    }
    if (!sc.eat('}')) { err = "vocab.json: unterminated"; return false; }
    // a token inside a longer tag's text is not a tag of its own
    const ToolTags found = out.tool_tags;
    out.tool_tags.erase(std::remove_if(out.tool_tags.begin(), out.tool_tags.end(), [&](const auto& t) {
        return std::any_of(found.begin(), found.end(), [&](const auto& o) { return o.first.size() > t.first.size() && o.first.find(t.first) != std::string::npos; });
    }), out.tool_tags.end());
    if (call_open == form.header) out.call_open = -1;   // it opens every block
    std::vector<int32_t> ends = end_ids;
    if (blocks && (out.block_header < 0 || out.think_close < 0))   // not this vocabulary's form: no thinking known
        out.think_open = out.think_close = out.block_header = out.answer_open = -1;
    if (messages && (out.message < 0 || out.think_close < 0 || out.body < 0))
        out.think_close = out.message = out.body = -1;
    if (out.block_header >= 0 && std::find(ends.begin(), ends.end(), out.think_close) == ends.end())
        ends.push_back(out.think_close);   // the answer block's end: allowed where the grammar can end
    out.vocab = std::make_shared<const Vocab>(std::move(bytes), std::move(ends));
    return true;
}

bool Guard::begin(const std::string& grammar_json, const int64_t* prompt, size_t n_prompt, std::string& err) {
    on_ = false;
    windows_ = misses_ = fallbacks_ = ns_ = 0;
    RequestGrammar rg = grammar_from_request(grammar_json, err, pv_.tool_tags);
    if (!err.empty()) return false;
    if (!rg.grammar) return true;
    st_ = GrammarState(rg.grammar, rg.triggers);
    // A reply of blocks under a grammar from the first answer token: thinking blocks, then the answer block. A lazy
    // grammar (tool calls) finds its own start.
    blocks_ = pv_.block_header >= 0 && !rg.triggers.lazy();
    shared_header_ = pv_.block_header >= 0 && std::find(rg.triggers.tokens.begin(), rg.triggers.tokens.end(), pv_.block_header) != rg.triggers.tokens.end();
    calls_ = rg.calls;
    allow_think_ = rg.think;
    phase_ = blocks_ ? Phase::between : Phase::answer;
    // not again right after a thinking the server closed
    may_open_ = pv_.form.opens && allow_think_ && !rg.triggers.lazy() && !(n_prompt > 0 && prompt[n_prompt - 1] == pv_.think_close);
    messages_ = pv_.body >= 0 && !rg.triggers.lazy();
    if (messages_) {
        const ReplyForm& f = pv_.form;
        leads_ = {f.name + f.think_open, f.name + f.answer_open, f.name + f.note_open};
        for (const std::string& tool : rg.tools) leads_.push_back(f.name + f.call_to + tool);
        only_calls_ = false;
        thinking_ = false;
        lead_.clear();
        // after a message's opening the prompt holds its name; inside a message's text the answer goes on
        for (size_t i = n_prompt; i-- > 0 && prompt[i] != pv_.body;) {
            if (prompt[i] != pv_.message) continue;
            phase_ = Phase::lead;
            for (size_t j = i + 1; j < n_prompt; ++j) lead_ += pv_.vocab->bytes((int32_t) prompt[j]);
            break;
        }
        on_ = true;
        return true;
    }
    // generation starts inside a thinking block when the prompt's last think tag opens one (a reply of blocks: after
    // the prompt's last block marker)
    thinking_ = false;
    for (size_t i = n_prompt; i-- > 0;) {
        const int64_t t = prompt[i];
        if (t == pv_.think_close) break;
        if (t == pv_.think_open) { thinking_ = true; break; }
        if (blocks_ && t == pv_.block_header) { phase_ = Phase::opened; break; }
        if (blocks_ && t == pv_.answer_open) { phase_ = Phase::answer; break; }
    }
    if (rg.triggers.lazy() && !thinking_) {   // a forced call: the prompt holds its opening
        const auto& starts = rg.triggers.tokens;
        const auto& ends = pv_.vocab->end_ids();
        const int32_t by_text = rg.triggers.words.empty() ? -1 : pv_.call_open;   // an added token, whose text starts the grammar
        const auto opens = [&](int32_t t) { return t >= 0 && (t == pv_.message || t == by_text || std::find(starts.begin(), starts.end(), t) != starts.end()); };
        size_t at = n_prompt;
        while (at > 0 && !opens((int32_t) prompt[at - 1]) && std::find(ends.begin(), ends.end(), (int32_t) prompt[at - 1]) == ends.end()) --at;
        if (at > 0 && opens((int32_t) prompt[at - 1])) {
            const GrammarState waiting = st_;
            for (size_t i = at - 1; i < n_prompt; ++i) {
                if (feed((int32_t) prompt[i])) continue;
                st_ = waiting;   // not an opening the grammar knows
                break;
            }
            phase_ = Phase::answer;
        }
    }
    on_ = true;
    return true;
}

bool Guard::is_end(int32_t token) const {
    const auto& ends = pv_.vocab->end_ids();
    return token != pv_.think_close && std::find(ends.begin(), ends.end(), token) != ends.end();
}

bool Guard::is_tag(int32_t token) const {
    return std::any_of(pv_.tool_tags.begin(), pv_.tool_tags.end(), [&](const auto& t) { return t.second == token; });
}

int Guard::lead_of(const std::string& text, bool whole) const {
    for (int i = 0; i < (int) leads_.size(); ++i) {
        if (i == lead_think ? !allow_think_ : i == lead_answer ? only_calls_ : !calls_) continue;
        if (whole ? leads_[(size_t) i] == text : leads_[(size_t) i].compare(0, text.size(), text) == 0) return i;
    }
    return -1;
}

GrammarState Guard::call_after_header() const {
    GrammarState call(calls_);
    call.accept(pv_.vocab->bytes(pv_.block_header), pv_.block_header);
    return call;
}

bool Guard::feed_lead(int32_t token) {
    if (phase_ != Phase::lead) {   // in a note, or after a message's end
        if (token == pv_.message) {
            phase_ = Phase::lead;
            lead_.clear();
            return true;
        }
        if (phase_ == Phase::between) return false;
        if (token == pv_.think_close) phase_ = Phase::between;
        return !is_end(token);
    }
    if (token == pv_.body) {
        const int to = lead_of(lead_, true);
        if (to < 0) return false;
        thinking_ = to == lead_think;
        only_calls_ = only_calls_ || to >= lead_note;
        phase_ = to == lead_note ? Phase::note : Phase::answer;
        if (to >= lead_calls) st_ = GrammarState(calls_);
        return true;
    }
    if (token < 0 || (size_t) token >= pv_.vocab->size() || pv_.vocab->bytes(token).empty()) return false;
    const std::string text = lead_ + pv_.vocab->bytes(token);
    if (lead_of(text, false) < 0) return false;
    lead_ = text;
    return true;
}

bool Guard::feed(int32_t token) {
    if (thinking_) {
        if (token == pv_.think_close) {
            thinking_ = false;
            if (blocks_ || messages_) phase_ = Phase::between;
            return true;
        }
        if (messages_ && token == pv_.message) {   // the next message opened without the end of this one
            thinking_ = false;
            phase_ = Phase::lead;
            lead_.clear();
            return true;
        }
        if (!blocks_) return true;
        if (token == pv_.block_header) {   // the next block opened without closing this one
            thinking_ = false;
            phase_ = Phase::opened;
            return true;
        }
        return !is_end(token);   // the reply does not end before its answer
    }
    if (messages_ && phase_ != Phase::answer) return feed_lead(token);
    if (messages_ && only_calls_ && token == pv_.think_close && st_.allows_end()) {   // another call may follow
        phase_ = Phase::between;
        return true;
    }
    if (pv_.form.opens && token >= 0 && (token == pv_.think_open || token == pv_.think_close)) {
        if (!st_.active()) {   // free text, before any call
            thinking_ = token == pv_.think_open;
            return true;
        }
        if (token == pv_.think_close || !may_open_) return false;
        thinking_ = true;
        may_open_ = false;
        return true;
    }
    if (shared_header_) {   // the grammar starts at the header and goes back to waiting when the block is not a call
        if (token == pv_.block_header && st_.accepting()) {
            st_.reset();
            phase_ = Phase::opened;
            return st_.accept({}, token);
        }
        if (phase_ == Phase::opened && token >= 0 && (token == pv_.think_open || token == pv_.answer_open)) {
            st_.reset();
            phase_ = Phase::answer;
            return true;
        }
    }
    if (blocks_) {
        if (phase_ == Phase::between) {
            if (token != pv_.block_header) return false;
            phase_ = Phase::opened;
            return true;
        }
        if (phase_ == Phase::done) return is_end(token);
        if (phase_ == Phase::opened) {
            if (token == pv_.think_open && allow_think_) { thinking_ = true; return true; }
            if (token == pv_.answer_open) { phase_ = Phase::answer; return true; }
            // else the answer's first text, right after the header, or a call's name
            if (calls_ && token >= 0 && (size_t) token < pv_.vocab->size() && !st_.allows(pv_.vocab->bytes(token), token)) {
                GrammarState call = call_after_header();
                if (call.allows(pv_.vocab->bytes(token), token)) st_ = std::move(call);
            }
        }
    }
    if (is_tag(token) && st_.accept({}, token)) {
        may_open_ = false;
        return true;
    }
    const auto& ends = pv_.vocab->end_ids();
    if (std::find(ends.begin(), ends.end(), token) != ends.end()) {
        if (st_.active() && !st_.allows_end()) return false;
        if (blocks_ && token == pv_.think_close) phase_ = Phase::done;   // the answer block ended
        return true;
    }
    if (token < 0 || (size_t) token >= pv_.vocab->size()) return !st_.active();
    const std::string& b = pv_.vocab->bytes(token);
    if (b.empty()) return !st_.active();   // a control token is not text
    if (!st_.accept(b, token)) return false;
    if (blocks_ || shared_header_) phase_ = Phase::answer;
    may_open_ = false;
    return true;
}

int Guard::scan(const int32_t* out, int rows, int first) {
    const auto t0 = std::chrono::steady_clock::now();
    int miss = -1;
    for (int t = first; t < rows; ++t)
        if (!feed(out[t])) { miss = t; break; }
    ++windows_;
    if (miss >= 0) ++misses_;
    ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    return miss;
}

void Guard::mask_bias(const std::vector<float>& user_bias, bool use_cache, std::vector<float>& bias) {
    st_.fill_mask(*pv_.vocab, mask_, use_cache);
    if (blocks_) {   // a reply of blocks before or after its answer: the tokens feed() takes there
        const auto allow = [&](int32_t t) { if (t >= 0 && (size_t) t < mask_.size()) mask_[(size_t) t] = 1; };
        if (thinking_) {
            std::fill(mask_.begin(), mask_.end(), (uint8_t) 1);
            for (int32_t e : pv_.vocab->end_ids())
                if (is_end(e)) mask_[(size_t) e] = 0;
        } else if (phase_ == Phase::between) {
            std::fill(mask_.begin(), mask_.end(), (uint8_t) 0);
            allow(pv_.block_header);
        } else if (phase_ == Phase::opened) {   // the grammar's first text, or a block's tag
            allow(pv_.answer_open);
            if (allow_think_) allow(pv_.think_open);
            if (calls_) {
                std::vector<uint8_t> call;
                call_after_header().fill_mask(*pv_.vocab, call, use_cache);
                for (size_t t = 0; t < mask_.size(); ++t) mask_[t] |= call[t];
            }
        } else if (phase_ == Phase::done) {
            std::fill(mask_.begin(), mask_.end(), (uint8_t) 0);
            for (int32_t e : pv_.vocab->end_ids())
                if (is_end(e)) allow(e);
        }
    } else if (shared_header_ && phase_ == Phase::opened) {
        if (pv_.answer_open >= 0) mask_[(size_t) pv_.answer_open] = 1;
        if (pv_.think_open >= 0 && allow_think_) mask_[(size_t) pv_.think_open] = 1;
    } else if (messages_ && phase_ == Phase::answer) {
        if (only_calls_ && st_.allows_end()) mask_[(size_t) pv_.think_close] = 1;
    } else if (messages_) {   // outside the answer and the calls: the tokens feed_lead() takes
        for (size_t t = 0; t < mask_.size(); ++t) {
            const std::string& b = pv_.vocab->bytes((int32_t) t);
            mask_[t] = phase_ == Phase::note ? !is_end((int32_t) t)
                                             : phase_ == Phase::lead && !b.empty() && lead_of(lead_ + b, false) >= 0;
        }
        if (phase_ != Phase::lead) mask_[(size_t) pv_.message] = 1;
        else if (lead_of(lead_, true) >= 0) mask_[(size_t) pv_.body] = 1;
    } else if (pv_.form.opens && st_.active()) {
        if (pv_.think_open >= 0) mask_[(size_t) pv_.think_open] = may_open_;
        if (pv_.think_close >= 0) mask_[(size_t) pv_.think_close] = 0;
    }
    if (pv_.call_open >= 0 && st_.active()) mask_[(size_t) pv_.call_open] = 0;
    const size_t n = mask_.size();
    bias.resize(n);
    const bool u = user_bias.size() == n;
    for (size_t i = 0; i < n; ++i) bias[i] = mask_[i] ? (u ? user_bias[i] : 0.0f) : -INFINITY;
}

std::string Guard::describe() const {
    char buf[160];
    std::snprintf(buf, sizeof buf, "%zu live stacks, %s, %s", st_.stack_elements().size(),
                  st_.accepting() ? "complete" : "incomplete", st_.dead() ? "dead end" : "open");
    return buf;
}

Redraw Guard::redraw(const std::vector<float>& user_bias, const DrawFn& draw, const LogitsFn& logits, int32_t& token) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto done = [&](Redraw r) {
        ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        return r;
    };
    const auto allowed = [](const std::vector<float>& b) {
        return std::any_of(b.begin(), b.end(), [](float v) { return v > -INFINITY; });
    };
    const auto dead = [&] {
        granite::log::error("granite grammar", "no token is allowed here (%s); the reply ends", describe().c_str());
        on_ = false;
        return done(Redraw::dead);
    };
    std::vector<float> bias;
    mask_bias(user_bias, true, bias);
    if (!allowed(bias)) return dead();
    int32_t t = 0;
    if (!draw(bias, t)) return done(Redraw::failed);
    if (feed(t)) { token = t; return done(Redraw::drawn); }
    granite::log::warn("granite grammar", "a masked draw was refused by the grammar (token %d, %s); drawing again", (int) t,
                      describe().c_str());
    mask_bias(user_bias, false, bias);
    if (!allowed(bias)) return dead();
    if (!draw(bias, t)) return done(Redraw::failed);
    if (feed(t)) { token = t; return done(Redraw::drawn); }
    // still refused: the likeliest token the grammar accepts, tried best first (a few, in case the mask and accept differ)
    std::vector<float> lg;
    if (!logits(lg) || lg.size() != bias.size()) return done(Redraw::failed);
    std::vector<uint32_t> cand;
    for (size_t i = 0; i < bias.size(); ++i) {
        lg[i] += bias[i];
        if (lg[i] > -INFINITY && lg[i] < INFINITY) cand.push_back((uint32_t) i);   // not -inf, not nan
    }
    const size_t k = std::min<size_t>(cand.size(), 8);
    std::partial_sort(cand.begin(), cand.begin() + (std::ptrdiff_t) k, cand.end(),
                      [&](uint32_t a, uint32_t b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    for (size_t i = 0; i < k; ++i) {
        if (!feed((int32_t) cand[i])) continue;
        token = (int32_t) cand[i];
        ++fallbacks_;
        granite::log::warn("granite grammar", "the draw was refused again; token %d is the likeliest the grammar accepts", (int) token);
        return done(Redraw::fallback);
    }
    return dead();
}

}  // namespace granite::program::grammar
