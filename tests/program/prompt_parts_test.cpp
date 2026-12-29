// tests/program/prompt_parts_test.cpp - where a prompt read from token 0 places the chain's root, and where a prompt's
// first window starts (header-only, CPU).
#include "program/serve/prompt_parts.hpp"

#include <cstdio>
#include <string>
#include <vector>

using granite::program::serve::first_window_at;
using granite::program::serve::field_number;
using granite::program::serve::id_list;
using granite::program::serve::is_request_line;
using granite::program::serve::position_of;
using granite::program::serve::question_fits;
using granite::program::serve::root_boundary;
using granite::program::serve::token_at_byte;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
constexpr int64_t kTurn = 9, kSystem = 1, kUser = 2, kReply = 3, kText = 5;
// a turn: the turn token, its role, `len` tokens of text
void turn(std::vector<int64_t>& ids, int64_t role, int len) {
    ids.push_back(kTurn);
    ids.push_back(role);
    ids.insert(ids.end(), (size_t) len, kText);
}
}  // namespace

int main() {
    // Qwen: the turn token opens every turn, the reply's too
    std::vector<int64_t> chat;
    turn(chat, kSystem, 3000);
    const int64_t user_at = (int64_t) chat.size();
    turn(chat, kUser, 500);
    const int64_t reply_at = (int64_t) chat.size();
    turn(chat, kReply, 4);
    const int64_t n = (int64_t) chat.size();
    check(root_boundary(chat, n - 1, kTurn, kReply, 2048) == user_at, "a system prompt: the root at its end, read from the last token");
    check(root_boundary(chat, reply_at, kTurn, kReply, 2048) == user_at, "a system prompt: the root at its end, read to the reply header");
    check(root_boundary(chat, n - 1, kTurn, kReply, 4096) == -1, "a system prompt shorter than the minimum: no root");
    check(root_boundary(chat, n - 1, kTurn, kReply, 0) == -1, "a minimum of 0: never a root");

    std::vector<int64_t> lone;   // a user turn and the reply's header, no system turn
    turn(lone, kUser, 5000);
    turn(lone, kReply, 4);
    check(root_boundary(lone, (int64_t) lone.size() - 1, kTurn, kReply, 2048) == -1,
          "no system turn: the reply's header is no root");
    check(root_boundary(lone, (int64_t) lone.size() - 1, kTurn, -1, 2048) == 5002,
          "a template whose turn token opens no reply: the first boundary is the root");

    // DeepSeek: the turn token opens the user's turn only, so a first chat's root is the system prompt's end
    std::vector<int64_t> ds(3000, kText);
    ds.push_back(kTurn);
    ds.insert(ds.end(), 400, kText);
    ds.push_back(kReply);
    check(root_boundary(ds, (int64_t) ds.size() - 1, kTurn, -1, 2048) == 3000, "a user-turn token: the root at the system prompt's end");

    // the first window: the last prompt token, and a short text tail before it when the model's window holds it
    check(first_window_at(514, 509, 16, true, -1) == 509, "a tail of five rows in a window of sixteen: the window starts at the read's stop");
    check(first_window_at(514, 498, 16, true, -1) == 498, "a tail that fills the window");
    check(first_window_at(514, 497, 16, true, -1) == 513, "a tail one row too long: the last token alone");
    check(first_window_at(514, 509, 1, true, -1) == 513, "a window of one row: the last token alone");
    check(first_window_at(514, 509, 16, false, -1) == 513, "a tail with a picture's rows: the last token alone");
    check(position_of("0") == 0 && position_of("524287") == 524287 && position_of("-1") == -1, "a position");
    check(position_of("") == -2 && position_of("abc") == -2 && position_of("12x") == -2 && position_of("1 2") == -2, "no position");
    check(first_window_at(514, 513, 16, true, -1) == 513, "nothing left to read: the last token alone");
    check(first_window_at(514, 509, 16, true, 513) == 513, "a tail whose last token alone is read with the edit: the last token alone");
    check(first_window_at(514, 509, 16, true, 509) == 509 && first_window_at(514, 509, 16, true, 0) == 509, "a tail read with the edit");

    // ASK ids=<id,...> letters=<id,...>: each key's list ends where the next key starts
    std::vector<int32_t> got;
    std::string why;
    check(id_list("ASK ids=1,2,3 letters=32,33", "ids=", got, why) && got == std::vector<int32_t>{1, 2, 3}, "a list of ids");
    check(id_list("ASK ids=1,2,3 letters=32,33", "letters=", got, why) && got == std::vector<int32_t>{32, 33}, "the next key's");
    check(id_list("ASK ids=7", "ids=", got, why) && got == std::vector<int32_t>{7}, "one id");
    got.clear();
    check(!id_list("ASK letters=1", "ids=", got, why) && got.empty(), "a key that is not there");
    check(!id_list("ASK ids= letters=1", "ids=", got, why) && got.empty(), "an empty list");
    check(!id_list("ASK ids=1,x,3 letters=1", "ids=", got, why) && got.empty(), "a list with something else in it");
    check(!id_list("ASK ids=1,-2 letters=1", "ids=", got, why) && got.empty(), "a list with a token that is no id");
    check(!id_list("ASK ids=1,3000000000 letters=1", "ids=", got, why) && got.empty(), "an id past what one holds");
    check(!id_list("ASK xids=1 letters=2", "ids=", got, why) && got.empty(), "a key that is the tail of another word");
    check(id_list("ASK n=3 ids=1 letters=2", "ids=", got, why) && got == std::vector<int32_t>{1}, "a list after the tag");

    // ASK n=<tag>: the client's own number for a question, given back with its answer
    check(field_number("ASK n=7 ids=1", "n=") == 7 && field_number("ASK n=0 ids=1", "n=") == 0, "a tag");
    check(field_number("ASK ids=1", "n=") == -1 && field_number("ASK xn=7 ids=1", "n=") == -1, "no tag");
    check(field_number("ASK n= ids=1", "n=") == -2 && field_number("ASK n=x ids=1", "n=") == -2, "a tag that is no number");

    // a question of `rows` rows read from `pos` fits a context of `max_context` positions, and not one more
    check(question_fits(4000, 96, 4096) && !question_fits(4000, 97, 4096), "a question that fills the context");
    check(!question_fits(4000, 0, 4096) && !question_fits(-1, 10, 4096), "no rows, or nowhere to read them");

    // the request lines both the reader thread and the command loop count
    check(is_request_line("GEN 40 1,2") && is_request_line("GENI 40 1,2") && is_request_line("BGENT 0 40 11"),
          "a request's verb");
    check(!is_request_line("GENERATE 1") && !is_request_line("PROMPT 11") && !is_request_line("ASK n=1 ids=1") &&
          !is_request_line("GEN") && !is_request_line(""), "a line that writes no reply");

    // a byte of the text as a token of the prompt: the id is the count of bytes it spells
    const std::vector<int32_t> spelled{4, 1, 0, 3, 2};
    const auto bytes = [](int32_t id) { return std::string((size_t) id, 'x'); };
    check(token_at_byte(spelled, 0, bytes) == 0 && token_at_byte(spelled, 4, bytes) == 1 && token_at_byte(spelled, 8, bytes) == 4,
          "a byte where a token starts");
    check(token_at_byte(spelled, 5, bytes) == 2, "a token without bytes starts where the next one does");
    check(token_at_byte(spelled, 2, bytes) == -1 && token_at_byte(spelled, 9, bytes) == -1, "a byte inside a token");
    check(token_at_byte(spelled, 10, bytes) == -1 && token_at_byte({}, 0, bytes) == -1, "a byte past the text");
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
