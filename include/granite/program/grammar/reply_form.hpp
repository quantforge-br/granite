// granite/program/grammar/reply_form.hpp - where a model's reply holds its thinking, for the grammar guard.
#pragma once

#include <string>

namespace granite::program::grammar {

/// The tokens of a reply's thinking, by text. The default is a <think> ... </think> block before the answer. A reply
/// made of blocks names `header` too: every block opens with it, then `think_open` (a thinking block) or `answer_open`
/// (the answer; the model may also write the answer right after the header), and `think_close` ends a block. The guard
/// lets any number of thinking blocks through and holds the grammar to the answer block, whose end it allows, as an end
/// token, only once the grammar is complete (as llama.cpp's parser for such a reply: zero or more header + thinking,
/// then header + text + the value + end).
///
/// A model that writes think_open itself says so in `opens`: one thinking block may then come before the answer, and
/// its tokens are refused inside the answer, where the server would read them as thinking.
///
/// A reply made of messages names `body` too. Each message is the token `header`, the text `name`, a recipient, the token
/// `body` and its text, ended by the token think_close; the prompt ends after the first `name`. The recipients are text:
/// think_open, answer_open, note_open (free text ahead of a call) and call_to + a tool's name. The grammar holds the
/// answer's message and the calls'; after a note or a call only calls follow.
struct ReplyForm {
    std::string think_open = "<think>", think_close = "</think>";
    std::string header, answer_open;
    bool opens = false;
    std::string body, name, note_open, call_to;
};

/// The running model's form (the default until a model sets its own); vocab_from_pack reads it.
void set_reply_form(const ReplyForm& form);
const ReplyForm& reply_form();

}  // namespace granite::program::grammar
