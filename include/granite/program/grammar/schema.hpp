// include/granite/program/grammar/schema.hpp - GBNF text built from a JSON schema or from a tool list.
//
// json_schema_to_gbnf is llama.cpp's json-schema-to-grammar: the same schema keywords and, but for the cases that
// tests/program/grammar_llama_schema_test.cpp names, the same grammar text (type, enum, const,
// properties/required/additionalProperties, items/prefixItems, minItems/maxItems, minLength/maxLength, integer
// minimum/maximum, pattern, format, anyOf/oneOf/allOf, local $ref). What llama.cpp ignores is ignored here too:
// uniqueItems, number bounds, a pattern that is not anchored or has no grammar form (any string is accepted); what it
// refuses (a $ref outside the document) is refused, and so is a schema nested too deep.
//
// tool_call_gbnf writes the tool-call text the server parses:
//   <tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n</tool_call>
// where VALUE follows the declared type: raw text for strings (anything but a closing </parameter>), JSON otherwise.
// The parameters come in any order: each required one once (up to max_permute of them), the optional ones anywhere and
// repeatable. The members of a JSON object in a call are as free; a JSON answer keeps the declared order.
#pragma once

#include "granite/program/grammar/tool_form.hpp"

#include <memory>
#include <string>

#include "granite/program/grammar/grammar.hpp"

namespace granite::program::grammar {

/// GBNF with a `root` rule for the schema (JSON text). Empty with `err` set on bad JSON or an unresolvable $ref.
std::string json_schema_to_gbnf(const std::string& schema_json, std::string& err);

struct ToolGrammarOptions {
    size_t max_permute = 6;          ///< required members in any order up to this many (at least 1); more keep the declared order
    bool multiple_calls = true;      ///< more than one call
    std::string answer_schema;       ///< a JSON schema: the root also takes one JSON value of it instead of calls
    ToolTags tags;                   ///< the form's tags to write as token references
};

/// `tools_json` is an array of {name, parameters:{properties, required}} (or the OpenAI {type:"function",
/// function:{...}} wrapper). Empty with `err` set on bad input or an empty list.
std::string tool_call_gbnf(const std::string& tools_json, const ToolGrammarOptions& opt, std::string& err);

/// What the engine needs for one request: the parsed grammar and when it starts.
struct RequestGrammar {
    std::shared_ptr<const Grammar> grammar;   ///< null: nothing to enforce
    Triggers triggers;                        ///< empty: enforce from the first answer token
    bool think = true;                        ///< "think": false, the request's thinking is off (where the model opens it)
    /// A JSON answer with tools, for a reply of blocks or messages (reply_form().header): `grammar` is then the JSON
    /// alone, `calls` the calls, which have blocks or messages of their own, and `tools` their names.
    std::shared_ptr<const Grammar> calls;
    std::vector<std::string> tools;
};

/// Builds the grammar from the request's "grammar" JSON object:
///   {"kind":"tools","tools":[<OpenAI tool objects>],"tool_choice":<as received>}   lazy, from the form's trigger
///   {"kind":"json_schema","schema":{...}}                                          from the first answer token
///   {"kind":"json_object"}                                                         any JSON object
/// Any of them may say "think": false (the request's thinking is off).
/// A json_schema or json_object request may carry "tools" too: from the first answer token, either tool calls or the
/// JSON value. tool_choice "none" gives a null grammar; a named choice keeps only that tool. A null grammar with empty `err` is
/// not an error; an unusable request sets `err`. A call whose opening is one of `tags` starts at that token.
RequestGrammar grammar_from_request(const std::string& grammar_json, std::string& err, const ToolTags& tags = {});

}  // namespace granite::program::grammar
