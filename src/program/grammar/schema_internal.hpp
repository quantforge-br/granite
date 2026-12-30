// src/program/grammar/schema_internal.hpp - the JSON schema tree and the converter from it to GBNF. A port of
// llama.cpp's common/json-schema.cpp (schema -> tree) and common/json-schema-to-grammar.cpp (tree -> GBNF);
// what it writes otherwise is in tests/program/grammar_llama_schema_test.cpp. Internal to the grammar library.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "json_value.hpp"

namespace granite::program::grammar {

__extension__ typedef __int128 WideInt;   // an integer bound: those of int64 and uint64, and their negatives

struct SchemaNode;
using SchemaPtr = std::unique_ptr<SchemaNode>;

struct SchemaProperty {
    std::string name;
    SchemaPtr schema;
    bool required = false;
};

struct SchemaNode {
    enum Kind { Any, Ref, AnyOf, AllOf, Const, Enum, Null, Boolean, Number, Integer, String, Array, Tuple, Object };
    enum Format { FormatNone, FormatUuid, FormatDate, FormatTime, FormatDateTime };

    Kind kind = Any;
    // Ref: the $ref text and its target (owned by SchemaDocument::refs); without a text it stands for the target in place
    std::string ref;
    const SchemaNode* target = nullptr;
    // AnyOf / AllOf alternatives, Tuple items
    std::vector<SchemaPtr> children;
    // Const (one value) / Enum
    std::vector<JsonValue> values;
    // Integer bounds, inclusive; none: open
    std::optional<WideInt> minimum, maximum;
    // String
    std::string pattern;
    Format format = FormatNone;
    int min_length = 0;
    int max_length = -1;
    // Array: the item schema
    SchemaPtr items;
    int min_items = 0;
    int max_items = -1;
    // Object
    std::vector<SchemaProperty> properties;
    SchemaPtr additional_properties;   ///< null when not allowed
    bool closed = false;               ///< it is written that they are not allowed
    std::vector<std::string> required;   ///< as written, of an Any too: in an allOf, names of any branch's properties
};

struct SchemaDocument {
    SchemaPtr root;
    std::map<std::string, SchemaPtr> refs;
    std::map<std::string, std::string> texts;   ///< each of `refs` as the JSON it was written in
};

/// One level of a recursive walk over a schema, through its $refs too. Throws before the walk would leave the stack.
class SchemaLevel {
public:
    explicit SchemaLevel(int& depth) : depth_(depth) {
        if (++depth_ > kMax) throw std::runtime_error("the schema is nested more than " + std::to_string(kMax) + " levels deep, its $refs followed");
    }
    ~SchemaLevel() { --depth_; }
    SchemaLevel(const SchemaLevel&) = delete;
    SchemaLevel& operator=(const SchemaLevel&) = delete;

private:
    static constexpr int kMax = 500;
    int& depth_;
};

/// Builds the tree for `schema`; `root` is the document that local $refs point into (the schema itself when null).
/// Throws std::runtime_error with llama.cpp's message when the schema is outside the supported subset.
SchemaDocument build_schema_document(const JsonValue& schema, const JsonValue* root = nullptr);

/// GBNF text for a literal string, quoted and escaped.
std::string gbnf_format_literal(const std::string& literal);

class SchemaConverter {
public:
    SchemaConverter();

    /// Adds a rule (the name is made safe; an existing rule with other content gets a numeric suffix); returns the name.
    std::string add_rule(const std::string& name, const std::string& rule);
    /// Adds the rules for a document's schema under `name` and returns the rule name. A $ref's rules are shared with the
    /// earlier documents, unless one of them has another definition under a $ref of this one.
    std::string add_schema(const std::string& name, const SchemaDocument& doc);
    /// From now on add_schema takes an object's members in any order (any_order below); 0: in the declared order again.
    void members_in_any_order(size_t max_permute);
    /// A sequence of members in any order: each of `required` once, those of `optional` anywhere and repeatable, `sep`
    /// between two. More than `max_permute` required ones keep the declared order among themselves (a rule for each set
    /// still to write). The members and `sep` are GBNF; "" when there are no members.
    std::string any_order(const std::string& name, const std::vector<std::string>& required, const std::vector<std::string>& optional,
                          const std::string& sep, size_t max_permute);
    /// Throws std::invalid_argument when the schema produced errors.
    void check_errors();
    std::string format_grammar() const;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

/// The grammar for a whole document (rule `root`), as llama.cpp's json_schema_to_grammar. Throws std::invalid_argument.
std::string schema_document_to_gbnf(const SchemaDocument& doc);

}  // namespace granite::program::grammar
