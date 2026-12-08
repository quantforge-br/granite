// include/granite/model/flags.hpp - the argument cursor a model's flags read their values from, and the flags every
// model with a drafter takes.
#pragma once

#include "granite/log.hpp"

#include <cstdlib>
#include <string>

namespace granite::program {
struct CommonOptions;
}

namespace granite::model {

class FlagArgs {
public:
    FlagArgs(int argc, char** argv, int& i) : argc_(argc), argv_(argv), i_(i) {}
    /// The next argument, the value of flag `what`; a flag without one ends the program.
    const char* next(const char* what) {
        if (i_ + 1 >= argc_) {
            granite::log::error("granite", "%s needs a value", what);
            std::exit(2);
        }
        return argv_[++i_];
    }
    /// The next argument, for a flag whose value is optional, or null; take() consumes it.
    const char* peek() const { return i_ + 1 < argc_ ? argv_[i_ + 1] : nullptr; }
    void take() { ++i_; }

private:
    int argc_;
    char** argv_;
    int& i_;
};

/// --spec N (the rows a decode window may hold), --drafter FILE and --draft-log FILE (one line per verify window): false
/// when `a` is none of them.
bool parse_draft_flag(const std::string& a, FlagArgs& args, program::CommonOptions& o);

}  // namespace granite::model
