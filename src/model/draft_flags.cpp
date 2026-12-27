// src/model/draft_flags.cpp - the flags every model with a drafter takes (granite/model/flags.hpp).
#include "granite/core/diag.hpp"
#include "granite/model/flags.hpp"
#include "granite/program/options.hpp"

namespace granite::model {

bool parse_draft_flag(const std::string& a, FlagArgs& args, program::CommonOptions& o) {
    if (a == "--spec") {
        o.spec = flag_integer<int>("--spec", args.next("--spec"));
        o.spec_given = true;
    } else if (a == "--drafter") {
        o.drafter = args.next("--drafter");
    } else if (a == "--draft-log") {
        core::diagnostics().draft_log = args.next("--draft-log");
    } else {
        return false;
    }
    return true;
}

}  // namespace granite::model
