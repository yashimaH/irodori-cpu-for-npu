#pragma once

#ifdef _MSC_VER
#if __has_include(<../ucrt/process.h>)
#include <../ucrt/process.h>
#endif
#endif

#include <string>
#include <vector>

namespace irodori {

struct Finished {
    int code = -1;  // -1 when the program could not start
    std::string out;
};

enum class ChildStderr { Inherit, Discard, Merge };

// Child stdout goes to this process's stderr unless captured. Merge sends stderr to the same destination.
Finished run(const std::vector<std::string> & args, bool capture, ChildStderr errors = ChildStderr::Inherit);

// Whether a program is on PATH.
bool on_path(const std::string & program);

}  // namespace irodori
