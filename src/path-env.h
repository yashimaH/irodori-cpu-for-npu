#pragma once

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

namespace irodori {

inline std::filesystem::path path_from_env(const char * name) {
#ifdef _WIN32
    const std::wstring key(name, name + std::strlen(name));
    const wchar_t * value = _wgetenv(key.c_str());
#else
    const char * value = std::getenv(name);
#endif
    return value ? std::filesystem::path(value) : std::filesystem::path();
}

inline std::filesystem::path home_dir() {
    auto home = path_from_env("HOME");
#ifdef _WIN32
    if (home.empty()) home = path_from_env("USERPROFILE");
#endif
    return home;
}

}  // namespace irodori
