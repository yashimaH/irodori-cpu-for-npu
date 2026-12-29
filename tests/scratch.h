#pragma once

#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>

namespace irodori::test {

struct Scratch {
    std::filesystem::path dir;

    Scratch() {
        dir = std::filesystem::temp_directory_path() / ("irodori-check-" + std::to_string(std::random_device{}()));
        if (!std::filesystem::create_directory(dir)) throw std::runtime_error("cannot make temporary directory");
    }
    ~Scratch() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    Scratch(const Scratch &) = delete;
    Scratch & operator=(const Scratch &) = delete;
};

}  // namespace irodori::test
