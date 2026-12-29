// irodori-cpu: Irodori-TTS v5-Small and its distillations on the CPU.

#include <cstdio>
#include <exception>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>
#endif

#include "models.h"
#include "serve.h"
#include "update.h"
#include "version.h"
#include "voice.h"

namespace {

const char * kUsage =
    "usage: irodori-cpu COMMAND ...\n"
    "  worker MODEL [options]           answers JSON Lines on stdin as speech.cpp's speech worker does\n"
    "  serve MODEL [MODEL] [options]    serves OpenAI's speech API over HTTP on 127.0.0.1:8080\n"
    "  say MODEL --text TEXT -o OUT.wav speaks a text into a WAVE file\n"
    "  options MODEL [--json]           lists the options a request and the command line take\n"
    "  pull NAME[:TYPE]...              fetches models or fast-24k and prints their paths\n"
    "  voice [--lufs X | --keep-loudness] [--model MODEL] REF.wav... OUT.voice.gguf\n"
    "                                   makes a voice file from recordings\n"
    "  update [--check]                 installs the latest release\n"
    "  --version\n"
    "MODEL is a .gguf file or one of irodori-tts-v5-mf, irodori-tts-v5, irodori-tts-v5-pdd4 and irodori-tts-v5-pdd2,\n"
    "with :q8_0 (the default) or :f16.\n";

}  // namespace

int main(int argc, char ** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    std::vector<std::string> utf8_args;
    std::vector<char *> utf8_argv;
    int wargc = 0;
    if (LPWSTR * wargv = CommandLineToArgvW(GetCommandLineW(), &wargc)) {
        utf8_args.reserve(wargc);
        utf8_argv.reserve(wargc + 1);
        for (int i = 0; i < wargc; i++) {
            const int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            std::string s(n > 0 ? (size_t) (n - 1) : 0, '\0');
            if (n > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), n, nullptr, nullptr);
            utf8_args.push_back(std::move(s));
        }
        LocalFree(wargv);
        for (std::string & s : utf8_args) utf8_argv.push_back(s.data());
        utf8_argv.push_back(nullptr);
        argc = wargc;
        argv = utf8_argv.data();
    }
#endif
    const std::string command = argc > 1 ? argv[1] : "";
    if (command == "worker" || command == "say" || command == "serve" || command == "options") return irodori::serve(argc, argv);
    try {
        if (command == "--version" || command == "version") {
            std::printf("irodori-cpu %s\n", IRODORI_CPU_VERSION);
            return 0;
        }
        if (command == "pull") {
            if (argc < 3) throw std::runtime_error("usage: irodori-cpu pull NAME[:TYPE]...");
            for (int i = 2; i < argc; i++) std::printf("%s\n", irodori::pull(argv[i]).u8string().c_str());
            return 0;
        }
        if (command == "voice") return irodori::voice(argc, argv);
        if (command == "update") return irodori::update(argc, argv);
        const bool help = command.empty() || command == "--help" || command == "-h";
        std::fprintf(help ? stdout : stderr, "%sOptions for worker, say and serve:\n%s", kUsage, irodori::kBackendOptions);
        return help ? 0 : 2;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
