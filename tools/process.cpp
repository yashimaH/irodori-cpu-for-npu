#include "process.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char ** environ;
#endif

namespace irodori {

#ifdef _WIN32
namespace {

std::wstring wide(const std::string & text) {
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), (int) text.size(), nullptr, 0);
    std::wstring result(n, L'\0');
    if (n) MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), (int) text.size(), result.data(), n);
    return result;
}

std::string quote_win_arg(const std::string & a) {
    if (!a.empty() && a.find_first_of(" \t\n\v\"") == std::string::npos) return a;
    std::string out = "\"";
    for (size_t i = 0; i < a.size();) {
        size_t bs = 0;
        while (i < a.size() && a[i] == '\\') { bs++; i++; }
        if (i == a.size()) {
            out.append(bs * 2, '\\');
        } else if (a[i] == '"') {
            out.append(bs * 2 + 1, '\\');
            out.push_back('"');
            i++;
        } else {
            out.append(bs, '\\');
            out.push_back(a[i++]);
        }
    }
    out.push_back('"');
    return out;
}

}  // namespace

Finished run(const std::vector<std::string> & args, bool capture, ChildStderr errors) {
    Finished f;
    if (args.empty()) return f;
    std::string cmdline;
    for (size_t i = 0; i < args.size(); i++) {
        if (i) cmdline.push_back(' ');
        cmdline += quote_win_arg(args[i]);
    }
    auto command = wide(cmdline);
    if (command.empty()) return f;
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE nul_in = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE nul_err = INVALID_HANDLE_VALUE;
    if (errors == ChildStderr::Discard) {
        nul_err = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    }
    HANDLE pipe_r = nullptr, pipe_w = nullptr;
    if (capture) {
        if (!CreatePipe(&pipe_r, &pipe_w, &sa, 0)) {
            if (nul_in != INVALID_HANDLE_VALUE) CloseHandle(nul_in);
            if (nul_err != INVALID_HANDLE_VALUE) CloseHandle(nul_err);
            return f;
        }
        SetHandleInformation(pipe_r, HANDLE_FLAG_INHERIT, 0);
    }
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nul_in;
    si.hStdOutput = capture ? pipe_w : GetStdHandle(STD_ERROR_HANDLE);
    si.hStdError = errors == ChildStderr::Discard ? nul_err : GetStdHandle(STD_ERROR_HANDLE);
    if (errors == ChildStderr::Merge) si.hStdError = si.hStdOutput;
    PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);
    if (capture) CloseHandle(pipe_w);
    if (nul_in != INVALID_HANDLE_VALUE) CloseHandle(nul_in);
    if (nul_err != INVALID_HANDLE_VALUE) CloseHandle(nul_err);
    if (!ok) {
        if (capture) CloseHandle(pipe_r);
        return f;
    }
    if (capture) {
        char buffer[4096];
        DWORD n = 0;
        while (ReadFile(pipe_r, buffer, sizeof buffer, &n, nullptr) && n > 0) f.out.append(buffer, n);
        CloseHandle(pipe_r);
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    f.code = (int) code;
    return f;
}

bool on_path(const std::string & program) {
    const auto name = wide(program);
    if (name.empty()) return false;
    wchar_t buf[MAX_PATH];
    return SearchPathW(nullptr, name.c_str(), L".exe", MAX_PATH, buf, nullptr) ||
           SearchPathW(nullptr, name.c_str(), nullptr, MAX_PATH, buf, nullptr);
}
#else
Finished run(const std::vector<std::string> & args, bool capture, ChildStderr errors) {
    Finished f;
    int pipe_fds[2] = {-1, -1};
    if (capture && pipe(pipe_fds) != 0) return f;
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0);
    if (capture) {
        posix_spawn_file_actions_adddup2(&actions, pipe_fds[1], 1);
        posix_spawn_file_actions_addclose(&actions, pipe_fds[0]);
        posix_spawn_file_actions_addclose(&actions, pipe_fds[1]);
    } else {
        posix_spawn_file_actions_adddup2(&actions, 2, 1);
    }
    if (errors == ChildStderr::Discard) posix_spawn_file_actions_addopen(&actions, 2, "/dev/null", O_WRONLY, 0);
    if (errors == ChildStderr::Merge) posix_spawn_file_actions_adddup2(&actions, 1, 2);
    std::vector<char *> argv;
    for (const std::string & a : args) argv.push_back(const_cast<char *>(a.c_str()));
    argv.push_back(nullptr);
    pid_t pid = 0;
    const int spawned = posix_spawnp(&pid, argv[0], &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (capture) close(pipe_fds[1]);
    if (spawned != 0) {
        if (capture) close(pipe_fds[0]);
        return f;
    }
    if (capture) {
        char buffer[4096];
        for (ssize_t n; (n = read(pipe_fds[0], buffer, sizeof buffer)) != 0;) {
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) break;
            f.out.append(buffer, (size_t) n);
        }
        close(pipe_fds[0]);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    f.code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    return f;
}

bool on_path(const std::string & program) {
    const char * path = std::getenv("PATH");
    if (!path) return false;
    const std::string all = path;
    for (size_t at = 0; at <= all.size();) {
        const size_t end = std::min(all.find(':', at), all.size());
        const std::string candidate = (end > at ? all.substr(at, end - at) : std::string(".")) + "/" + program;
        if (access(candidate.c_str(), X_OK) == 0) return true;
        at = end + 1;
    }
    return false;
}
#endif

}  // namespace irodori
