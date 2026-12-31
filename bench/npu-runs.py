"""Times the CPU against the XDNA2 NPU with one NPU build, on Windows or Linux, with Python's standard library alone.

    python bench/npu-runs.py OUT.jsonl BUILD_DIR MODEL.gguf [--threads 4,12] [--rows 16,37,...] [--rounds 3]
        [--parallel 1,2] [--decoder fast-24k] [--precision int8] [--only step|worker]

BUILD_DIR holds irodori-cpu and stage-profile (build-npu/Release with MSVC). Close other programs first. The CPU and the
NPU take turns, the order reversed every other round, and medians are compared.

step    One warm DiT step for each number of rows and threads, every large product on the device whatever its rows
        (IRODORI_NPU_MIN_ROWS=1), and the rows from which the NPU is faster. A row is a frame, 1/25 s of speech; guidance
        multiplies the rows. A run more with IRODORI_NPU_PROF=1 splits the NPU's time into packing the input, waiting for
        the shared mutex, building a shape's instructions, the device and unpacking.
worker  Whole requests at the default cutoff: the load, the first request against the same one again, three lengths of
        text, eight requests at once for each --parallel, and the peak memory.

Every run goes to OUT.jsonl as it ends; the tables are printed.
"""
import argparse
import base64
import ctypes
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time

TEXTS = {
    "short": "今日はいい天気ですね。",
    "medium": "駅前の新しいパン屋さんは、朝七時から開いているそうです。明日、一緒に行ってみませんか。",
    "long": "今日はとてもいい天気なので、駅前の新しいパン屋さんまで歩いて、焼きたてのパンを買ってから、公園でゆっくり朝ごはんを"
            "食べました。そのあと図書館に寄って、前から読みたかった本を三冊借りて、夕方まで窓ぎわの席で静かに読んでいました。",
}
SETS = ("cpu", "npu")
PROF = re.compile(r"\[npu_gemm\].*: (.*) ms")


def numbers(text):
    return [int(n) for n in text.split(",")]


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("out")
parser.add_argument("build")
parser.add_argument("model")
parser.add_argument("--threads", type=numbers, default=[4, 12])
parser.add_argument("--rows", type=numbers, default=[16, 37, 60, 80, 120, 160, 256, 300, 512])
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--repeats", type=int, default=12, help="warm steps in a run of stage-profile")
parser.add_argument("--parallel", type=numbers, default=[1, 2])
parser.add_argument("--decoder", help="the worker's --codec-decoder")
parser.add_argument("--precision", default="int8")
parser.add_argument("--only", choices=["step", "worker"])
args = parser.parse_args()
log = open(args.out, "a", encoding="utf-8")


def record(**row):
    log.write(json.dumps(row, ensure_ascii=False) + "\n")
    log.flush()


def program(name):
    return os.path.join(args.build, name + (".exe" if os.name == "nt" else ""))


def environment(**changes):
    env = {k: v for k, v in os.environ.items() if not k.startswith("IRODORI_") or k in ("IRODORI_NPU_XCLBIN", "IRODORI_FAST_DECODER")}
    return {**env, **changes}


def machine():
    if os.name == "nt":
        ctypes.windll.kernel32.GetTickCount64.restype = ctypes.c_uint64
        up = ctypes.windll.kernel32.GetTickCount64() / 1000
    else:
        up = float(open("/proc/uptime").read().split()[0])
    here = os.path.dirname(os.path.abspath(__file__))
    commit = subprocess.run(["git", "-C", here, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"date": time.strftime("%Y-%m-%d %H:%M"), "boot": time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() - up)),
            "system": platform.platform(), "cpu": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count(),
            "checkout": commit, "model": os.path.basename(args.model), "precision": args.precision}


def rounds():
    for r in range(args.rounds):
        for s in SETS if r % 2 == 0 else reversed(SETS):
            yield r, s


def table(head, rows):
    cells = [[str(c) for c in row] for row in [head, *rows]]
    widths = [max(map(len, column)) for column in zip(*cells)]
    for row in cells:
        print("  ".join(c.rjust(w) for c, w in zip(row, widths)))
    print(flush=True)


def chosen(stderr, wanted):
    """Stops where the run used the other device than the one asked for."""
    kernels = re.search(r"kernels: (\S+)", stderr)
    if not kernels or (kernels[1] == "npu") != (wanted == "npu"):
        sys.exit(f"{wanted} did not run:\n{stderr}")
    return kernels[1]


def profile(which, threads, rows, prof=False):
    env = environment(IRODORI_PRECISION=args.precision)
    if which == "npu":
        env.update(IRODORI_KERNELS="npu", IRODORI_NPU_MIN_ROWS="1", **({"IRODORI_NPU_PROF": "1"} if prof else {}))
    run = subprocess.run([program("stage-profile"), args.model, "dit", str(threads), str(rows), str(args.repeats)],
                         capture_output=True, encoding="utf-8", errors="replace", env=env)
    if run.returncode:
        sys.exit(run.stderr)
    kernels = chosen(run.stderr, which)
    lines = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
    return kernels, lines[-1]["total_ms"], {x["operation"]: x["ms"] for x in lines[:-1]}, run.stderr


def split(stderr):
    """The NPU's milliseconds a warm step by part, and what building the shapes took in the first step."""
    calls = [{k: float(v) for k, v in (part.split("=") for part in m[1].split())} for m in PROF.finditer(stderr)]
    step = len(calls) // (args.repeats + 1)
    parts = {k: round(sum(c[k] for c in calls[step:]) / args.repeats, 2) for k in calls[0]}
    parts["first_build"] = round(sum(c["build"] for c in calls[:step]), 2)
    return parts


def crossover(rows, cpu, npu):
    """The least rows from which the NPU is faster at every larger number measured, between two of them linearly."""
    gain = [c - n for c, n in zip(cpu, npu)]
    if gain[-1] <= 0:
        return None
    at = len(gain) - 1
    while at > 0 and gain[at - 1] > 0:
        at -= 1
    if at == 0:
        return rows[0]
    return round(rows[at - 1] + (rows[at] - rows[at - 1]) * -gain[at - 1] / (gain[at] - gain[at - 1]))


def steps():
    counts = sorted(args.rows)
    for threads in args.threads:
        times = {(s, n): [] for s in SETS for n in counts}
        for r, which in rounds():
            for n in counts:
                kernels, ms, operations, _ = profile(which, threads, n)
                times[which, n].append(ms)
                record(kind="step", set=kernels, threads=threads, rows=n, round=r, ms=ms, operations=operations)
        shown, medians = [], {s: [statistics.median(times[s, n]) for n in counts] for s in SETS}
        for i, n in enumerate(counts):
            parts = split(profile("npu", threads, n, prof=True)[3])
            record(kind="split", threads=threads, rows=n, **parts)
            shown.append([n, *(f"{medians[s][i]:.2f} ({min(times[s, n]):.2f}-{max(times[s, n]):.2f})" for s in SETS),
                          f"{medians['cpu'][i] / medians['npu'][i]:.2f}", *parts.values()])
        print(f"One DiT step, {threads} threads, ms: median (range), then the NPU's parts")
        table(["rows", "cpu", "npu", "cpu/npu", *parts], shown)
        least = crossover(counts, medians["cpu"], medians["npu"])
        record(kind="crossover", threads=threads, rows=least)
        print(f"{threads} threads: " + (f"the NPU is faster from about {least} rows (IRODORI_NPU_MIN_ROWS={least})" if least
                                         else "the CPU is faster at the most rows measured") + "\n", flush=True)


def peak_mib(proc):
    """Waits for the process and returns its peak resident memory (Windows: its peak working set)."""
    if os.name != "nt":
        _, status, usage = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
        return round(usage.ru_maxrss / 1024)
    proc.wait()

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
            (name, ctypes.c_size_t) for name in ("peak_working_set", "working_set", "peak_paged_pool", "paged_pool", "peak_nonpaged_pool",
                                                "nonpaged_pool", "pagefile", "peak_pagefile")]
    counters = Counters(cb=ctypes.sizeof(Counters))
    # The handle outlives the process, and with it the counters.
    query = ctypes.windll.kernel32.K32GetProcessMemoryInfo
    query.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    if not query(int(proc._handle), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return round(counters.peak_working_set / (1 << 20))


def requests(proc, rate, texts):
    """Sends all the texts at once: the seconds until the last ended, of speech, and until the first audio of any."""
    start, first, samples, left = time.perf_counter(), None, 0, set()
    for i, text in enumerate(texts):
        left.add(str(i))
        proc.stdin.write(json.dumps({"type": "synthesize", "id": str(i), "text": text, "voice": "none", "seed": i}, ensure_ascii=False) + "\n")
    proc.stdin.flush()
    while left:
        line = proc.stdout.readline()
        if not line:
            sys.exit("the worker stopped")
        answer = json.loads(line)
        if answer["type"] == "chunk":
            first = first or time.perf_counter() - start
            samples += len(base64.b64decode(answer["pcm"])) // 2
        elif answer["type"] == "end":
            left.discard(answer["id"])
        elif answer["type"] != "progress":
            sys.exit(f"the worker answered {answer}")
    return {"took": round(time.perf_counter() - start, 4), "seconds": round(samples / rate, 2), "first": round(first or 0, 4)}


def worker(which, threads, parallel):
    command = [program("irodori-cpu"), "worker", args.model, "--" + which, "--threads", str(threads), "--parallel", str(parallel),
               "--precision", args.precision, *(["--codec-decoder", args.decoder] if args.decoder else [])]
    with tempfile.TemporaryFile() as err:
        start = time.perf_counter()
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, encoding="utf-8", env=environment())
        try:
            line = proc.stdout.readline()
            result = {"load": round(time.perf_counter() - start, 3)}
            err.seek(0)
            stderr = err.read().decode("utf-8", "replace")
            ready = json.loads(line) if line else {}
            if ready.get("type") != "ready":
                sys.exit(f"the worker did not start: {line}{stderr}")
            result["set"] = chosen(stderr, which)
            rate = ready["model"]["sample_rate"]
            if parallel == 1:
                result["cold"] = requests(proc, rate, [TEXTS["long"]])
                for name, text in TEXTS.items():
                    result[name] = requests(proc, rate, [text])
            else:
                requests(proc, rate, list(TEXTS.values()))
            result["eight"] = requests(proc, rate, [TEXTS["short"], TEXTS["medium"]] * 4)
            proc.stdin.close()
            proc.stdout.read()
            result["peak_mib"] = peak_mib(proc)
        finally:
            if proc.returncode is None:
                proc.kill()
    return result


def workers():
    for threads in args.threads:
        for parallel in args.parallel:
            runs = {s: [] for s in SETS}
            for r, which in rounds():
                runs[which].append(worker(which, threads, parallel))
                record(kind="worker", threads=threads, parallel=parallel, round=r, **runs[which][-1])
            shown = []
            for name in ("cold", *TEXTS, "eight"):
                if name not in runs["cpu"][0]:
                    continue
                row = [name, runs["cpu"][0][name]["seconds"]]
                for s in SETS:
                    took = [1000 * x[name]["took"] for x in runs[s]]
                    row += [f"{statistics.median(took):.0f} ({min(took):.0f}-{max(took):.0f})", f"{statistics.median(1000 * x[name]['first'] for x in runs[s]):.0f}"]
                shown.append(row)
            print(f"Requests, {threads} threads, --parallel {parallel}, ms: median (range), and until the first audio")
            table(["text", "speech s", "cpu", "first", "npu", "first"], shown)
            for s in SETS:
                print(f"{s}: load {statistics.median(x['load'] for x in runs[s]):.2f} s, peak memory {max(x['peak_mib'] for x in runs[s])} MiB")
            print(flush=True)


info = machine()
record(kind="machine", **info)
print(json.dumps(info), "\n", flush=True)
if args.only != "worker":
    steps()
if args.only != "step":
    workers()
