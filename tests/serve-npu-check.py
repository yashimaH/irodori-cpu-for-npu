"""Run with python tests/serve-npu-check.py irodori-cpu MODEL.gguf on XDNA2.

Counts the device calls of each request: none without --npu, none for speech too short to gain from the device, and none
for a request with "npu": false, whose audio equals --cpu's. Then CPU and NPU requests at once with --parallel 2, with
and without --low-memory, each of which must give the audio it gives alone."""

import contextlib
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time


# v5-Small-MF speaks SHORT in 48 frames, fewer than the 80 rows the device takes, and LONG in more.
SHORT = "今日はいい天気ですね。"
LONG = "今日はとてもいい天気なので、駅前の新しいパン屋さんまで歩いて、焼きたてのパンを買ってから、公園でゆっくり朝ごはんを食べました。"
CPU = {"npu": False}


class Server:
    def __init__(self, port, log):
        self.port, self.log = port, log

    def speak(self, text, **options):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=180)
        try:
            body = dict(input=text, voice="none", seed=42, response_format="pcm", **options)
            conn.request("POST", "/v1/audio/speech", json.dumps(body), {"Content-Type": "application/json"})
            response = conn.getresponse()
            audio = response.read()
            assert response.status == 200 and audio, audio[:300]
            return audio
        finally:
            conn.close()

    def counted(self, expected, text, **options):
        before = self.log.read_bytes().count(b"[npu_gemm]")
        audio = self.speak(text, **options)
        calls = self.log.read_bytes().count(b"[npu_gemm]") - before
        print(f"{len(text)} characters {options}: {calls} device calls", flush=True)
        assert (calls > 0) == expected
        return audio


@contextlib.contextmanager
def serve(log, *flags):
    # The caller's own choice of a set or a cutoff would change which requests reach the device.
    env = {k: v for k, v in os.environ.items() if k not in ("IRODORI_KERNELS", "IRODORI_NO_NPU", "IRODORI_NPU_MIN_ROWS")}
    print("serve", *flags, flush=True)
    command = [*sys.argv[1:2], "serve", sys.argv[2], *flags, "--port", "0", "--threads", "4"]
    with log.open("wb") as out, subprocess.Popen(command, stderr=out, env=dict(env, IRODORI_NPU_PROF="1")) as proc:
        try:
            deadline = time.monotonic() + 90
            while not (match := re.search(rb"127\.0\.0\.1:(\d+)", log.read_bytes())):
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(log.read_text(encoding="utf-8", errors="replace"))
                time.sleep(0.05)
            yield Server(int(match[1]), log)
        finally:
            proc.terminate()
            proc.wait(timeout=15)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "serve.log"
        with serve(log) as server:
            cpu, short = server.counted(False, LONG), server.counted(False, SHORT)
        with serve(log, "--cpu") as server:
            assert server.counted(False, LONG) == cpu
        with serve(log, "--npu") as server:
            npu = server.counted(True, LONG)
            assert npu != cpu
            assert server.counted(False, LONG, **CPU) == cpu
            assert server.counted(True, LONG) == npu
            assert server.counted(False, SHORT) == short
        print("The NPU ran only when asked for, and a CPU request left the next one unchanged")

        for flags in ([], ["--low-memory"]):
            with serve(log, "--npu", "--parallel", "2", *flags) as server:
                kinds, answers = [{}, CPU, {}, CPU], {}
                threads = [threading.Thread(target=lambda i=i, k=k: answers.__setitem__(i, server.speak(LONG, **k)))
                           for i, k in enumerate(kinds)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                assert [answers.get(i) for i in range(len(kinds))] == [cpu if k else npu for k in kinds]
        print("CPU and NPU requests at once each gave the audio they give alone")


if __name__ == "__main__":
    main()
