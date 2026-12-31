"""Run with python tests/serve-npu-check.py irodori-cpu MODEL.gguf on XDNA2."""

import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


def check(binary, model, log, mode, requests):
    command = [binary, "serve", model, mode, "--port", "0", "--threads", "4"]
    env = dict(os.environ, IRODORI_NPU_PROF="1")
    with log.open("wb") as out, subprocess.Popen(command, stderr=out, env=env) as proc:
        try:
            deadline = time.monotonic() + 90
            while not (match := re.search(rb"127\.0\.0\.1:(\d+)", log.read_bytes())):
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(log.read_text(encoding="utf-8", errors="replace"))
                time.sleep(0.05)
            results = []
            for options, expected in requests:
                conn = http.client.HTTPConnection("127.0.0.1", int(match[1]), timeout=90)
                body = dict(input="今日はいい天気ですね。", voice="none", seed=42, response_format="pcm", **options)
                before = log.read_bytes().count(b"[npu_gemm]")
                conn.request("POST", "/v1/audio/speech", json.dumps(body), {"Content-Type": "application/json"})
                response = conn.getresponse()
                audio = response.read()
                conn.close()
                assert response.status == 200 and audio, audio[:300]
                calls = log.read_bytes().count(b"[npu_gemm]") - before
                print(mode, options, calls, "device calls")
                assert (calls > 0) == expected
                results.append(audio)
            return results
        finally:
            proc.terminate()
            proc.wait(timeout=15)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "serve.log"
        first, fallback, last = check(*sys.argv[1:3], path, "--npu", [({}, True), ({"npu": False}, False), ({}, True)])
        (cpu,) = check(*sys.argv[1:3], path, "--cpu", [({}, False)])
        assert first == last and fallback == cpu
        print("CPU fallback matched --cpu and left the next NPU request unchanged")
