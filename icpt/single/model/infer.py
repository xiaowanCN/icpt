#!/usr/bin/env python3
"""Start a single-node vLLM-Ascend inference service on the host.

This script starts (or fails to start) a vLLM server that stays resident in
the background. It:
  1. sets the required Ascend/HCCL environment variables
  2. launches ``vllm serve <weight-path>`` as a background process
  3. probes http://127.0.0.1:8077/v1/models until the service is ready or the
     --timeout (overall process timeout, seconds) elapses
  4. writes the documented ``common.single_pure_performance`` JSON to
     --result-file

On success the vLLM process keeps running in the background for later use
(curl / evalscope). On timeout the process is killed and the result marked as
failed.

Example:
  python3 single_model_start_test.py \\
    --log-file /apps/suyantest/.../single_model_start_test.log \\
    --result-file /apps/suyantest/.../single_model_start_test.json \\
    --model DeepSeek-R1-Distill-Qwen-7B \\
    --weight-path /data/models/DeepSeek-R1-Distill-Qwen-7B \\
    --gloo-socket-ifname bond0.1142 \\
    --timeout 300
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

# vLLM serving defaults; overridable via CLI options in parse_args().
VLLM_HOST = "0.0.0.0"
VLLM_PORT = 8077
TP = 2
MAX_NUM_SEQS = 32
MAX_MODEL_LEN = 133000
MAX_NUM_BATCHED_TOKENS = 8096
GPU_MEMORY_UTILIZATION = 0.90
REASONING_PARSER = "qwen3"
NO_ENABLE_PREFIX_CACHING = True
SPECULATIVE_CONFIG = '{"method": "qwen3_5_mtp", "num_speculative_tokens": 3, "enforce_eager": true}'
COMPILATION_CONFIG = '{"cudagraph_mode": "FULL_DECODE_ONLY"}'
ADDITIONAL_CONFIG = '{"enable_cpu_binding": true}'

# environment variables set before launching vllm serve
# ASCEND_RT_VISIBLE_DEVICES / GLOO_SOCKET_IFNAME / HCCL_IF_IP / VLLM_HOST_IP
# 由 start_vllm 根据实时设备与传入网卡动态注入
VLLM_ENV = {
    "OMP_PROC_BIND": "false",
    "OMP_NUM_THREADS": "10",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "HCCL_BUFFSIZE": "512",
    "TASK_QUEUE_ENABLE": "1",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "VLLM_USE_V1": "1",
}

# readiness probe settings
PROBE_INTERVAL_SEC = 5


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def detect_device_ids() -> list[str]:
    """实时扫描 /dev/davinci<N> 纯数字节点，排除 davinci_manager 等。

    Returns sorted device ids as strings, e.g. ["0", "1", ..., "15"].
    """
    ids = sorted(
        (match.group(1) for path in glob.glob("/dev/davinci[0-9]*")
         if (match := re.fullmatch(r"/dev/davinci(\d+)", path))),
        key=int,
    )
    if not ids:
        raise RuntimeError("错误：未检测到任何 /dev/davinci 设备")
    return ids


def resolve_dp(device_ids: list[str], tp: int) -> int:
    """由实时卡数与 tensor-parallel 大小计算 data-parallel 大小。"""
    if len(device_ids) % tp:
        raise RuntimeError(
            f"错误：实时检测到 {len(device_ids)} 张卡，不能被 TP={tp} 整除，请调整 TP"
        )
    return len(device_ids) // tp


def resolve_local_ip(ifname: str) -> str:
    """从网卡解析本地 IPv4 地址（ifconfig 优先，回退 ip addr）。"""
    if shutil.which("ifconfig"):
        try:
            result = subprocess.run(
                ["ifconfig", ifname], text=True, capture_output=True, check=False
            )
            match = re.search(r"inet\s+(\d+(?:\.\d+){3})", result.stdout)
            if match:
                return match.group(1)
        except OSError:
            pass
    if shutil.which("ip"):
        try:
            result = subprocess.run(
                ["ip", "-4", "addr", "show", ifname],
                text=True, capture_output=True, check=False,
            )
            match = re.search(r"inet\s+(\d+(?:\.\d+){3})", result.stdout)
            if match:
                return match.group(1)
        except OSError:
            pass
    raise RuntimeError(f"无法从网卡 {ifname} 解析本地 IPv4 地址")



def shell_join(command: Iterable[str]) -> str:
    return " ".join(shlex.quote(str(c)) for c in command)


def configure_logging(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Log ONLY to the file (--log-file). No stdout/stderr handler, so the
    # interactive terminal/page shows no logs; everything goes to the file
    # for troubleshooting.
    logger = logging.getLogger("single_model_start_test")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s")
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def is_service_ready(logger: logging.Logger, port: int) -> bool:
    """Probe /v1/models; True if the vLLM HTTP API responds."""
    url = f"http://127.0.0.1:{port}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            body = resp.read(1024)
            if resp.status == 200 and b"data" in body:
                logger.info("Service ready at %s", url)
                return True
    except (urllib.error.URLError, OSError, ValueError):
        pass
    return False


def build_vllm_command(
    weight_path: str,
    model: str,
    dp: int,
    tp: int,
    port: int,
    max_num_seqs: int,
    max_model_len: int,
    max_num_batched_tokens: int,
    gpu_memory_utilization: float,
) -> list[str]:
    return [
        "vllm", "serve", weight_path,
        "--host", VLLM_HOST,
        "--port", str(port),
        "--served-model-name", model,
        "--tensor-parallel-size", str(tp),
        "--data-parallel-size", str(dp),
        "--api-server-count", "1",
        "--seed", "1024",
        "--max-num-seqs", str(max_num_seqs),
        "--max-model-len", str(max_model_len),
        "--max-num-batched-tokens", str(max_num_batched_tokens),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--trust-remote-code",
        "--reasoning-parser", REASONING_PARSER,
        *(["--no-enable-prefix-caching"] if NO_ENABLE_PREFIX_CACHING else []),
        "--speculative-config", SPECULATIVE_CONFIG,
        "--compilation-config", COMPILATION_CONFIG,
        "--additional-config", ADDITIONAL_CONFIG,
    ]


def wait_service_ready(logger: logging.Logger, port: int, timeout: float) -> bool:
    """Poll /v1/models until ready or timeout (seconds) elapses."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if is_service_ready(logger, port):
            return True
        logger.info("Service not ready yet, retrying in %ds", PROBE_INTERVAL_SEC)
        time.sleep(PROBE_INTERVAL_SEC)
    return False


def kill_process(proc: subprocess.Popen, logger: logging.Logger) -> None:
    """Best-effort terminate/kill the launched vllm process tree."""
    if proc.poll() is not None:
        return
    logger.warning("Terminating vllm process (pid=%s)", proc.pid)
    try:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Error killing vllm process: %s", exc)


def cleanup_residual_vllm(logger: logging.Logger, port: int) -> None:
    """Kill any leftover vllm processes to free NPU memory and ports.

    Residual VLLM::Worker_TP processes (from a previous run) keep holding NPU
    memory even after the API server exits, which blocks starting a new vllm.
    Attempts, in order: pkill -9 -f vllm, then fuser -k <port>/tcp if present.
    Failures are logged but never block startup.
    """
    logger.info("CLEANUP: checking for residual vllm processes")
    # 1) pkill any vllm process by command-line pattern
    if shutil.which("pkill"):
        result = subprocess.run(
            ["pkill", "-9", "-f", "vllm"],
            text=True, capture_output=True, check=False,
        )
        logger.info("CLEANUP: pkill -9 -f vllm rc=%d stdout=%s stderr=%s",
                    result.returncode, result.stdout.strip(), result.stderr.strip())
    else:
        logger.info("CLEANUP: pkill not found; skipping pattern kill")
    # 2) free the service port with fuser if available
    if shutil.which("fuser"):
        result = subprocess.run(
            ["fuser", "-k", f"{port}/tcp"],
            text=True, capture_output=True, check=False,
        )
        logger.info("CLEANUP: fuser -k %s/tcp rc=%d stdout=%s stderr=%s",
                    port, result.returncode, result.stdout.strip(), result.stderr.strip())
    else:
        logger.info("CLEANUP: fuser not found; skipping port kill")

    # 3) give the processes a moment to actually release resources
    time.sleep(2)


def start_vllm(
    logger: logging.Logger,
    model: str,
    weight_path: str,
    log_file: str,
    args: dict[str, Any],
) -> tuple[bool, subprocess.Popen | None]:
    """Set env, launch vllm serve in background, wait for readiness (overall timeout).

    Returns (ready, proc). If ready, proc keeps running in the background.
    """
    timeout = args["timeout"]
    gloo_socket_ifname = args["gloo_socket_ifname"]
    tp = args["tp"]
    port = args["port"]
    max_num_seqs = args["max_num_seqs"]
    max_model_len = args["max_model_len"]
    max_num_batched_tokens = args["max_num_batched_tokens"]
    gpu_memory_utilization = args["gpu_memory_utilization"]

    # Free residual vllm processes and the service port before launching a new
    # one (leftover workers hold NPU memory and cause startup failure).
    cleanup_residual_vllm(logger, port)

    # 实时检测设备、计算 DP、解析网卡 IP，并注入通信相关环境变量
    device_ids = detect_device_ids()
    dp = resolve_dp(device_ids, tp)
    local_ip = resolve_local_ip(gloo_socket_ifname)
    logger.info(">>> 卡数=%d TP=%d DP=%d 设备=%s 网卡=%s IP=%s",
                len(device_ids), tp, dp, ",".join(device_ids),
                gloo_socket_ifname, local_ip)

    command = build_vllm_command(
        weight_path, model, dp, tp, port,
        max_num_seqs, max_model_len, max_num_batched_tokens, gpu_memory_utilization,
    )
    logger.info("========== start vllm serve ==========")
    logger.info("START-VLLM-COMMAND: %s", shell_join(command))

    env = os.environ.copy()
    env.update(VLLM_ENV)
    env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(device_ids)
    env["GLOO_SOCKET_IFNAME"] = gloo_socket_ifname
    env["HCCL_IF_IP"] = local_ip
    env["VLLM_HOST_IP"] = local_ip
    logger.info(
        "VLLM-ENV: ASCEND_RT_VISIBLE_DEVICES=%s GLOO_SOCKET_IFNAME=%s "
        "HCCL_IF_IP=%s VLLM_HOST_IP=%s",
        env["ASCEND_RT_VISIBLE_DEVICES"], env["GLOO_SOCKET_IFNAME"],
        env["HCCL_IF_IP"], env["VLLM_HOST_IP"],
    )

    # append to the same log file the caller passed in --log-file
    with open(log_file, "a", encoding="utf-8") as fh:
        fh.write(f"\n===== vllm serve launch @ {now()} =====\n")

    log_handle = open(log_file, "a", encoding="utf-8")
    proc = subprocess.Popen(
        command,
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    logger.info("vllm launched with pid=%s (background, log=%s)", proc.pid, log_file)

    ready = wait_service_ready(logger, port, timeout)
    if ready:
        logger.info("vllm service is ready and running in background (pid=%s)", proc.pid)
    else:
        logger.warning(
            "vllm not ready within %ss; killing process", timeout
        )
        kill_process(proc, logger)
        proc = None
    return ready, proc


def build_common_result(success: bool, checks: dict[str, Any]) -> dict[str, Any]:
    sub = {
        "code": 0 if success else 1,
        "status": "success" if success else "failed",
        "message": "单机纯模型推理服务启动成功" if success else "单机纯模型推理服务启动失败",
        "data": {"checks": checks},
    }
    return {
        "code": sub["code"],
        "status": sub["status"],
        "message": sub["message"],
        "common": {"single_pure_performance": sub},
    }


def write_result_file(overall_success: bool, checks: dict[str, Any],
                      result_file: str, logger: logging.Logger) -> None:
    payload = build_common_result(overall_success, checks)
    atomic_json(Path(result_file), payload)
    logger.info("Final result written to: %s", result_file)
    logger.info("RESULT-JSON: %s", json.dumps(payload, ensure_ascii=False))


def parse_args(argv: Iterable[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-file", required=True, type=Path,
                        help="log output path (required)")
    parser.add_argument("--result-file", required=True, type=Path,
                        help="result JSON output path (required)")
    parser.add_argument("--model", required=True,
                        help="model name -> model_info.model_name (required)")
    parser.add_argument("--weight-path", required=True,
                        help="model weight path loaded by vllm serve (required)")
    parser.add_argument("--gloo-socket-ifname", required=True,
                        help="GLOO 通信使用的网卡名，由控制台按上报网卡传入实际网卡名（required）")
    parser.add_argument("--timeout", type=float, default=300,
                        help="overall process timeout in seconds (default 300)")
    parser.add_argument("--tp", type=int, default=TP,
                        help="tensor parallel size (default 2)")
    parser.add_argument("--port", type=int, default=VLLM_PORT,
                        help="vLLM service port (default 8077)")
    parser.add_argument("--max-num-seqs", type=int, default=MAX_NUM_SEQS,
                        help="max num seqs (default 8)")
    parser.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN,
                        help="max model length (default 1024)")
    parser.add_argument("--max-num-batched-tokens", type=int,
                        default=MAX_NUM_BATCHED_TOKENS,
                        help="max num batched tokens (default 8096)")
    parser.add_argument("--gpu-memory-utilization", type=float,
                        default=GPU_MEMORY_UTILIZATION,
                        help="GPU/NPU memory utilization (default 0.92)")
    args = parser.parse_args(argv)
    return vars(args)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    log_file = str(args["log_file"])
    result_file = str(args["result_file"])
    model = args["model"]
    weight_path = args["weight_path"]
    timeout = args["timeout"]
    gloo_socket_ifname = args["gloo_socket_ifname"]
    port = args["port"]

    logger = configure_logging(Path(log_file))
    checks: dict[str, Any] = {
        "single_model_start": {"status": "pending", "expected": "ok", "actual": "ok"},
        "model_info": {
            "endpoint": f"http://127.0.0.1:{port}/v1/chat/completions",
            "model_name": model,
            "model_id": weight_path,
        },
    }
    overall_success = False

    logger.info("========== single_model_start_test begin ==========")
    logger.info("CONFIG model=%s weight-path=%s timeout=%s", model, weight_path, timeout)
    logger.info("CONFIG gloo-socket-ifname=%s", gloo_socket_ifname)
    logger.info("CONFIG log-file=%s result-file=%s", log_file, result_file)
    logger.info(
        "CONFIG tp=%s port=%s max-num-seqs=%s max-model-len=%s "
        "max-num-batched-tokens=%s gpu-memory-utilization=%s",
        args["tp"], port, args["max_num_seqs"], args["max_model_len"],
        args["max_num_batched_tokens"], args["gpu_memory_utilization"],
    )

    try:
        ready, _proc = start_vllm(logger, model, weight_path, log_file, args)
        checks["single_model_start"] = {
            "status": "success" if ready else "failed",
            "expected": "ok",
            "actual": "ok" if ready else "failed",
        }
        overall_success = ready
    except Exception as exc:  # noqa: BLE001
        logger.exception("start vllm raised: %s", exc)
        checks["single_model_start"] = {
            "status": "failed", "expected": "ok", "actual": "failed",
        }
        overall_success = False

    try:
        write_result_file(overall_success, checks, result_file, logger)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unable to write result file: %s", exc)
        return 1

    logger.info("OVERALL %s", "success" if overall_success else "failed")
    logger.info("========== single_model_start_test end ==========")
    return 0 if overall_success else 1


if __name__ == "__main__":
    raise SystemExit(main())
