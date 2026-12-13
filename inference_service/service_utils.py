import os
import sys
import time
import subprocess

import httpx


# Starts Uvicorn with specified number of workers 1 by default
def start_service(bundle_dir, log_path, host, port, workers=1):
    """Start inference service and measure startup time."""

    env = os.environ.copy()
    env["MODEL_BUNDLE_DIR"] = str(bundle_dir)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    start_time = time.perf_counter()

    with open(log_path, "w") as log_file:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m", "uvicorn",
                "inference_service.app:app",
                "--host", host,
                "--port", str(port),
                "--workers", str(workers)
            ],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=env
        )

    health_url = f"http://{host}:{port}/health"

    for attempt in range(120):
        if process.poll() is not None:
            raise RuntimeError(
                f"Service stopped unexpectedly. Check {log_path}"
            )

        try:
            response = httpx.get(health_url, timeout=1)

            if response.status_code == 200:
                startup_time = time.perf_counter() - start_time
                return process, startup_time

        except httpx.RequestError:
            pass

        time.sleep(0.25)

    stop_service(process)

    raise RuntimeError(
        f"Service failed to start. Check {log_path}"
    )


def stop_service(process):
    """Stop the inference service."""

    if process.poll() is None:
        process.terminate()

        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()