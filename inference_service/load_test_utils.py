import os
import sys
import subprocess
from pathlib import Path

import pandas as pd


def run_load_test(
    locust_file,
    requests_file,
    base_url,
    users,
    duration,
    output_prefix
):
    """Execute a Locust load test and return aggregate statistics."""

    env = os.environ.copy()
    env["FLIGHT_REQUESTS_FILE"] = str(requests_file)

    result = subprocess.run(
        [
            sys.executable,
            "-m", "locust",
            "-f", str(locust_file),
            "--headless",
            "--host", base_url,
            "--users", str(users),
            "--spawn-rate", str(users),
            "--run-time", f"{duration}s",
            "--csv", str(output_prefix),
            "--exit-code-on-error", "0"
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=duration + 60
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    stats_file = Path(f"{output_prefix}_stats.csv")

    stats = pd.read_csv(stats_file)

    return stats.loc[
        stats["Name"] == "Aggregated"
    ].iloc[0].to_dict()