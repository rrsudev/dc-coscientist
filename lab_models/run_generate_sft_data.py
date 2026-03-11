#!/usr/bin/env python3
"""
Unified entry point for SFT teacher data generation.

Toggle between baseline (single-turn) and DC-RS (Dynamic Cheatsheet Retrieval-Synthesis):

  python run_generate_sft_data.py --mode baseline [other args...]
  python run_generate_sft_data.py --mode dc_rs   [other args...]

All other arguments are forwarded to the chosen generator script.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Generate SFT teacher data (baseline, DC-RS, or VMG)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["baseline", "dc_rs", "vmg"],
        default="baseline",
        help=(
            "baseline = single-turn teacher; "
            "dc_rs = Dynamic Cheatsheet Retrieval-Synthesis; "
            "vmg = Verification-Gated Memory"
        ),
    )
    parsed, extra = parser.parse_known_args()

    lab_models = Path(__file__).resolve().parent

    if parsed.mode == "baseline":
        script = lab_models / "generate_sft_data.py"
    elif parsed.mode == "dc_rs":
        script = lab_models / "generate_sft_data_dc_rs.py"
    else:  # vmg
        script = lab_models / "generate_sft_data_vmg.py"

    cmd = [sys.executable, str(script)] + extra
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
