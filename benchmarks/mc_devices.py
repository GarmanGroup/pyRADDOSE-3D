"""The Monte Carlo, GOS and XFEL cases in full, on NumPy and on a torch device.

Runs each case as the corpus has it -- its photons and runs, which ``--scale``
multiplies -- once on each device asked for, after a short run of it there,
so that what is done once per process (a CUDA context, a GOS table, torch's
compilation of the fused kernels) is timed apart, as ``first_s``.

Usage, from the top of the repository::

    uv run python benchmarks/mc_devices.py --devices numpy cuda
    uv run python benchmarks/mc_devices.py --devices cuda --cases 160 162 --scale 10

It prints a table and writes the numbers, with the machine they came from,
as JSON (``--out``, by default
``benchmarks/results/<system>-<machine>-<date>-devices.json``).
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import time
from pathlib import Path

import numpy as np

from pyraddose_3d.models.experiment import Experiment
from pyraddose_3d.solve import monte_carlo

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "tests" / "conformance" / "cases"
#: Every Monte Carlo, GOS and XFEL case.
DEFAULT_CASES = sorted(
    path.name[:3] for path in CASES.iterdir() if 140 <= int(path.name[:3]) < 190
)


def _with(experiment: Experiment, photons: int, runs: int) -> Experiment:
    simulation = experiment.crystal.simulation.model_copy(
        update={"photons": photons, "runs": runs}
    )
    crystal = experiment.crystal.model_copy(update={"simulation": simulation})
    return experiment.model_copy(update={"crystal": crystal})


def _timed(experiment: Experiment, device: str | None) -> tuple[float, list]:
    synchronize = None
    if device is not None and device.startswith("cuda"):
        import torch

        synchronize = torch.cuda.synchronize
    if synchronize:
        synchronize()
    start = time.perf_counter()
    runs = monte_carlo(experiment, device=device)
    if synchronize:
        synchronize()
    return time.perf_counter() - start, runs


def time_case(config: Path, device: str | None, scale: float) -> dict:
    """One case's time in full on ``device``, and its short first run's."""
    base = Experiment.from_yaml(config)
    simulation = base.crystal.simulation
    photons, runs = int(simulation.photons * scale), simulation.runs
    first, _ = _timed(_with(base, 2_000, 1), device)
    seconds, results = _timed(_with(base, photons, runs), device)
    return {
        "case": config.parent.name,
        "device": device or "numpy",
        "photons": photons,
        "runs": runs,
        "wall_s": round(seconds, 3),
        "first_s": round(first, 3),
        "electrons": sum(r.diagnostics.get("electrons", 0) for r in results),
    }


def _machine(devices: list[str | None]) -> dict:
    machine = {
        "system": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    if any(devices):
        import torch

        machine["torch"] = torch.__version__
        if torch.cuda.is_available():
            machine["gpu"] = torch.cuda.get_device_name(0)
    return machine


def main() -> None:
    """Time the cases and report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cases", nargs="*", default=DEFAULT_CASES, metavar="PREFIX")
    parser.add_argument("--devices", nargs="*", default=["numpy", "cuda"])
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=None)
    options = parser.parse_args()

    devices = [None if d == "numpy" else d for d in options.devices]
    configs = [next(CASES.glob(f"{prefix}*/config.yaml")) for prefix in options.cases]
    rows = []
    for config in configs:
        line = f"{config.parent.name:38s}"
        for device in devices:
            row = time_case(config, device, options.scale)
            rows.append(row)
            line += f"  {row['device']} {row['wall_s']:8.2f} s"
        print(line, flush=True)
    for device in devices:
        name = device or "numpy"
        total = sum(r["wall_s"] for r in rows if r["device"] == name)
        print(f"{'total, ' + name:38s}  {total:8.1f} s")

    name = f"{platform.system()}-{platform.machine()}-{datetime.date.today()}"
    out = options.out or ROOT / "benchmarks" / "results" / f"{name}-devices.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "machine": _machine(devices),
                "date": datetime.datetime.now().isoformat(timespec="seconds"),
                "scale": options.scale,
                "cases": rows,
            },
            indent=1,
        )
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
