"""Phase-level time, sampled process RSS, and offline CodeCarbon energy."""

import math
import mmap
import platform
import subprocess
from collections.abc import Callable
from functools import cache
from threading import Event, Thread
from time import perf_counter, process_time, sleep
from typing import Literal, TypeVar

import psutil
from codecarbon import OfflineEmissionsTracker

T = TypeVar("T")
MIB = 1024**2
RSS_SAMPLE_SECONDS = 0.005


class _PeakRSS:
    """Sample this process. The models run with one job and no child workers."""

    def __init__(self):
        self.process = psutil.Process()
        self.stop_event = Event()
        self.thread = Thread(target=self._sample_until_stopped, daemon=True)

    def __enter__(self):
        self.baseline = self.peak = self.process.memory_info().rss
        self.thread.start()
        return self

    def _sample_until_stopped(self):
        while not self.stop_event.wait(RSS_SAMPLE_SECONDS):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop_event.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


@cache
def _cpu_power_reference():
    # CodeCarbon 3.3.2's Apple Silicon fast path uses its generic power value.
    # Its own data/hardware/cpu_power.csv lists 20 W for the base M4 only.
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        cpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        if cpu == "Apple M4":
            return 20
    return None


def measure_phase(
    operation: Callable[[], T],
    *,
    phase: Literal["train", "inference"],
    min_seconds: float = 1.0,
) -> tuple[T, dict]:
    """Repeat a fresh fit or fixed-test-set prediction, returning its last result.

    Normalized fields are per call. The RSS values are absolute readings over
    the entire batch. Batch energy includes the sampling and tracking overhead.
    """
    if phase not in {"train", "inference"}:
        raise ValueError("phase must be train or inference")
    if not math.isfinite(min_seconds) or min_seconds < 0.1:
        raise ValueError("min_seconds must be at least 0.1 for CodeCarbon")

    reference_watts = _cpu_power_reference()
    tracker = OfflineEmissionsTracker(
        project_name=phase,
        country_iso_code="TUR",
        tracking_mode="process",
        force_cpu_power=reference_watts,
        pue=1,
        gpu_ids=[],
        output_methods=[],
        log_level="error",
        measure_power_secs=1,
    )
    tracker.start()
    try:
        with _PeakRSS() as rss:
            calls = 0
            cpu_start = process_time()
            start = perf_counter()
            while True:
                result = operation()
                calls += 1
                elapsed = perf_counter() - start
                if elapsed >= min_seconds:
                    break
                # Release the previous fit before allocating its successor.
                del result
            cpu_seconds = process_time() - cpu_start
    finally:
        tracker.stop()  # Its return value is kg CO2e. Use the kWh field below.

    data = tracker.final_emissions_data
    if data is None or not all(
        math.isfinite(value) and value > 0
        for value in (data.energy_consumed, data.cpu_energy)
    ):
        raise RuntimeError(f"CodeCarbon could not estimate electricity for {phase}")

    method = "CodeCarbon process mode; automatic hardware selection"
    if reference_watts is not None:
        method = "CodeCarbon process CPU load (Apple M4, 20 W reference) + RAM model"
    return result, {
        "seconds": elapsed / calls,
        "cpu_seconds": cpu_seconds / calls,
        "peak_rss_mib": rss.peak / MIB,
        "baseline_rss_mib": rss.baseline / MIB,
        "energy_kwh": data.energy_consumed / calls,
        "batch_calls": calls,
        "batch_seconds": elapsed,
        "batch_energy_kwh": data.energy_consumed,
        "batch_cpu_energy_kwh": data.cpu_energy,
        "batch_ram_energy_kwh": data.ram_energy,
        "batch_gpu_energy_kwh": data.gpu_energy,
        "tracker_seconds": data.duration,
        "energy_method": method,
    }


def verify_peak_rss() -> dict:
    """Touch and release 32 MiB during sampling, then check for the increase."""
    allocation_mib = 32
    with _PeakRSS() as rss:
        with mmap.mmap(-1, allocation_mib * MIB) as memory:
            for offset in range(0, len(memory), mmap.PAGESIZE):
                memory[offset] = 1
            sleep(0.1)
    increase = (rss.peak - rss.baseline) / MIB
    if increase < 0.75 * allocation_mib:
        raise RuntimeError(f"RSS probe saw only {increase:.2f} MiB of 32 MiB")
    return {
        "allocated_mib": allocation_mib,
        "sample_interval_seconds": RSS_SAMPLE_SECONDS,
        "baseline_rss_mib": rss.baseline / MIB,
        "peak_rss_mib": rss.peak / MIB,
        "observed_increase_mib": increase,
    }
