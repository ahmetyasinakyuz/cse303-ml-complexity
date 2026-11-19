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
JOULES_PER_KWH = 3_600_000
M4_METHOD = "CodeCarbon process CPU load (Apple M4, 20 W reference) + RAM model"
AUTO_METHOD = "CodeCarbon process mode; automatic hardware selection"
TASK_SUFFIX = "; isolated task energy estimate"


def validate_phase_energy(row, phase):
    """Validate a raw numeric or CSV row, including legacy tracker records."""
    if phase not in {"train", "inference"}:
        raise ValueError(f"Unknown phase: {phase}")

    def number(field):
        key = f"{phase}_{field}"
        try:
            value = float(row[key])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Missing or invalid {key}") from error
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {key}: {value}")
        return value

    method = row.get(f"{phase}_energy_method")
    if method not in {M4_METHOD, AUTO_METHOD, M4_METHOD + TASK_SUFFIX, AUTO_METHOD + TASK_SUFFIX}:
        raise ValueError(f"Unknown {phase} energy method: {method}")
    calls = number("batch_calls")
    batch_time = number("batch_seconds")
    tracker_time = number("tracker_seconds")
    total = number("batch_energy_kwh")
    cpu = number("batch_cpu_energy_kwh")
    ram = number("batch_ram_energy_kwh")
    gpu = number("batch_gpu_energy_kwh")
    if not calls.is_integer() or calls < 1 or min(batch_time, cpu, ram) <= 0:
        raise ValueError(f"Invalid {phase} calls, time, or component energy")
    if tracker_time < batch_time or not math.isclose(total, cpu + ram + gpu):
        raise ValueError(f"Inconsistent {phase} tracker duration or component energy sum")
    if not math.isclose(total, number("energy_kwh") * calls):
        raise ValueError(f"Inconsistent {phase} per-call energy")

    m4 = method.startswith(M4_METHOD)
    # In 3.3.2 the ARM RAM model is exactly 3 W through 16 GiB. The
    # configured workers have no children. Historical CSVs lack a power field.
    small_m4 = m4 and number("peak_rss_mib") <= 16 * 1024
    window = tracker_time
    watts = 3.0 if small_m4 else None
    if method.endswith(TASK_SUFFIX):
        window = number("tracker_window_seconds")
        watts = number("ram_power_w")
        if window < tracker_time or watts <= 0 or (small_m4 and not math.isclose(watts, 3.0)):
            raise ValueError(f"Inconsistent {phase} task duration or RAM model power")
        # One RAM integration spans the complete operation, inside the outer
        # start_task/stop_task bracket. Task.duration excludes start snapshot setup.
        if ram * JOULES_PER_KWH < watts * batch_time * (1 - 1e-9):
            raise ValueError(f"{phase} RAM energy does not cover the operation")
    if watts is not None and ram * JOULES_PER_KWH > watts * window * (1 + 1e-9):
        raise ValueError(f"{phase} RAM energy implies {ram * JOULES_PER_KWH / window:.3f} W "
                         f"above the {watts:g} W model")
    if m4 and (gpu != 0 or cpu * JOULES_PER_KWH > 20 * window * (1 + 1e-9)):
        raise ValueError(f"Inconsistent {phase} M4 CPU/GPU energy")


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
    # Pure task mode keeps 1 s power sampling and integrates energy once, in
    # stop_task. In 3.3.2 stop() can overlap an already running energy timer.
    # Capture the outer bracket independently of CodeCarbon's task timer.
    tracker_start = perf_counter()
    tracker.start_task(phase)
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
        data = tracker.stop_task(phase)
        tracker_window = perf_counter() - tracker_start

    if data is None or not all(
        math.isfinite(value) and value > 0
        for value in (data.energy_consumed, data.cpu_energy)
    ):
        raise RuntimeError(f"CodeCarbon could not estimate electricity for {phase}")

    method = M4_METHOD if reference_watts is not None else AUTO_METHOD
    stats = {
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
        "tracker_window_seconds": tracker_window,
        "ram_power_w": data.ram_power,
        "energy_method": method + TASK_SUFFIX,
    }
    validate_phase_energy({f"{phase}_{name}": value for name, value in stats.items()}, phase)
    return result, stats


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
