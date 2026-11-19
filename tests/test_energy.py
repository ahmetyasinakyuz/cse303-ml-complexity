import unittest
from threading import current_thread, main_thread
from unittest.mock import patch

from codecarbon.external.ram import RAM
from codecarbon.external.scheduler import PeriodicScheduler

from measurement import M4_METHOD, measure_phase, validate_phase_energy


class EnergyTests(unittest.TestCase):
    def test_archived_knn_training_anomalies(self):
        # The two archived raw records, including the original CSV precision.
        samples = [
            (44, 100, 1465, 2.001106583047658, 2.0590255410643294,
             4.186537909035927e-6, 1.690638845578502e-6, 2.4958990634574247e-6),
            (43, 80, 347, 2.0188697080593556, 2.3250110839726403,
             2.9776937436281128e-6, 5.399558619758781e-7, 2.4377378816522345e-6),
        ]
        for seed, size, calls, seconds, duration, total, cpu, ram in samples:
            with self.subTest(seed=seed, train_percent=size):
                stats = dict(energy_method=M4_METHOD, batch_calls=calls, batch_seconds=seconds,
                             tracker_seconds=duration, batch_energy_kwh=total, energy_kwh=total/calls,
                             batch_cpu_energy_kwh=cpu, batch_ram_energy_kwh=ram,
                             batch_gpu_energy_kwh=0, peak_rss_mib=175)
                row = {f"train_{key}": str(value) for key, value in stats.items()}
                with self.assertRaisesRegex(ValueError, "above the 3 W model"):
                    validate_phase_energy(row, "train")

    def test_only_task_owner_integrates_energy(self):
        # Fail deterministically if a periodic integrator is armed, regardless
        # of whether the OS happens to race it with stop during this run.
        original_start = PeriodicScheduler.start
        original_integrate = RAM.measure_power_and_energy
        measurements = []

        def start(scheduler, *args, **kwargs):
            self.assertNotEqual(scheduler.function.__name__, "_measure_power_and_energy")
            return original_start(scheduler, *args, **kwargs)

        def integrate(ram, last_duration):
            measurements.append(current_thread())
            return original_integrate(ram, last_duration)

        with patch.object(PeriodicScheduler, "start", start), patch.object(
                RAM, "measure_power_and_energy", integrate):
            _, stats = measure_phase(lambda: sum(range(100_000)), phase="train", min_seconds=1.05)
        self.assertEqual(measurements, [main_thread()])
        row = {f"train_{key}": str(value) for key, value in stats.items()}
        validate_phase_energy(row, "train")
        cases = {"train_energy_kwh": "nan", "train_batch_cpu_energy_kwh": 0,
                 "train_batch_energy_kwh": 123, "train_batch_calls": 0.5,
                 "train_ram_power_w": 0, "train_tracker_window_seconds": 0}
        for key, invalid in cases.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_phase_energy({**row, key: invalid}, "train")

    def test_task_stops_when_model_operation_fails(self):
        with patch("measurement.OfflineEmissionsTracker") as factory:
            with self.assertRaisesRegex(RuntimeError, "failed fit"):
                def failed_fit():
                    raise RuntimeError("failed fit")
                measure_phase(failed_fit, phase="train")
        factory.return_value.stop_task.assert_called_once_with("train")
