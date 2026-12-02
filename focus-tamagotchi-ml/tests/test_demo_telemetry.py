import csv
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from demo_telemetry import DemoTelemetry
from vision.resources import ProcessTreeSampler


def fake_process(pid, cpu, rss=16):
    process = Mock()
    process.pid = pid
    process.create_time.return_value = 100 + pid
    process.cpu_times.return_value = SimpleNamespace(user=cpu, system=0)
    process.memory_info.return_value = SimpleNamespace(rss=rss * 1024**2)
    process.children.return_value = []
    return process


class ProcessCpuTests(unittest.TestCase):
    def test_process_tree_delta_and_normalization_are_separate_from_system_cpu(self):
        parent, child = fake_process(10, 100), fake_process(20, 200)
        parent.children.return_value = [child]
        with patch('vision.resources.psutil.Process', return_value=parent), \
             patch('vision.resources.psutil.cpu_count', return_value=4), \
             patch('vision.resources.psutil.cpu_percent', return_value=91):
            sampler = ProcessTreeSampler()
            parent.cpu_times.return_value = SimpleNamespace(user=102, system=0)
            child.cpu_times.return_value = SimpleNamespace(user=201, system=0)
            row = sampler.sample(2)
        self.assertEqual(row['cpu_core_percent'], 150)
        self.assertEqual(row['cpu_machine_percent'], 37.5)
        self.assertEqual(row['system_cpu_percent'], 91)
        self.assertEqual(row['process_tree_rss_mb'], 32)
        self.assertTrue(row['cpu_accounting_complete'])

    def test_new_child_cpu_is_counted(self):
        parent, child = fake_process(10, 100), fake_process(20, .25)
        with patch('vision.resources.psutil.Process', return_value=parent), \
             patch('vision.resources.psutil.cpu_count', return_value=4):
            sampler = ProcessTreeSampler()
            parent.children.return_value = [child]
            parent.cpu_times.return_value = SimpleNamespace(user=100.5, system=0)
            row = sampler.sample(1)
        self.assertEqual(row['cpu_machine_percent'], 18.75)

    def test_permission_failure_is_reported_instead_of_claiming_complete_tree(self):
        parent = fake_process(10, 100)
        parent.children.side_effect = PermissionError('denied')
        with patch('vision.resources.psutil.Process', return_value=parent):
            sampler = ProcessTreeSampler()
            row = sampler.sample(1)
        self.assertEqual(row['cpu_scope'], 'process-only')
        self.assertFalse(row['cpu_accounting_complete'])

    def test_exiting_child_marks_unobserved_cpu_incomplete(self):
        parent, child = fake_process(10, 100), fake_process(20, 200)
        parent.children.return_value = [child]
        with patch('vision.resources.psutil.Process', return_value=parent):
            sampler = ProcessTreeSampler()
            parent.children.return_value = []
            row = sampler.sample(1)
        self.assertFalse(row['cpu_accounting_complete'])


def resource_row(cpu=10, complete=True):
    return dict(cpu_core_percent=cpu * 4, cpu_machine_percent=cpu, system_cpu_percent=80,
                cpu_scope='process-tree' if complete else 'process-only',
                cpu_accounting_complete=complete, process_tree_rss_mb=123)


class DemoTelemetryTests(unittest.TestCase):
    def test_warmup_partial_final_interval_and_weighted_summary(self):
        now = [0.0]
        scorer = SimpleNamespace(score=62, target=62, reason='Idle')
        sampler = Mock(cores=4)
        sampler.sample.side_effect = [resource_row(90), resource_row(10), resource_row(40)]
        with tempfile.TemporaryDirectory() as directory, \
             patch('demo_telemetry.time.monotonic', side_effect=lambda: now[0]), \
             patch('demo_telemetry.ProcessTreeSampler', return_value=sampler):
            path = Path(directory) / 'run'
            log = DemoTelemetry(path, backend='mediapipe-cpu', requested_mode='baseline', warmup_sec=1)
            now[0] = .2
            log.record(10, scorer)
            now[0] = 1
            row = log.record(30, scorer, True)
            self.assertTrue(row['warmup'])
            self.assertEqual(row['loop_time_mean_ms'], 20)
            self.assertEqual(row['completed_fps'], 2)
            now[0] = 2
            row = log.record(20, scorer)
            self.assertFalse(row['warmup'])
            now[0] = 2.5
            log.record(40, scorer)
            log.close()  # Include the final half second without waiting another second.
            log.close()  # Idempotent cleanup.
            report = json.loads((path / 'summary.json').read_text())
            self.assertEqual(report['post_warmup_samples'], 2)
            self.assertEqual(report['post_warmup_seconds'], 1.5)
            self.assertAlmostEqual(report['cpu_machine_mean'], 20)
            self.assertAlmostEqual(report['cpu_machine_p95'], 38.5)
            self.assertTrue(report['cpu_accounting_complete'])
            with (path / 'telemetry.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertEqual(float(rows[-1]['interval_s']), .5)
            self.assertEqual(float(rows[1]['system_cpu_percent']), 80)
            self.assertEqual(float(rows[1]['cpu_machine_percent']), 10)

    def test_interval_crossing_warmup_is_excluded(self):
        now = [0.0]
        scorer = SimpleNamespace(score=62, target=62, reason='Idle')
        sampler = Mock(cores=4)
        sampler.sample.return_value = resource_row()
        with tempfile.TemporaryDirectory() as directory, \
             patch('demo_telemetry.time.monotonic', side_effect=lambda: now[0]), \
             patch('demo_telemetry.ProcessTreeSampler', return_value=sampler):
            path = Path(directory) / 'run'
            log = DemoTelemetry(path, backend='mediapipe-cpu', requested_mode='optimized', warmup_sec=1.5)
            now[0] = 2
            row = log.record(20, scorer)
            self.assertTrue(row['warmup'])
            log.close()
            report = json.loads((path / 'summary.json').read_text())
            self.assertEqual(report['post_warmup_samples'], 0)
            self.assertIsNone(report['cpu_machine_mean'])
            self.assertTrue(report['fallback'])
            self.assertFalse(report['cpu_accounting_complete'])

    def test_incomplete_measurements_remain_flagged_in_summary(self):
        now = [0.0]
        scorer = SimpleNamespace(score=62, target=62, reason='Idle')
        sampler = Mock(cores=4)
        sampler.sample.return_value = resource_row(complete=False)
        with tempfile.TemporaryDirectory() as directory, \
             patch('demo_telemetry.time.monotonic', side_effect=lambda: now[0]), \
             patch('demo_telemetry.ProcessTreeSampler', return_value=sampler):
            path = Path(directory) / 'run'
            log = DemoTelemetry(path, backend='mediapipe-cpu', requested_mode='baseline', warmup_sec=0)
            now[0] = 1
            log.record(20, scorer)
            log.close()
            report = json.loads((path / 'summary.json').read_text())
            self.assertFalse(report['cpu_accounting_complete'])

    def test_existing_directory_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                DemoTelemetry(directory, backend='mediapipe-cpu', requested_mode='baseline')
