"""One-second process-tree measurements of the complete hardware demo."""
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import psutil

from vision.resources import CPU_DEFINITION, ProcessTreeSampler


class DemoTelemetry:
    FIELDS = ['timestamp', 'elapsed_s', 'interval_s', 'warmup', 'backend_actual', 'fallback',
              'cpu_core_percent', 'cpu_machine_percent', 'system_cpu_percent', 'cpu_scope',
              'cpu_accounting_complete', 'process_tree_rss_mb', 'system_ram_percent',
              'completed_fps', 'loop_time_mean_ms', 'loop_time_p95_ms', 'context_updates',
              'Focus_Score', 'Focus_Target', 'Focus_Reason']

    def __init__(self, directory, *, backend, requested_mode, warmup_sec=30, arguments=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.backend = backend
        self.fallback = requested_mode == 'optimized' and backend != 'mediapipe-gpu'
        self.warmup = warmup_sec
        self.resources = ProcessTreeSampler()
        self.start = self.last = time.monotonic()
        self.loops = []
        self.context_updates = 0
        self.focus = {}
        self.samples = []
        self.closed = False
        manifest = dict(platform=platform.platform(), python=platform.python_version(),
                        logical_cpus=self.resources.cores, warmup_sec=warmup_sec,
                        backend_actual=backend, requested_mode=requested_mode, fallback=self.fallback,
                        cpu_definition=CPU_DEFINITION,
                        measurement_scope='Complete demo process tree, including preview, scoring, desktop and serial',
                        arguments=arguments or {})
        (self.directory / 'manifest.json').write_text(json.dumps(manifest, indent=2, default=str) + '\n')
        self.file = (self.directory / 'telemetry.csv').open('x', newline='')
        self.writer = csv.DictWriter(self.file, fieldnames=self.FIELDS)
        self.writer.writeheader()
        self.file.flush()

    def record(self, loop_ms, scorer, context_updated=False):
        self.loops.append(loop_ms)
        self.context_updates += int(context_updated)
        self.focus = dict(Focus_Score=round(scorer.score, 2), Focus_Target=round(scorer.target, 2),
                          Focus_Reason=scorer.reason)
        if time.monotonic() - self.last >= 1:
            return self.flush()
        return None

    def flush(self):
        if not self.loops:
            return None
        now = time.monotonic()
        interval = now - self.last
        if interval <= 0:
            return None
        row = dict(timestamp=time.time(), elapsed_s=now - self.start, interval_s=interval,
                   # Exclude an entire interval if any of it overlaps warm-up.
                   warmup=self.last - self.start < self.warmup,
                   backend_actual=self.backend, fallback=self.fallback,
                   **self.resources.sample(interval), system_ram_percent=psutil.virtual_memory().percent,
                   completed_fps=len(self.loops) / interval,
                   loop_time_mean_ms=float(np.mean(self.loops)),
                   loop_time_p95_ms=float(np.percentile(self.loops, 95)),
                   context_updates=self.context_updates, **self.focus)
        self.writer.writerow(row)
        self.file.flush()
        self.samples.append(row)
        self.loops.clear()
        self.context_updates = 0
        self.last = now
        return row

    def close(self):
        if self.closed:
            return
        try:
            self.flush()
            measured = [row for row in self.samples if not row['warmup']]
            seconds = sum(row['interval_s'] for row in measured)
            summary = dict(post_warmup_samples=len(measured), post_warmup_seconds=seconds,
                           backend_actual=self.backend, fallback=self.fallback,
                           logical_cpus=self.resources.cores, cpu_definition=CPU_DEFINITION,
                           cpu_accounting_complete=bool(measured) and all(row['cpu_accounting_complete'] for row in measured),
                           cpu_machine_mean=None, cpu_machine_p95=None, cpu_machine_max=None)
            if seconds:
                cpu = [row['cpu_machine_percent'] for row in measured]
                summary.update(cpu_machine_mean=sum(row['cpu_machine_percent'] * row['interval_s'] for row in measured) / seconds,
                               cpu_machine_p95=float(np.percentile(cpu, 95)), cpu_machine_max=max(cpu))
            else:
                summary['note'] = 'No post-warmup samples; run longer than the warm-up period.'
            (self.directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        finally:
            self.file.close()
            self.closed = True
