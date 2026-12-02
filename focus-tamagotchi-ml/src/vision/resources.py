"""Shared application CPU/RSS sampling for live vision and the hardware demo."""
import psutil

CPU_DEFINITION = '100 * process-tree CPU seconds / wall seconds / logical CPUs'


class ProcessTreeSampler:
    def __init__(self):
        self.process = psutil.Process()
        self.cores = psutil.cpu_count() or 1
        self.previous_cpu = {}
        self._snapshot()
        self.previous_complete = self.complete
        psutil.cpu_percent(None)

    def _snapshot(self):
        total_delta, rss = 0.0, 0
        current = {}
        self.scope = 'process-tree'
        self.complete = True
        try:
            children = self.process.children(recursive=True)
        except (psutil.AccessDenied, psutil.NoSuchProcess, PermissionError):
            children = []
            self.scope = 'process-only'
            self.complete = False
        for process in [self.process, *children]:
            try:
                key = (process.pid, process.create_time())
                times = process.cpu_times()
                value = times.user + times.system
                # New child processes contribute their accumulated CPU time.
                previous = self.previous_cpu.get(key, value if key[0] == self.process.pid else 0)
                total_delta += max(0.0, value - previous)
                current[key] = value
                rss += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError):
                self.complete = False
        if self.previous_cpu.keys() - current.keys():
            # An exited/inaccessible process may have unobserved CPU time.
            self.complete = False
        self.previous_cpu = current
        return total_delta, rss

    def sample(self, interval_s):
        if interval_s <= 0:
            raise ValueError('CPU sampling interval must be positive')
        cpu, rss = self._snapshot()
        complete = self.complete and self.previous_complete
        self.previous_complete = self.complete
        return dict(cpu_core_percent=100 * cpu / interval_s,
                    cpu_machine_percent=100 * cpu / interval_s / self.cores,
                    system_cpu_percent=psutil.cpu_percent(None), cpu_scope=self.scope,
                    cpu_accounting_complete=complete, process_tree_rss_mb=rss / 1024**2)
