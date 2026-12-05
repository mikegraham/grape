"""How many threads grape's CPU work gets. No heavy imports."""

import os


def usable_cpus() -> int:
    """CPUs this process may run on (respects taskset and containers)."""
    cpus: int | None
    getaffinity = getattr(os, "sched_getaffinity", None)
    if getaffinity is not None:
        cpus = len(getaffinity(0))
    else:
        cpus = os.cpu_count()
    if cpus is None:  # the OS can't say
        return 1
    return cpus


def cpu_threads() -> int:
    """Threads for torch and NumPy math: three quarters of the usable CPUs.

    Every CPU (torch's default) was the slowest setting for a full run on
    both a hybrid 8-core laptop and a 24-core server: grape's image-decode
    threads need CPU at the same time.
    """
    return max(1, usable_cpus() * 3 // 4)
