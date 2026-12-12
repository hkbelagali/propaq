"""Run a command with a memory budget for its process group (Linux)."""

import argparse
import os
import resource
import signal
import subprocess
import time
from pathlib import Path


def main() -> int:
    """Supervise a command and terminate its group if it exceeds the budget.

    Returns:
        The exit status of the command, or 137 if the guard stopped it.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit-mib", type=int, default=os.environ.get("PROPAQ_BUILD_MEMORY_MIB", "1500")
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command or args.limit_mib < 64:
        parser.error("provide a command and a memory budget of at least 64 MiB")

    def limits() -> None:
        budget = max(args.limit_mib * 2, 4096) * 1024**2
        _, inherited = resource.getrlimit(resource.RLIMIT_AS)
        if inherited != resource.RLIM_INFINITY:
            budget = min(budget, inherited)
        resource.setrlimit(resource.RLIMIT_AS, (budget, budget))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.environ["PROPAQ_GUARDED_GROUP"] = str(os.getpgrp())

    process = subprocess.Popen(command, start_new_session=True, preexec_fn=limits)
    peak = 0
    try:
        while process.poll() is None:
            resident = 0
            for path in Path("/proc").glob("[0-9]*/stat"):
                try:
                    fields = path.read_text().rsplit(")", 1)[1].split()
                    if int(fields[2]) == process.pid:
                        resident += int(fields[21]) * os.sysconf("SC_PAGE_SIZE")
                except (OSError, ValueError, IndexError):
                    continue
            peak = max(peak, resident)
            available = next(
                int(line.split()[1]) * 1024
                for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:")
            )
            if resident > args.limit_mib * 1024**2 or available < 768 * 1024**2:
                print("memory guard: terminating process group", flush=True)
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                return 137
            time.sleep(0.1)
        return process.returncode
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        print(f"memory guard: peak group RSS {peak / 1024**2:.0f} MiB", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
