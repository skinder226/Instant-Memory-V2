"""Run the durable recovery worker independently of the interactive terminal."""
from __future__ import annotations

import argparse
import signal
import threading

from .recovery_queue import run_recovery_worker


def main() -> None:
    parser = argparse.ArgumentParser(description="Instant-Memory durable recovery worker")
    parser.add_argument("--interval", type=float, default=5.0)
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be greater than zero")
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
    run_recovery_worker(stop, interval_seconds=args.interval)


if __name__ == "__main__":
    main()
