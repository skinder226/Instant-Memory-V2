"""Rich, heartbeat-enabled diagnostics for potentially slow pipeline stages."""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from datetime import datetime
from typing import Iterator

from rich import print
from rich.table import Table
from rich.text import Text

_OUTPUT_LOCK = threading.Lock()


def _render(stage: str, status: str, elapsed: float, detail: str = "") -> None:
    table = Table(title="Instant-Memory Pipeline", show_header=True, header_style="bold cyan")
    table.add_column("Time", style="dim", no_wrap=True)
    table.add_column("Stage", style="bold")
    table.add_column("Status")
    table.add_column("Elapsed", justify="right", no_wrap=True)
    table.add_column("Details", overflow="fold")
    table.add_row(
        datetime.now().astimezone().strftime("%H:%M:%S"),
        stage,
        Text.from_markup(status),
        f"{elapsed:.1f}s",
        detail,
    )
    with _OUTPUT_LOCK:
        print(table)


@contextmanager
def timed_stage(
    stage: str,
    *,
    detail: str = "",
    heartbeat_seconds: float = 10.0,
) -> Iterator[None]:
    """Print start/completion/failure rows and periodic WAITING heartbeats."""
    started = time.monotonic()
    stop = threading.Event()
    _render(stage, "[yellow]STARTED[/yellow]", 0.0, detail)

    def heartbeat() -> None:
        while not stop.wait(heartbeat_seconds):
            _render(
                stage,
                "[bold yellow]WAITING[/bold yellow]",
                time.monotonic() - started,
                "Still running; no completion received yet",
            )

    watcher = threading.Thread(target=heartbeat, name="instant-memory-stage-watch", daemon=True)
    watcher.start()
    try:
        yield
    except BaseException as exc:
        _render(
            stage,
            "[bold red]FAILED[/bold red]",
            time.monotonic() - started,
            f"{type(exc).__name__}: {exc}",
        )
        raise
    else:
        _render(stage, "[bold green]COMPLETED[/bold green]", time.monotonic() - started, detail)
    finally:
        stop.set()
        watcher.join(timeout=1.0)
