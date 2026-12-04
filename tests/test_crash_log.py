# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Per-session error logs and unclean-exit detection."""
from __future__ import annotations

from trainer.frontend.reporting import crash_log


def test_unclean_exit_is_reported_at_next_start(tmp_path):
    first = crash_log.begin_session(tmp_path, now=1_000_000)
    first.log.write_text("boom")
    assert first.previous_crash is None
    second = crash_log.begin_session(tmp_path, now=1_000_100)
    assert second.previous_crash == first.log.resolve()
    crash_log.end_session(tmp_path)
    third = crash_log.begin_session(tmp_path, now=1_000_200)
    assert third.previous_crash is None


def test_old_logs_are_pruned(tmp_path):
    for i in range(crash_log.KEEP_LOGS + 5):
        (tmp_path / f"perf-gs_{i:03d}.log").write_text("x")
    crash_log.begin_session(tmp_path)
    assert len(list(tmp_path.glob("perf-gs_*.log"))) <= crash_log.KEEP_LOGS
