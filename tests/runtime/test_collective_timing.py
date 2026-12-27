# Copyright 2026 OptAI UG (haftungsbeschraenkt)
# SPDX-License-Identifier: Apache-2.0

"""Exercise the actual step queue, sender and SQLite writer without CUDA."""

import json
import sqlite3
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from traceml_ai.aggregator.sqlite_writer import (
    SQLiteWriterConfig,
    SQLiteWriterSimple,
)
from traceml_ai.instrumentation import collectives, step_events
from traceml_ai.runtime import state
from traceml_ai.runtime.sender import SenderIdentity
from traceml_ai.samplers.step_time_sampler import StepTimeSampler
from traceml_ai.utils.timing import timed_region


@pytest.fixture
def isolated_capture(monkeypatch):
    monkeypatch.delenv("TRACEML_DISABLED", raising=False)
    monkeypatch.setenv("TRACEML_COLLECTIVE_TIMING", "1")
    monkeypatch.setattr(step_events, "_launches_since_poll", 0)
    monkeypatch.setattr(
        state, "_DEFAULT_TRACE_SESSION_STATE", state.TraceSessionState()
    )
    monkeypatch.setattr(
        state, "_DEFAULT_TRACE_RECORDING_STATE", state.TraceMLRecordingState()
    )
    monkeypatch.setattr(step_events, "_STEP_TIME_QUEUE", Queue())
    monkeypatch.setattr(
        step_events, "_ACTIVE_STEP_CAPTURE", step_events.StepCapture()
    )


@pytest.fixture
def launch(isolated_capture, monkeypatch):
    monkeypatch.setattr(
        collectives, "_install", lambda: (None, collectives.CollectiveStep)
    )
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: False
    )
    monkeypatch.setattr(
        collectives,
        "dist",
        SimpleNamespace(
            ProcessGroup=SimpleNamespace(unbox=lambda obj: obj),
            Work=SimpleNamespace(unbox=lambda obj: obj),
        ),
    )
    keys = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA).add(
        torch._C.DispatchKey.BackendSelect
    )

    def send(work, operation="all_reduce", group=None, *, sync=False):
        op = Mock()
        op._schema.arguments = [SimpleNamespace(name="process_group")]
        if sync:
            op._schema.arguments.append(SimpleNamespace(name="async_op"))
        op.redispatch.return_value = ([], work)
        observer = collectives._observer(op, operation)
        result = observer(keys, group or Mock(), *([False] if sync else []))
        op.redispatch.assert_called_once()
        assert result is op.redispatch.return_value

    return send


def _region(name="step_time"):
    return timed_region("_traceml_internal:" + name, record_gpu_events=False)


def _complete():
    step = state.get_trace_session_state().advance_step()
    assert step_events.complete_step_capture(
        step_events.begin_step_capture(), step
    )


def _work(ms):
    work = Mock()
    work.is_completed.return_value = True
    work._get_duration.return_value = ms
    return work


def test_late_completion_after_sqlite_flush_keeps_launch_step_and_phase(
    launch, tmp_path
):
    sampler = StepTimeSampler()
    sampler.sender.identity = SenderIdentity(
        global_rank=7, local_rank=1, world_size=8
    )
    path = tmp_path / "telemetry"
    writer = SQLiteWriterSimple(SQLiteWriterConfig(path=str(path)))
    writer.start()

    def flush():
        sampler.sample()
        writer.ingest(sampler.sender.collect_payload())
        assert writer.force_flush()

    slow = _work(3.5)
    slow.is_completed.return_value = False
    try:
        with _region(), _region("backward_time"):
            launch(slow)
            launch(_work(1.5))
        _complete()
        slow.is_completed.assert_not_called()
        flush()
        assert sampler.has_pending_recording_data()
        with sqlite3.connect(path) as db:
            first = db.execute("SELECT * FROM step_time_samples").fetchall()
            assert len(first) == 1
            assert not db.execute(
                "SELECT * FROM step_communication_samples"
            ).fetchall()
            with _region():
                with _region("forward_time"):
                    launch(_work(0.0), "all_gather")
                launch(_work(2.0))
            _complete()
            flush()
            assert db.execute(
                "SELECT step FROM step_communication_samples"
            ).fetchall() == [(2,)]
            slow._get_duration.assert_not_called()
            slow.is_completed.return_value = True
            flush()
            assert not sampler.has_pending_recording_data()
            assert (
                db.execute(
                    "SELECT * FROM step_time_samples WHERE step=1"
                ).fetchall()
                == first
            )
            rows = db.execute("""
                SELECT c.global_rank, c.step, communication_work_ms, collective_count, breakdown_json
                FROM step_communication_samples c JOIN step_time_samples t
                USING (global_rank, step, timestamp_unix_ns) ORDER BY c.step
            """).fetchall()
            assert [r[:4] for r in rows] == [(7, 1, 5.0, 2), (7, 2, 2.0, 2)]
            assert json.loads(rows[0][4]) == [
                {
                    "operation": "all_reduce",
                    "source": "nccl",
                    "phase": "backward",
                    "work_ms": 5.0,
                    "count": 2,
                }
            ]
            assert [s["phase"] for s in json.loads(rows[1][4])] == [
                "forward",
                "unknown",
            ]
        slow.wait.assert_not_called()
        slow._get_duration.assert_called_once()
    finally:
        assert writer.finalize().ok


def test_abort_and_partial_timing(launch, monkeypatch):
    with _region():
        launch(_work(99))
    assert step_events.abort_step_capture(step_events.begin_step_capture())
    broken = _work(None)
    broken._get_duration.side_effect = RuntimeError("timing disabled")
    with _region():
        launch(broken)
        launch(_work(1.0))
        monkeypatch.setattr(collectives, "_MAX_PENDING", 0)
        launch(_work(42))
    _complete()
    sampler = StepTimeSampler()
    sampler.sample()
    assert not sampler.has_pending_recording_data()
    (row,) = sampler.db.all_tables()["StepCommunicationTable"]
    assert row["step"] == 1 and row["collective_count"] == 3
    assert row["communication_work_ms"] is None
    assert row["untimed_count"] == 2


@pytest.mark.parametrize("invalid", [-1.0, float("nan"), float("inf")])
def test_invalid_duration_keeps_count_but_invalidates_total(launch, invalid):
    with _region():
        launch(_work(invalid))
        launch(_work(1.0))
    _complete()
    sampler = StepTimeSampler()
    sampler.sample()
    (row,) = sampler.db.all_tables()["StepCommunicationTable"]
    assert row["collective_count"] == 2
    assert row["untimed_count"] == 1
    assert row["communication_work_ms"] is None
    (part,) = row["breakdown"]
    assert part["count"] == 2 and part["work_ms"] is None


def test_unavailable_timing_and_out_of_step_calls_pass_through(launch):
    work = _work(1.5)
    launch(work)
    with _region():
        group = Mock()
        group._enable_collectives_timing.side_effect = RuntimeError(
            "no timing"
        )
        launch(work, group=group)
    _complete()
    sampler = StepTimeSampler()
    sampler.sample()
    assert set(sampler.db.all_tables()) == {"StepTimeTable"}
    work.is_completed.assert_not_called()


def test_no_nccl_or_dispatch_api(isolated_capture, monkeypatch):
    monkeypatch.setattr(collectives, "dist", SimpleNamespace())
    collectives._install.cache_clear()
    try:
        with _region():
            assert step_events.begin_step_capture().communication is None
    finally:
        collectives._install.cache_clear()


def test_synchronous_null_work_uses_current_stream_events(launch, monkeypatch):
    start, end = Mock(), Mock()
    end.query.side_effect = [False, True]
    start.elapsed_time.return_value = 0.75
    release = Mock()
    monkeypatch.setattr(
        collectives, "get_cuda_event", Mock(side_effect=[start, end])
    )
    monkeypatch.setattr(collectives, "return_cuda_event", release)
    with _region(), timed_region("reshard", record_gpu_events=False):
        launch(None, "all_gather", sync=True)
    _complete()
    start.record.assert_called_once()
    end.record.assert_called_once()
    end.query.assert_not_called()
    sampler = StepTimeSampler()
    sampler.sample()
    start.elapsed_time.assert_not_called()
    assert sampler.has_pending_recording_data()
    sampler.sample()
    (row,) = sampler.db.all_tables()["StepCommunicationTable"]
    (part,) = row["breakdown"]
    assert part["source"] == "current_stream"
    assert part["phase"] == "reshard"
    assert row["communication_work_ms"] == 0.75
    assert release.call_count == 2
    end.synchronize.assert_not_called()


def test_disabled_does_not_register_kernels(isolated_capture, monkeypatch):
    monkeypatch.delenv("TRACEML_COLLECTIVE_TIMING")
    install = Mock()
    monkeypatch.setattr(collectives, "_install", install)
    with _region():
        assert step_events.begin_step_capture().communication is None
    install.assert_not_called()


def test_collective_failure_propagates_once(launch):
    op = Mock()
    op._schema.arguments = [SimpleNamespace(name="process_group")]
    op.redispatch.side_effect = RuntimeError("training failure")
    observer = collectives._observer(op, "broadcast")
    keys = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)
    with _region(), pytest.raises(RuntimeError, match="training failure"):
        observer(keys, Mock())
    op.redispatch.assert_called_once()
    assert not step_events.begin_step_capture().communication.launches


def test_wake_sampler_in_batches_and_release_completed_outputs(
    launch, monkeypatch
):
    wake = Mock()
    monkeypatch.setattr(state, "_STEP_QUEUE_DRAIN_WAKE", wake)
    slow = _work(4.0)
    slow.is_completed.return_value = False
    for i in range(2):
        with _region():
            for j in range(8):
                launch(slow if i == j == 0 else _work(0.5))
        _complete()
        assert wake.call_count == i
    sampler = StepTimeSampler()
    sampler.sample()
    assert len(collectives._pending) == 1
    slow.is_completed.return_value = True
    sampler.sample()
    assert not collectives._pending


def test_slow_work_does_not_wake_sampler_every_step(launch, monkeypatch):
    wake = Mock()
    monkeypatch.setattr(state, "_STEP_QUEUE_DRAIN_WAKE", wake)
    sampler = StepTimeSampler()
    slow = _work(1.0)
    slow.is_completed.return_value = False
    for i in range(16):
        with _region():
            launch(slow)
            launch(slow)
        _complete()
        assert wake.call_count == (i + 1) // 8
        if (i + 1) % 8 == 0:
            sampler.sample()
    assert slow.is_completed.call_count == 16 + 32
    slow.is_completed.return_value = True
    sampler.sample()
    assert not sampler.has_pending_recording_data()
    assert not collectives._pending


def test_async_work_unboxed_once_by_sampler(launch, monkeypatch):
    slow = _work(0.75)
    slow.is_completed.side_effect = [False, True]
    unbox = Mock(return_value=slow)
    monkeypatch.setattr(collectives.dist.Work, "unbox", unbox)
    handle = object()
    with _region():
        launch(handle)
    _complete()
    unbox.assert_not_called()
    sampler = StepTimeSampler()
    sampler.sample()
    assert sampler.has_pending_recording_data()
    sampler.sample()
    unbox.assert_called_once_with(handle)
    (row,) = sampler.db.all_tables()["StepCommunicationTable"]
    assert row["communication_work_ms"] == 0.75
    assert not collectives._pending


def test_async_unbox_error_is_counted_as_untimed(launch, monkeypatch):
    monkeypatch.setattr(
        collectives.dist.Work, "unbox", Mock(side_effect=RuntimeError)
    )
    with _region():
        launch(object())
    _complete()
    sampler = StepTimeSampler()
    sampler.sample()
    (row,) = sampler.db.all_tables()["StepCommunicationTable"]
    assert row["collective_count"] == row["untimed_count"] == 1
    assert row["communication_work_ms"] is None
    assert not collectives._pending


def test_early_poll_releases_work_without_consuming_the_step(
    launch, monkeypatch
):
    wake = Mock()
    monkeypatch.setattr(state, "_STEP_QUEUE_DRAIN_WAKE", wake)
    work = _work(0.5)
    with _region(), _region("backward_time"):
        for _ in range(16):
            launch(work)
    _complete()
    work.is_completed.assert_not_called()
    (poll,) = wake.call_args.args
    poll()
    assert not collectives._pending
    assert step_events._STEP_TIME_QUEUE.qsize() == 1
    sampler = StepTimeSampler()
    sampler.sample()
    (row,) = sampler.db.all_tables()["StepCommunicationTable"]
    assert row["communication_work_ms"] == 8
    assert work._get_duration.call_count == 16


@pytest.mark.parametrize("failure", ["version", "load", "register"])
def test_incompatible_native_extension_falls_back(monkeypatch, failure):
    import sys

    native = Mock()
    native.torch_version = torch.__version__.split("+")[0]
    if failure == "version":
        native.torch_version = "0.0.0"
    elif failure == "load":
        native.Library.side_effect = OSError("missing shared library")
    else:
        native.Library.return_value.observe.side_effect = RuntimeError("ABI")
    monkeypatch.setitem(sys.modules, "_traceml_collectives", native)
    monkeypatch.setattr(collectives.dist, "is_nccl_available", lambda: True)
    library = Mock()
    monkeypatch.setattr(torch.library, "Library", Mock(return_value=library))
    collectives._install.cache_clear()
    try:
        assert collectives._install() == (library, collectives.CollectiveStep)
        assert library.impl.called
        if failure == "version":
            native.Library.assert_not_called()
    finally:
        collectives._install.cache_clear()
