"""
StepTimeSampler

Step-level timing sampler for TraceML.

Reads StepTimeBatch objects from the STEP timing queue, resolves GPU timings
asynchronously (without blocking training), aggregates repeated regions within
each batch, and persists one record per flushed batch.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Deque, Dict, Tuple

from traceml_ai.instrumentation.collectives import CollectiveStep
from traceml_ai.instrumentation.step_events import (
    StepTimeBatch,
    TimeEvent,
    drain_step_time_batches,
)
from traceml_ai.samplers.base_sampler import BaseSampler
from traceml_ai.samplers.schema.step_time_schema import StepTimeEventSample

_CPU_DURATION_EVENT_NAMES = frozenset(
    {
        "_traceml_internal:dataloader_next",
        "_traceml_internal:step_time",
    }
)


class StepTimeSampler(BaseSampler):
    """
    Sampler for STEP-scoped timing.
    """

    def __init__(self) -> None:
        super().__init__(
            sampler_name="StepTimeSampler",
            table_name="StepTimeTable",
        )

        self._pending: Deque[StepTimeBatch] = deque()
        self._communication: list[tuple[int, CollectiveStep]] = []
        self.sample_idx = 0

    def _ingest_queue(self) -> None:
        """
        Drain shared STEP queue and append all batches into local FIFO buffer.
        """
        for batch in drain_step_time_batches():
            self._pending.append(batch)
            comm = batch.communication
            if comm and (comm.launches or comm.dropped):
                timestamp = max(evt.cpu_end for evt in batch.events)
                self._communication.append((round(timestamp * 1e9), comm))

    def _sample_communication(self) -> None:
        """Poll independently of the ordered Step Time FIFO in either direction."""
        pending = []
        for timestamp, batch in self._communication:
            # Poll even the launches following an unfinished one, so their
            # Work objects need not keep output tensors alive.
            if not all([event.try_resolve() for event in batch.launches]):
                pending.append((timestamp, batch))
                continue
            breakdown = defaultdict(lambda: {"count": 0, "work_ms": 0.0})
            total = 0.0
            missing = batch.dropped
            for event in batch.launches:
                stats = breakdown[event.operation, event.phase, event.source]
                stats["count"] += 1
                if event.duration_ms is None:
                    missing += 1
                    stats["work_ms"] = None
                else:
                    total += event.duration_ms
                    if stats["work_ms"] is not None:
                        stats["work_ms"] += event.duration_ms
            self._add_record(
                {
                    "timestamp_unix_ns": timestamp,
                    "step": batch.step,
                    "communication_work_ms": None if missing else total,
                    "collective_count": len(batch.launches) + batch.dropped,
                    "untimed_count": missing,
                    "breakdown": [
                        {
                            "operation": op,
                            "phase": phase,
                            "source": source,
                            **stats,
                        }
                        for (op, phase, source), stats in breakdown.items()
                    ],
                },
                table_name="StepCommunicationTable",
            )
        self._communication = pending

    @staticmethod
    def _cpu_duration_ms(evt: TimeEvent) -> float:
        return (evt.cpu_end - evt.cpu_start) * 1000.0

    @staticmethod
    def _duration_uses_gpu(evt: TimeEvent) -> bool:
        """
        Return whether `duration_ms` should use the recorded GPU clock.

        Input Wait and the raw traced-step event keep CPU-wall
        `duration_ms` for compatibility while still carrying nullable
        `gpu_ms` evidence for later analysis.
        """
        return (
            evt.gpu_time_ms is not None
            and str(evt.name) not in _CPU_DURATION_EVENT_NAMES
        )

    def _step_is_resolved(self, batch: StepTimeBatch) -> bool:
        """
        Return True if all events in the batch are resolved.
        """
        return all(evt.try_resolve() for evt in batch.events)

    def _build_step_payload(
        self, batch: StepTimeBatch
    ) -> Tuple[int, Dict[str, Dict[str, Dict[str, Any]]]]:
        """
        Build a single per-step payload containing all aggregated event timings.
        """
        sum_cpu_ms: Dict[Tuple[str, str], float] = defaultdict(float)
        sum_gpu_ms: Dict[Tuple[str, str], float] = defaultdict(float)
        n_gpu_ms: Dict[Tuple[str, str], int] = defaultdict(int)
        n_gpu_clock: Dict[Tuple[str, str], int] = defaultdict(int)
        n_calls: Dict[Tuple[str, str], int] = defaultdict(int)

        ts_max = 0.0

        for evt in batch.events:
            ts_max = float(max(ts_max, float(evt.cpu_end)))

            has_gpu_timing = evt.gpu_time_ms is not None
            cpu_ms = float(self._cpu_duration_ms(evt))
            gpu_ms = float(evt.gpu_time_ms) if has_gpu_timing else None

            key = (str(evt.name), str(evt.device))
            sum_cpu_ms[key] += cpu_ms
            if gpu_ms is not None:
                sum_gpu_ms[key] += gpu_ms
                n_gpu_ms[key] += 1
            if self._duration_uses_gpu(evt):
                n_gpu_clock[key] += 1
            n_calls[key] += 1

        events: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for (name, device), count in n_calls.items():
            key = (name, device)
            # One CPU-clock call makes the whole entry CPU-clock.
            is_gpu = n_gpu_clock[key] == count
            # A clock total is complete only when every call measured
            # it; a partial sum is reported as None, never as a number.
            gpu_complete = n_gpu_ms[key] == count
            events[name][device] = {
                "is_gpu": bool(is_gpu),
                "duration_ms": float(
                    sum_gpu_ms[key] if is_gpu else sum_cpu_ms[key]
                ),
                "cpu_ms": float(sum_cpu_ms[key]),
                "gpu_ms": (float(sum_gpu_ms[key]) if gpu_complete else None),
                "n_calls": int(count),
            }

        return int(round(ts_max * 1_000_000_000)), dict(events)

    def _save_step(
        self, step: int, timestamp_unix_ns: int, events: Dict[str, Any]
    ) -> None:
        """
        Persist one step-aligned record.
        """
        sample = StepTimeEventSample(
            seq=self.sample_idx,
            timestamp_unix_ns=timestamp_unix_ns,
            step=int(step),
            events=events,
        )
        self._add_record(sample.to_wire())

    def sample(self) -> None:
        """
        Drain -> resolve earliest step -> aggregate -> persist.
        """
        self.sample_idx += 1

        try:
            self._ingest_queue()
            self._sample_communication()

            while self._pending:
                batch = self._pending[0]
                if not self._step_is_resolved(batch):
                    return

                self._pending.popleft()

                timestamp_unix_ns, events = self._build_step_payload(batch)
                self._save_step(
                    step=int(batch.step),
                    timestamp_unix_ns=timestamp_unix_ns,
                    events=events,
                )

        except Exception as e:
            self.logger.error(f"[TraceML] StepTimeSampler error: {e}")

    def has_pending_recording_data(self) -> bool:
        """Return True while unresolved step timing batches remain buffered."""
        return bool(self._pending or self._communication)
