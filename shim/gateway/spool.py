"""本地监控事件缓存（SQLite WAL）与后台批量写入基础设施。

请求路径只调用 SpoolWriter.enqueue()（非阻塞）；独立后台任务批量落盘。
后续远程数据库 exporter 可复用 SqliteSpool.fetch_batch()/ack()/mark_failed()，
并通过 BatchExporter + 具体 EventSink 做限速批量写入。
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import threading
import time
from typing import Protocol

from .config import GatewayConfig

logger = logging.getLogger("gateway.spool")


class EventSink(Protocol):
    async def publish_batch(self, events: list[dict]) -> None: ...


class SqliteSpool:
    """有界本地 SQLite 事件缓存（WAL）。

    status 列：0=pending，1=acked。acked 行由 purge 清理；未配置远程 exporter
    时也可作为本地持久化事件缓存由下游只读查询。
    """

    def __init__(
        self,
        path: str,
        max_events: int | None = None,
        max_bytes: int | None = None,
        ttl_s: float | None = None,
        cfg: GatewayConfig | None = None,
    ) -> None:
        self.path = path
        self.cfg = cfg or GatewayConfig()
        self.max_events = (
            self.cfg.monitor_spool_max_events if max_events is None else max_events
        )
        self.max_bytes = (
            self.cfg.monitor_spool_max_bytes if max_bytes is None else max_bytes
        )
        self.ttl_s = self.cfg.monitor_spool_ttl_s if ttl_s is None else ttl_s
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._conn = sqlite3.connect(path, timeout=5.0, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS gateway_events (
                event_id TEXT PRIMARY KEY,
                instance_id TEXT,
                seq INTEGER,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                bytes INTEGER NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                next_retry_at REAL NOT NULL DEFAULT 0,
                acked INTEGER NOT NULL DEFAULT 0,
                acked_at REAL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_gateway_events_pending "
            "ON gateway_events(acked, next_retry_at, created_at)"
        )
        self._conn.commit()
        self.dropped_total = 0
        self.write_errors_total = 0

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    @staticmethod
    def _encode(event: dict) -> tuple[str, bytes]:
        payload = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
        return payload, payload.encode("utf-8")

    def _enforce_limits(self, now: float) -> int:
        dropped = 0
        # 先删除已确认事件，再处理 TTL/容量上限。
        self._conn.execute(
            "DELETE FROM gateway_events WHERE acked = 1 AND acked_at IS NOT NULL AND acked_at <= ?",
            (now,),
        )
        if self.ttl_s > 0:
            cur = self._conn.execute(
                "DELETE FROM gateway_events WHERE acked = 0 AND created_at < ?",
                (now - self.ttl_s,),
            )
            dropped += max(0, cur.rowcount)
        if self.max_events > 0:
            count = self._conn.execute(
                "SELECT COUNT(*) FROM gateway_events WHERE acked = 0"
            ).fetchone()[0]
            if count > self.max_events:
                excess = count - self.max_events
                cur = self._conn.execute(
                    "DELETE FROM gateway_events WHERE event_id IN ("
                    "SELECT event_id FROM gateway_events WHERE acked = 0 "
                    "ORDER BY created_at ASC, rowid ASC LIMIT ?)",
                    (excess,),
                )
                dropped += max(0, cur.rowcount)
        if self.max_bytes > 0:
            total = self._conn.execute(
                "SELECT COALESCE(SUM(bytes), 0) FROM gateway_events WHERE acked = 0"
            ).fetchone()[0]
            while total > self.max_bytes:
                row = self._conn.execute(
                    "SELECT event_id, bytes FROM gateway_events WHERE acked = 0 "
                    "ORDER BY created_at ASC, rowid ASC LIMIT 1"
                ).fetchone()
                if row is None:
                    break
                self._conn.execute("DELETE FROM gateway_events WHERE event_id = ?", (row[0],))
                total -= row[1]
                dropped += 1
        if dropped:
            self.dropped_total += dropped
        return dropped

    def write_batch(self, events: list[dict]) -> int:
        if not events:
            return 0
        with self._lock:
            now = time.time()
            rows = []
            for event in events:
                payload, encoded = self._encode(event)
                rows.append(
                    (
                        str(event.get("event_id") or ""),
                        str(event.get("instance_id") or ""),
                        int(event.get("seq") or 0),
                        str(event.get("event") or ""),
                        payload,
                        now,
                        len(encoded),
                    )
                )
            try:
                with self._conn:
                    self._conn.executemany(
                        "INSERT OR IGNORE INTO gateway_events "
                        "(event_id, instance_id, seq, event_type, payload_json, created_at, bytes) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        rows,
                    )
                    dropped = self._enforce_limits(now)
                return dropped
            except Exception:
                self.write_errors_total += 1
                logger.exception("sqlite spool write_batch failed (%s)", self.path)
                return 0

    def purge(self) -> int:
        with self._lock:
            try:
                with self._conn:
                    return self._enforce_limits(time.time())
            except Exception:
                self.write_errors_total += 1
                logger.exception("sqlite spool purge failed (%s)", self.path)
                return 0

    def fetch_batch(self, limit: int, now: float | None = None) -> list[dict]:
        now = time.time() if now is None else now
        with self._lock:
            rows = self._conn.execute(
                "SELECT event_id, payload_json, attempts, bytes FROM gateway_events "
                "WHERE acked = 0 AND next_retry_at <= ? "
                "ORDER BY seq ASC, created_at ASC, rowid ASC LIMIT ?",
                (now, limit),
            ).fetchall()
        out = []
        for event_id, payload_json, attempts, nbytes in rows:
            try:
                payload = json.loads(payload_json)
            except Exception:
                payload = {}
            out.append(
                {"event_id": event_id, "payload": payload, "attempts": attempts, "bytes": nbytes}
            )
        return out

    def ack(self, event_ids: list[str]) -> None:
        if not event_ids:
            return
        now = time.time()
        with self._lock:
            try:
                with self._conn:
                    self._conn.executemany(
                        "UPDATE gateway_events SET acked = 1, acked_at = ? WHERE event_id = ?",
                        [(now, event_id) for event_id in event_ids],
                    )
            except Exception:
                self.write_errors_total += 1
                logger.exception("sqlite spool ack failed (%s)", self.path)

    def mark_failed(self, event_ids: list[str], delay_s: float) -> None:
        if not event_ids:
            return
        next_retry = time.time() + max(0.0, delay_s)
        with self._lock:
            try:
                with self._conn:
                    self._conn.executemany(
                        "UPDATE gateway_events SET attempts = attempts + 1, next_retry_at = ? "
                        "WHERE event_id = ?",
                        [(next_retry, event_id) for event_id in event_ids],
                    )
            except Exception:
                self.write_errors_total += 1
                logger.exception("sqlite spool mark_failed failed (%s)", self.path)

    def stats(self) -> dict:
        with self._lock:
            pending, bytes_sum = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(bytes), 0) FROM gateway_events WHERE acked = 0"
            ).fetchone()
            acked = self._conn.execute(
                "SELECT COUNT(*) FROM gateway_events WHERE acked = 1"
            ).fetchone()[0]
        return {
            "path": self.path,
            "pending": pending,
            "acked": acked,
            "pending_bytes": bytes_sum,
            "dropped_total": self.dropped_total,
            "write_errors_total": self.write_errors_total,
        }


class SpoolWriter:
    """异步批量本地写入器：请求完成回调只做非阻塞 enqueue。"""

    def __init__(
        self,
        spool: SqliteSpool,
        cfg: GatewayConfig | None = None,
        *,
        queue_size: int | None = None,
        batch_size: int | None = None,
        flush_interval_s: float | None = None,
    ) -> None:
        self.spool = spool
        self.cfg = cfg or GatewayConfig()
        qsize = self.cfg.monitor_queue_size if queue_size is None else queue_size
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=max(1, qsize))
        self.batch_size = max(
            1,
            self.cfg.monitor_batch_size if batch_size is None else batch_size,
        )
        self.flush_interval_s = max(
            0.01,
            self.cfg.monitor_flush_interval_s
            if flush_interval_s is None
            else flush_interval_s,
        )
        self.dropped_total = 0
        self._task: asyncio.Task | None = None
        self._closing = False

    def enqueue(self, event: dict) -> bool:
        if self._closing:
            return False
        try:
            self.queue.put_nowait(event)
            return True
        except asyncio.QueueFull:
            self.dropped_total += 1
            return False

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        batch_size = self.batch_size
        flush_interval = self.flush_interval_s
        loop = asyncio.get_running_loop()
        last_purge = time.time()
        while True:
            first = await self.queue.get()
            if first is None:  # stop sentinel
                break
            batch = [first]
            saw_sentinel = False
            deadline = loop.time() + flush_interval
            while len(batch) < batch_size:
                timeout = deadline - loop.time()
                if timeout <= 0:
                    break
                try:
                    item = await asyncio.wait_for(self.queue.get(), timeout=timeout)
                except asyncio.TimeoutError:
                    break
                if item is None:
                    saw_sentinel = True
                    break
                batch.append(item)
            try:
                await asyncio.to_thread(self.spool.write_batch, batch)
            except Exception:
                logger.exception("spool batch writer failed")
            if saw_sentinel:
                break
            if time.time() - last_purge >= 60.0:
                await asyncio.to_thread(self.spool.purge)
                last_purge = time.time()
        # 结束前再 purge 一次并在调用方 close spool。

    async def stop(self) -> None:
        self._closing = True
        if self._task is not None:
            # 通过哨兵让后台任务先写完已出队批次，避免取消打断 SQLite 写入。
            if not self._task.done():
                try:
                    await asyncio.wait_for(self.queue.put(None), timeout=5.0)
                except asyncio.TimeoutError:
                    pass
            try:
                await asyncio.wait_for(self._task, timeout=30.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._task.cancel()
                await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        # SqliteSpool 的所有权归调用方（Gateway lifespan）：这里只刷新并停止后台任务。
        await asyncio.to_thread(self.spool.purge)

    def stats(self) -> dict:
        return {"queue_depth": self.queue.qsize(), "enqueue_dropped_total": self.dropped_total}


class BatchExporter:
    """预留的远程事件批量导出器（可配限速与失败退避）。

    具体数据库适配器实现 EventSink.publish_batch；当前没有默认数据库实现，
    由后续部署按需接入。导出失败只标记重试，不影响 gateway 请求路径。
    """

    def __init__(
        self,
        spool: SqliteSpool,
        sink: EventSink,
        *,
        batch_size: int | None = None,
        interval_s: float | None = None,
        max_events_per_s: float | None = None,
        max_bytes_per_s: float | None = None,
        timeout_s: float | None = None,
        cfg: GatewayConfig | None = None,
    ) -> None:
        self.spool = spool
        self.sink = sink
        self.cfg = cfg or GatewayConfig()
        self.batch_size = max(
            1, batch_size or self.cfg.monitor_batch_size
        )
        self.interval_s = max(
            0.01, interval_s or self.cfg.monitor_flush_interval_s
        )
        self.max_events_per_s = (
            self.cfg.monitor_max_events_per_s
            if max_events_per_s is None
            else max_events_per_s
        )
        self.max_bytes_per_s = (
            self.cfg.monitor_max_bytes_per_s
            if max_bytes_per_s is None
            else max_bytes_per_s
        )
        self.timeout_s = (
            self.cfg.monitor_db_timeout_s if timeout_s is None else timeout_s
        )
        self._task: asyncio.Task | None = None
        self.events_sent = 0
        self.failures = 0
        self._event_budget = 0.0
        self._byte_budget = 0.0
        self._last_refill = 0.0

    def _refill(self, now: float) -> None:
        if self._last_refill == 0.0:
            self._last_refill = now
            self._event_budget = self.max_events_per_s or 0.0
            self._byte_budget = self.max_bytes_per_s or 0.0
            return
        elapsed = max(0.0, now - self._last_refill)
        self._last_refill = now
        if self.max_events_per_s and self.max_events_per_s > 0:
            self._event_budget = min(
                self.max_events_per_s, self._event_budget + elapsed * self.max_events_per_s
            )
        if self.max_bytes_per_s and self.max_bytes_per_s > 0:
            self._byte_budget = min(
                self.max_bytes_per_s, self._byte_budget + elapsed * self.max_bytes_per_s
            )

    def _take_batch(self, batch: list[dict], now: float) -> tuple[list[dict], float]:
        """按令牌桶从 batch 头部取可发送事件，返回 (batch, 需要等待秒数)。"""
        self._refill(now)
        allowed = list(batch)
        if self.max_events_per_s and self.max_events_per_s > 0:
            allowed = allowed[: max(0, int(self._event_budget))]
        if self.max_bytes_per_s and self.max_bytes_per_s > 0 and allowed:
            selected: list[dict] = []
            used = 0.0
            for item in allowed:
                if selected and used + item["bytes"] > self._byte_budget:
                    break
                selected.append(item)
                used += item["bytes"]
            allowed = selected
        if not allowed:
            # 预算不足：等待不足一个请求的时间后重试。
            waits = []
            if self.max_events_per_s and self.max_events_per_s > 0:
                waits.append((1.0 - self._event_budget) / self.max_events_per_s)
            if self.max_bytes_per_s and self.max_bytes_per_s > 0:
                waits.append((batch[0]["bytes"] - self._byte_budget) / self.max_bytes_per_s)
            return [], max(0.01, min(waits) if waits else 0.01)
        if self.max_events_per_s and self.max_events_per_s > 0:
            self._event_budget -= len(allowed)
        if self.max_bytes_per_s and self.max_bytes_per_s > 0:
            self._byte_budget -= sum(item["bytes"] for item in allowed)
        return allowed, self.interval_s

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            batch = await asyncio.to_thread(self.spool.fetch_batch, self.batch_size)
            if not batch:
                await asyncio.sleep(self.interval_s)
                continue
            batch, wait = self._take_batch(batch, loop.time())
            if not batch:
                await asyncio.sleep(wait)
                continue
            event_ids = [item["event_id"] for item in batch]
            payloads = [item["payload"] for item in batch]
            try:
                await asyncio.wait_for(self.sink.publish_batch(payloads), timeout=self.timeout_s)
            except Exception as exc:
                self.failures += 1
                delay = min(60.0, self.interval_s * (2 ** min(6, self.failures - 1)))
                logger.warning(
                    "monitor exporter batch failed (%d events): %s; retry in %.1fs",
                    len(batch),
                    exc,
                    delay,
                )
                await asyncio.to_thread(self.spool.mark_failed, event_ids, delay)
            else:
                await asyncio.to_thread(self.spool.ack, event_ids)
                self.events_sent += len(batch)
                self.failures = 0
            await asyncio.sleep(max(self.interval_s, wait))

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
