"""Gateway 本地 SQLite spool 与后台批量写入单元测试。"""
from __future__ import annotations

import asyncio
import time

from gateway.config import GatewayConfig
from gateway.spool import BatchExporter, SpoolWriter, SqliteSpool


def test_sqlite_spool_batch_bounds_and_ack(tmp_path):
    path = str(tmp_path / "spool.db")
    spool = SqliteSpool(path, max_events=2, max_bytes=1024 * 1024, ttl_s=3600)
    events = [
        {
            "event_id": f"e{i}",
            "instance_id": "inst",
            "seq": i,
            "event": "request.completed",
            "request_id": f"r{i}",
        }
        for i in range(1, 4)
    ]
    dropped = spool.write_batch(events)
    assert dropped == 1
    rows = spool.fetch_batch(10)
    assert [row["event_id"] for row in rows] == ["e2", "e3"]
    # 重复 event_id 不计入也不报错
    spool.write_batch([events[1]])
    spool.ack(["e2"])
    assert spool.fetch_batch(10)[0]["event_id"] == "e3"
    spool.purge()
    stats = spool.stats()
    assert stats["pending"] == 1 and stats["acked"] == 0
    spool.close()


def test_spool_writer_flushes_and_respects_queue_limit(tmp_path):
    async def run():
        cfg = GatewayConfig(
            monitor_queue_size=1,
            monitor_batch_size=2,
            monitor_flush_interval_s=0.02,
        )
        spool = SqliteSpool(str(tmp_path / "writer.db"), cfg=cfg)
        writer = SpoolWriter(spool, cfg=cfg)
        event1 = {"event_id": "w1", "instance_id": "i", "seq": 1, "event": "request.completed"}
        event2 = {"event_id": "w2", "instance_id": "i", "seq": 2, "event": "request.completed"}
        assert writer.enqueue(event1) is True
        assert writer.enqueue(event2) is False
        assert writer.dropped_total == 1
        writer.start()
        for _ in range(100):
            if spool.stats()["pending"] >= 1:
                break
            await asyncio.sleep(0.02)
        await writer.stop()
        spool.close()
        reopened = SqliteSpool(str(tmp_path / "writer.db"))
        assert [row["event_id"] for row in reopened.fetch_batch(10)] == ["w1"]
        reopened.close()

    asyncio.run(run())


def test_batch_exporter_sends_batches_and_acks(tmp_path):
    async def run():
        spool = SqliteSpool(str(tmp_path / "export.db"))
        events = [
            {
                "event_id": f"x{i}",
                "instance_id": "i",
                "seq": i,
                "event": "request.completed",
                "request_id": f"r{i}",
            }
            for i in range(5)
        ]
        spool.write_batch(events)
        batches: list[list[dict]] = []

        class _Sink:
            async def publish_batch(self, batch):
                batches.append(batch)

        exporter = BatchExporter(
            spool, _Sink(), batch_size=2, interval_s=0.01, max_events_per_s=0
        )
        exporter.start()
        for _ in range(100):
            if spool.stats()["pending"] == 0:
                break
            await asyncio.sleep(0.02)
        await exporter.stop()
        assert [ev["event_id"] for batch in batches for ev in batch] == [
            "x0", "x1", "x2", "x3", "x4"
        ]
        assert all(1 <= len(batch) <= 2 for batch in batches)
        assert spool.stats()["pending"] == 0
        assert spool.stats()["acked"] == 5
        spool.close()

    asyncio.run(run())


def test_spool_ttl_max_bytes_retry_and_corrupt_payload(tmp_path):
    import sqlite3

    path = str(tmp_path / "limits.db")
    spool = SqliteSpool(path, max_events=10, max_bytes=10**9, ttl_s=10)
    spool.write_batch(
        [
            {
                "event_id": f"old{i}",
                "instance_id": "i",
                "seq": i,
                "event": "request.completed",
            }
            for i in range(2)
        ]
    )
    # TTL 清理
    spool._conn.execute("UPDATE gateway_events SET created_at = 0")
    spool._conn.commit()
    spool.purge()
    assert spool.fetch_batch(10) == []

    # max_bytes 清理最旧行
    event_a = {"event_id": "a", "instance_id": "i", "seq": 1, "event": "x"}
    event_b = {"event_id": "b", "instance_id": "i", "seq": 2, "event": "x"}
    probe = SqliteSpool(str(tmp_path / "probe.db"), max_events=10, max_bytes=10**9, ttl_s=0)
    probe.write_batch([event_a])
    one_bytes = probe.stats()["pending_bytes"]
    probe.close()
    spool2 = SqliteSpool(
        str(tmp_path / "bytes.db"), max_events=10, max_bytes=one_bytes, ttl_s=0
    )
    spool2.write_batch([event_a, event_b])
    rows = spool2.fetch_batch(10)
    assert [r["event_id"] for r in rows] == ["b"]
    spool2.close()

    spool3 = SqliteSpool(str(tmp_path / "retry.db"), max_events=10, max_bytes=10**9, ttl_s=0)
    spool3.write_batch(
        [
            {"event_id": "e1", "instance_id": "i", "seq": 1, "event": "x"},
            {"event_id": "e2", "instance_id": "i", "seq": 2, "event": "x"},
        ]
    )
    spool3.mark_failed(["e1"], 30.0)
    assert [r["event_id"] for r in spool3.fetch_batch(10)] == ["e2"]
    assert spool3.fetch_batch(10, now=time.time() + 31)  # 重试时间到后可再取
    spool3.ack(["e2"])
    spool3._conn.execute(
        "INSERT INTO gateway_events (event_id, event_type, payload_json, created_at, bytes) "
        "VALUES ('bad', 'x', '{bad json', 1, 1)"
    )
    spool3._conn.commit()
    bad = [r for r in spool3.fetch_batch(10) if r["event_id"] == "bad"]
    assert bad and bad[0]["payload"] == {}
    spool3.close()
    spool.close()


def test_spool_writer_flushes_without_real_sleep_and_keeps_spool_open(tmp_path):
    async def run():
        cfg = GatewayConfig(monitor_queue_size=8, monitor_batch_size=10, monitor_flush_interval_s=1.0)
        spool = SqliteSpool(str(tmp_path / "det.db"), cfg=cfg)
        writer = SpoolWriter(spool, cfg=cfg)
        writer.start()
        writer.enqueue(
            {"event_id": "e1", "instance_id": "i", "seq": 1, "event": "request.completed"}
        )
        await writer.stop()
        # stop 不关闭 spool，调用方仍可读取；所有权归 Gateway 生命周期。
        assert [r["event_id"] for r in spool.fetch_batch(10)] == ["e1"]
        spool.close()

    asyncio.run(run())


def test_batch_exporter_token_bucket_limits_and_waits():
    spool = SqliteSpool.__new__(SqliteSpool)
    exporter = BatchExporter(
        spool,
        object(),
        batch_size=10,
        interval_s=1.0,
        max_events_per_s=2.0,
        max_bytes_per_s=0,
    )
    batch = [{"event_id": str(i), "payload": {}, "bytes": 10, "attempts": 0} for i in range(5)]
    allowed, wait = exporter._take_batch(batch, 100.0)
    assert [item["event_id"] for item in allowed] == ["0", "1"]
    assert wait == 1.0
    allowed2, _ = exporter._take_batch(batch, 100.0)
    assert allowed2 == []
