"""Gateway 本地 SQLite spool 与后台批量写入单元测试。"""
from __future__ import annotations

import asyncio

from gateway import config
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


def test_spool_writer_flushes_and_respects_queue_limit(tmp_path, monkeypatch):
    async def run():
        monkeypatch.setattr(config, "MONITOR_QUEUE_SIZE", 1)
        monkeypatch.setattr(config, "MONITOR_BATCH_SIZE", 2)
        monkeypatch.setattr(config, "MONITOR_FLUSH_INTERVAL_S", 0.02)
        spool = SqliteSpool(str(tmp_path / "writer.db"))
        writer = SpoolWriter(spool)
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
        reopened = SqliteSpool(str(tmp_path / "writer.db"))
        assert [row["event_id"] for row in reopened.fetch_batch(10)] == ["w1"]
        reopened.close()

    asyncio.run(run())


def test_batch_exporter_sends_batches_and_acks(tmp_path, monkeypatch):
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
