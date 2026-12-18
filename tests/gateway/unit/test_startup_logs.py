"""StartupLogTailer 单元测试（临时文件 + 假 sleep，无真实等待）。"""
from __future__ import annotations

import asyncio
import logging


def test_startup_log_tailer_reads_new_lines_and_stops_when_ready(tmp_path, caplog):
    from gateway.startup_logs import StartupLogTailer

    async def run():
        p = tmp_path / "prefill.log"
        d = tmp_path / "decode.log"
        p.write_text("", encoding="utf-8")
        state = {"ready": False, "sleeps": 0}

        async def fake_sleep(delay):
            state["sleeps"] += 1
            if state["sleeps"] == 1:
                with p.open("a", encoding="utf-8") as fh:
                    fh.write("line one\nline two\n")
                    fh.write("partial")
            elif state["sleeps"] == 2:
                with p.open("a", encoding="utf-8") as fh:
                    fh.write("-rest\n")
                with d.open("a", encoding="utf-8") as fh:
                    fh.write("decode ready\n")
            elif state["sleeps"] == 3:
                # 文件截断后重新写入（比之前的 pos 更短）
                p.write_text("after truncate\n", encoding="utf-8")
            else:
                state["ready"] = True

        tailer = StartupLogTailer(
            (("Prefill", str(p)), ("Decode", str(d))),
            sleep=fake_sleep,
        )
        await tailer.tail(lambda: state.get("ready", False))

    with caplog.at_level(logging.INFO):
        asyncio.run(run())
    messages = [rec.getMessage() for rec in caplog.records]
    assert "[Prefill] line one" in messages
    assert "[Prefill] line two" in messages
    assert "[Prefill] partial-rest" in messages
    assert "[Prefill] after truncate" in messages
    assert "[Decode] decode ready" in messages
    assert any("Both backends ready" in m for m in messages)


def test_startup_log_tailer_ignores_missing_file(tmp_path):
    from gateway.startup_logs import StartupLogTailer

    async def run():
        state = {"sleeps": 0}

        async def fake_sleep(delay):
            state["sleeps"] += 1
            if state["sleeps"] >= 1:
                state["ready"] = True

        tailer = StartupLogTailer(
            (("Prefill", str(tmp_path / "missing.log")),),
            sleep=fake_sleep,
        )
        await tailer.tail(lambda: state.get("ready", False))
        assert state["sleeps"] >= 1

    asyncio.run(run())
