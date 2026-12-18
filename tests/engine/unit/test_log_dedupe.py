"""engine/log_dedupe 纯过滤状态机、RawLog 与 supervisor 集成单元测试。"""
from __future__ import annotations

import io
import sys

from engine import log_dedupe


def test_normalize_key_strips_prefix_timestamps_rank_and_numbers():
    line = "(EngineCore pid=123) 2026-12-18 12:00:00,123 Worker_TP0_EP1 NPU 3 rank=2 took 12.5 ms [123-456]"
    norm = log_dedupe.normalize_key(line)
    assert "pid=" not in norm
    assert "2026-12-18" not in norm
    assert "Worker_TP0_EP1" not in norm
    assert "rank_N" in norm
    assert "NPU" in norm
    assert "N" in norm
    assert log_dedupe.normalize_key("NPU 3") == "NPU_N"
    norm2 = log_dedupe.normalize_key(
        "(EngineCore pid=999) 2026-12-18 12:00:01,999 Worker_TP7_EP8 NPU 9 rank=7 took 99.1 ms [1-2]"
    )
    assert norm == norm2
    assert len(log_dedupe.digest_key(line)) == 16
    assert log_dedupe.digest_key(line) == log_dedupe.digest_key(
        "(EngineCore pid=999) 2026-12-18 12:00:01,999 Worker_TP7_EP8 NPU 9 rank=7 took 99.1 ms [1-2]"
    )


def test_strip_progress_requires_rate():
    rest, hit = log_dedupe.strip_progress("Foo | 1/10 [00:00<00:01, 2.00it/s] real log")
    assert hit is True and rest == "real log"
    rest2, hit2 = log_dedupe.strip_progress("Foo | 1/10 [00:00<00:01] plain")
    assert hit2 is False and rest2.endswith("plain")
    rest3, hit3 = log_dedupe.strip_progress("Foo | 1/10 [00:00<00:01, 2it/s]")
    assert hit3 is True and rest3 == ""


def test_processor_dedupes_normalized_lines_and_tracks_summary():
    p = log_dedupe.DedupeProcessor()
    first = p.process_line("rank=0 NPU 0 took 1.5 ms")
    second = p.process_line("rank=1 NPU 1 took 9.5 ms")
    assert first == ["rank=0 NPU 0 took 1.5 ms"]
    assert second == []
    assert p.suppressed == 1
    assert p.summary_line() == (
        "[log-dedupe] suppressed 1 duplicate log line(s), filtered 0 noisy line(s)"
    )


def test_processor_always_outputs_errors_requests_blank_lines():
    p = log_dedupe.DedupeProcessor()
    assert p.process_line("ERROR boom") == ["ERROR boom"]
    assert p.process_line("ERROR boom") == ["ERROR boom"]
    assert p.process_line("") == []
    assert p.process_line("   ") == ["   "]
    req = 'req=abc "POST /v1/completions HTTP/1.1"'
    assert p.process_line(req) == [req]
    assert p.process_line(req) == [req]
    assert p.suppressed == 0
    assert p.summary_line() is None


def test_processor_filters_tqdm_and_warnings():
    p = log_dedupe.DedupeProcessor()
    assert p.process_line("Foo | 1/10 [00:00<00:01, 2.00it/s]") == []
    out = p.process_line("Foo | 1/10 [00:00<00:01, 2.00it/s] real log")
    assert out == ["real log"]
    assert p.filtered_noise == 2

    assert p.process_line("/x/y.py:1: FutureWarning: deprecated") == []
    assert p.process_line("  warnings.warn(...)") == []
    assert p.process_line("Normal line") == ["Normal line"]
    assert p.filtered_noise == 4

    assert p.process_line("Unknown vLLM environment variable detected: VLLM_IMAGE") == []
    assert p.process_line("Next normal line") == ["Next normal line"]
    assert p.filtered_noise == 5
    # \r 多段
    out2 = p.process_line("Foo | 1/10 [00:00<00:01, 2.00it/s]first\rafter")
    assert out2 == ["first", "after"]


def test_processor_lru_bound_evicts_oldest_key():
    p = log_dedupe.DedupeProcessor(max_seen=2)
    assert p.process_line("alpha 1") == ["alpha 1"]
    assert p.process_line("beta 1") == ["beta 1"]
    assert p.process_line("gamma 1") == ["gamma 1"]
    # alpha 已被淘汰 -> 再次出现
    assert p.process_line("alpha 2") == ["alpha 2"]
    # gamma 仍在 LRU 中 -> 抑制
    assert p.process_line("gamma 2") == []
    assert p.suppressed == 1
    assert len(p.seen) == 2


def test_raw_log_writes_rotates_and_handles_open_error(tmp_path):
    raw = log_dedupe.RawLog(str(tmp_path), "tag", max_bytes=5, pid=123)
    raw.write("abcdefgh")
    raw.write("x")
    raw.close()
    main_file = tmp_path / "raw-tag-123.log"
    rotated = tmp_path / "raw-tag-123.log.1"
    assert main_file.exists() and rotated.exists()
    assert rotated.read_text(encoding="utf-8") == "abcdefgh\n"
    assert main_file.read_text(encoding="utf-8") == "x\n"

    bad_dir = tmp_path / "not-dir"
    bad_dir.write_text("file", encoding="utf-8")
    err = io.StringIO()
    bad = log_dedupe.RawLog(str(bad_dir), "t", stderr=err)
    assert bad.path == "" and bad._fh is None
    assert "cannot open raw log" in err.getvalue()
    bad.write("ignored")
    bad.close()


def test_raw_log_env_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("LOG_DEDUPE_RAW_DIR", str(tmp_path))
    monkeypatch.setenv("LOG_DEDUPE_TAG", "envtag")
    raw = log_dedupe.RawLog(pid=42)
    raw.write("hello")
    raw.close()
    assert (tmp_path / "raw-envtag-42.log").read_text(encoding="utf-8") == "hello\n"
    monkeypatch.setenv("LOG_DEDUPE_RAW_DIR", "")
    disabled = log_dedupe.RawLog(pid=43)
    assert disabled.path == ""


def test_main_usage_and_supervisor_dedupes_child_output(monkeypatch, tmp_path, capsys):
    assert log_dedupe.main(["log_dedupe.py"]) == 2
    assert "usage:" in capsys.readouterr().err

    monkeypatch.setenv("LOG_DEDUPE_RAW_DIR", str(tmp_path))
    monkeypatch.setenv("LOG_DEDUPE_TAG", "child")
    code = (
        "print('rank=0 took 1.5 ms')\n"
        "print('rank=1 took 2.5 ms')\n"
        "print('ERROR boom')\n"
        "print('ERROR boom')\n"
    )
    rc = log_dedupe.main(["log_dedupe.py", "--", sys.executable, "-c", code])
    captured = capsys.readouterr()
    assert rc == 0
    lines = captured.out.splitlines()
    assert lines.count("rank=0 took 1.5 ms") == 1
    assert lines.count("rank=1 took 2.5 ms") == 0
    assert lines.count("ERROR boom") == 2
    assert lines[-1] == (
        "[log-dedupe] suppressed 1 duplicate log line(s), filtered 0 noisy line(s)"
    )
    raw_files = list(tmp_path.glob("raw-child-*.log"))
    assert len(raw_files) == 1
    assert "rank=1 took 2.5 ms" in raw_files[0].read_text(encoding="utf-8")


def test_main_propagates_child_exit_code(monkeypatch, tmp_path):
    monkeypatch.setenv("LOG_DEDUPE_RAW_DIR", str(tmp_path))
    rc = log_dedupe.main(
        ["log_dedupe.py", "--", sys.executable, "-c", "import sys; sys.exit(3)"]
    )
    assert rc == 3
