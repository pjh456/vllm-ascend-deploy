"""scripts/bench.py 单元测试（注入 fake session，无网络/无真实等待）。"""
from __future__ import annotations

import json

from scripts import bench


class _Resp:
    def __init__(self, *, data=None, lines=None, error=None):
        self._data = data or {}
        self._lines = lines or []
        self._error = error

    def raise_for_status(self):
        if self._error is not None:
            raise self._error

    def json(self):
        return self._data

    def iter_lines(self):
        for line in self._lines:
            yield line

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _Session:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, json=None, timeout=None, stream=False):
        self.calls.append((url, json, timeout, stream))
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def test_count_tokens_and_build_prompt_with_fake_session():
    sess = _Session([_Resp(data={"count": 5})])
    assert bench.count_tokens("http://x", "m", "hello world", 1.0, session=sess) == 5
    assert sess.calls[0][0] == "http://x/tokenize"

    # 失败回退到 4 chars/token
    sess_bad = _Session([ValueError("bad")])
    assert bench.count_tokens("http://x", "m", "abcdefgh", 1.0, session=sess_bad) == 2

    # build_prompt 根据 tokenize 返回增长到目标附近
    class _GrowingSession:
        def __init__(self):
            self.prompts = []

        def post(self, url, json=None, timeout=None, stream=False):
            text = json["prompt"]
            self.prompts.append(text)
            return _Resp(data={"count": max(1, len(text) // 4)})

    grow = _GrowingSession()
    prompt = bench.build_prompt("http://x", "m", 40, 1.0, session=grow)
    assert len(prompt) <= 40 * 4
    assert len(grow.prompts) >= 1


def test_one_request_parses_stream_usage_ttft_and_fallbacks():
    lines = [
        b'data: {"choices":[{"text":"he"}]}',
        b'data: {"choices":[{"text":"llo"}]}',
        b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2}}',
        b"data: [DONE]",
    ]
    sess = _Session([_Resp(lines=lines)])
    result = bench.one_request("http://x", "m", "p", 2, 1.0, session=sess)
    assert result["prompt_tokens"] == 5
    assert result["output_tokens"] == 2
    assert result["chunks"] == 2
    assert result["ttft_ms"] >= 0
    assert result["tpot_ms"] >= 0
    assert sess.calls[0][0] == "http://x/v1/completions"
    assert sess.calls[0][1]["stream_options"] == {"include_usage": True}
    assert sess.calls[0][3] is True

    # 没有 usage 时回退为 chunks 数
    lines2 = [b'data: {"choices":[{"text":"a"}]}', b"data: [DONE]"]
    res2 = bench.one_request("http://x", "m", "p", 2, 1.0, session=_Session([_Resp(lines=lines2)]))
    assert res2["output_tokens"] == 1
    assert res2["prompt_tokens"] == 0

    # 没有输出 token -> RuntimeError
    try:
        bench.one_request(
            "http://x",
            "m",
            "p",
            2,
            1.0,
            session=_Session([_Resp(lines=[b"data: [DONE]"])]),
        )
        raise AssertionError("expected RuntimeError")
    except RuntimeError as exc:
        assert "no tokens streamed" in str(exc)


def test_pct_and_main_json_out(tmp_path, monkeypatch, capsys):
    assert bench.pct([], 0.5) != bench.pct([], 0.5)  # nan
    assert bench.pct([1.0, 2.0, 3.0, 4.0], 0.5) == 2.0
    assert bench.pct([1.0, 2.0, 3.0, 4.0], 0.9) == 3.0

    class _MainSession:
        def __init__(self):
            self.counter = 0

        def post(self, url, json=None, timeout=None, stream=False):
            if url.endswith("/tokenize"):
                return _Resp(data={"count": 4})
            self.counter += 1
            lines = [
                b'data: {"choices":[{"text":"hi"}]}',
                b'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2}}',
                b"data: [DONE]",
            ]
            return _Resp(lines=lines)

    monkeypatch.setattr(bench, "SESSION", _MainSession())
    out_file = tmp_path / "bench.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "bench.py",
            "--url",
            "http://x",
            "--model",
            "m",
            "--input-len",
            "4",
            "--num-prompts",
            "1",
            "--output-len",
            "2",
            "--concurrency",
            "1",
            "--json-out",
            str(out_file),
        ],
    )
    rc = bench.main()
    assert rc == 0
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["requests"] == 1
    assert data["prompt_tokens"] == 4
    assert data["output_tokens_per_request"] == 2
    assert data["errors"] == []
    assert json.loads(capsys.readouterr().out)["requests"] == 1
