"""trace_top / compare_eval / npu-irq-affinity 单元测试。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from scripts import trace_top
from scripts.quality import compare_eval

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_npu_irq():
    path = REPO_ROOT / "scripts" / "npu-irq-affinity.py"
    spec = importlib.util.spec_from_file_location("npu_irq_affinity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_trace_top_csv_summarize_and_helpers(tmp_path, capsys, monkeypatch):
    csv_path = tmp_path / "op_statistic.csv"
    csv_path.write_text(
        "OP Type,Total Time(us),Count\n"
        "MatMul,1500,3\n"
        "HcomAllReduce,500,1\n",
        encoding="utf-8",
    )
    assert trace_top.find_csvs(str(tmp_path)) == [str(csv_path)]
    rank = tmp_path / "run_ascend_pt"
    rank.mkdir()
    assert trace_top.newest_rank(str(tmp_path)) == str(rank)
    assert trace_top.pick(["OP Type", "Total Time(us)"], trace_top.NAME_COLUMNS) == "OP Type"
    assert trace_top.pick(["unknown"], trace_top.NAME_COLUMNS) is None

    rc = trace_top.summarize(str(csv_path), top=2)
    out = capsys.readouterr().out
    assert rc == 0
    assert "MatMul" in out and "总耗时 2.0 ms" in out
    assert "collective comm" in out and "HcomAllReduce" in out

    bad = tmp_path / "bad.csv"
    bad.write_text("Col1,Col2\na,b\n", encoding="utf-8")
    assert trace_top.summarize(str(bad), top=2) == 1
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    assert trace_top.summarize(str(empty), top=2) == 1

    # msprof export 成功/失败
    prof = rank / "PROF_1"
    prof.mkdir()
    monkeypatch.setattr(
        trace_top.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    exported = trace_top.export_rank(str(rank))
    assert exported == str(prof / "mindstudio_profiler_output")
    monkeypatch.setattr(
        trace_top.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=1, stdout="out", stderr="err"),
    )
    assert trace_top.export_rank(str(rank)) is None
    empty_rank = tmp_path / "no_prof_ascend_pt"
    empty_rank.mkdir()
    assert trace_top.export_rank(str(empty_rank)) is None


def test_trace_top_main_errors_and_ok(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["trace_top.py", str(tmp_path / "missing")])
    assert trace_top.main() == 1

    rank = tmp_path / "r_ascend_pt"
    (rank / "out").mkdir(parents=True)
    (rank / "out" / "op_statistic_x.csv").write_text(
        "OP Type,Total Time(us),Count\nA,10,1\n", encoding="utf-8"
    )
    monkeypatch.setattr("sys.argv", ["trace_top.py", str(tmp_path)])
    assert trace_top.main() == 0
    assert "A" in capsys.readouterr().out


def test_compare_eval_loaders_and_main(tmp_path, monkeypatch, capsys):
    def write_run(root: Path, content: str, score: float):
        (root / "predictions" / "qwen4").mkdir(parents=True)
        (root / "reports" / "qwen4").mkdir(parents=True)
        rows = [
            {"index": 0, "messages": [{"role": "user", "content": "q"}], "model_output": {"choices": [{"message": {"content": content}}]}},
            {"index": 1, "messages": [{"role": "user", "content": "q2"}], "model_output": {"choices": [{"text": "t"}]}},
        ]
        (root / "predictions" / "qwen4" / "gsm8k.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        (root / "reports" / "qwen4" / "gsm8k.json").write_text(
            json.dumps({"metrics": [{"name": "acc", "score": score}]}), encoding="utf-8"
        )

    a = tmp_path / "a"
    b = tmp_path / "b"
    write_run(a, "same", 0.5)
    write_run(b, "same", 0.6)
    preds_a = compare_eval.load_predictions(a)
    preds_b = compare_eval.load_predictions(b)
    assert compare_eval.content_of(preds_a["gsm8k"]["0"]) == "same"
    assert "q" in compare_eval.prompt_of(preds_a["gsm8k"]["0"])
    scores_a = compare_eval.load_scores(a)
    scores_b = compare_eval.load_scores(b)
    assert scores_a["gsm8k"]["acc"] == 0.5
    assert scores_b["gsm8k"]["acc"] == 0.6

    monkeypatch.setattr("sys.argv", ["compare_eval.py", str(a), str(b)])
    assert compare_eval.main() == 0
    out = capsys.readouterr().out
    assert "TOTAL" in out and "100.00%" in out

    c = tmp_path / "c"
    write_run(c, "diff", 0.1)
    monkeypatch.setattr("sys.argv", ["compare_eval.py", str(a), str(c)])
    assert compare_eval.main() == 1
    capsys.readouterr()

    monkeypatch.setattr("sys.argv", ["compare_eval.py", str(a), str(tmp_path / "none")])
    assert compare_eval.main() == 2


def test_npu_irq_parsers_build_pools_irqs_and_write(tmp_path):
    irq = _load_npu_irq()
    lscpu = "CPU NODE\n0 0\n1 0\n2 1\n3 1\nbad line\n"
    cpu_to_node, node_to_cpus = irq.parse_lscpu_output(lscpu)
    assert cpu_to_node == {0: 0, 1: 0, 2: 1, 3: 1}
    assert node_to_cpus == {0: [0, 1], 1: [2, 3]}
    try:
        irq.parse_lscpu_output("CPU NODE\n")
        raise AssertionError
    except RuntimeError:
        pass

    topo = "NPU0   CPU 0-1\nNPU1   CPU 2-3\nNPU2   CPU 0-3\n"
    affinity = irq.parse_topo_output(topo)
    assert affinity == {0: [0, 1], 1: [2, 3], 2: [0, 1, 2, 3]}
    try:
        irq.parse_topo_output("nothing")
        raise AssertionError
    except RuntimeError:
        pass

    # NPU0 只在 NUMA0 -> 自动扩展到下一个 NUMA1 的 CPU [0,1,2,3]
    pools = irq.build_pools_from_affinity(cpu_to_node, node_to_cpus, {0: [0, 1]})
    assert pools == {0: [0, 1, 2, 3]}
    # 两个 NPU 共享同一池 -> 平分
    pools2 = irq.build_pools_from_affinity(
        cpu_to_node, node_to_cpus, {0: [0, 1, 2, 3], 1: [0, 1, 2, 3]}
    )
    assert pools2 == {0: [0, 1], 1: [2, 3]}

    proc = tmp_path / "interrupts"
    proc.write_text("10: 1 sq_send_trigger_irq\n11: 2 cq_update_irq\n12: 3 sq_send_trigger_irq\n", encoding="utf-8")
    assert irq.sq_irqs(str(proc)) == {"10", "12"}

    target = tmp_path / "affinity"
    irq.write_affinity("10", 2, str(target))
    assert target.read_text(encoding="utf-8") == "2\n"
