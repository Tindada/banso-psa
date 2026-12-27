import asyncio
import json
from contextlib import asynccontextmanager

import pytest

from banso_psa.app.config import LLMConfig, SearchConfig
from banso_psa.core.models import RunFinished, StepRecord, UsageStats
from evaluation import batch


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, asyncio.CancelledError])
async def test_batch_resume_and_judge_format(tmp_path, monkeypatch, interrupt):
    cases = tmp_path / "derived" / "cases.jsonl"
    cases.parent.mkdir()
    cases.write_text("".join(json.dumps({
        "id": i, "question": f"Q{i}", "answer_type": "Set Answer", "category": "Test",
    }) + "\n" for i in (3, 9, 18)))
    (tmp_path / "source.json").write_text('{"answers_sha256": "abc"}')
    output = tmp_path / "run"
    config = SearchConfig(LLMConfig("fake"), "search-key")
    calls = []
    outcomes = iter(["completed", "interrupted", "max_steps", "completed"])

    class FakeAgent:
        async def run(self, task, session):
            calls.append(task)
            status = next(outcomes)
            if status == "interrupted":
                raise interrupt()
            usage = UsageStats(prompt_tokens=12, completion_tokens=4, cached_tokens=5, cost_usd=0.02)
            session.append(StepRecord(run_id=task, step=1, usage=usage))
            return RunFinished(
                run_id=task, status=status, duration_s=1,
                final_answer="answer" if task == "Q3" else None,
                error="step limit" if status == "max_steps" else None,
            )

    @asynccontextmanager
    async def search(config, max_steps):
        yield FakeAgent()

    monkeypatch.setattr(batch, "open_search_agent", search)
    with pytest.raises(interrupt):
        await batch.batch(cases, output, config, 5)
    assert [r["id"] for r in batch.read_rows((output / "results.jsonl").read_bytes())] == [3]
    with pytest.raises(ValueError, match="Cannot resume"):
        await batch.batch(cases, output, config, 6, resume=True)
    assert await batch.batch(cases, output, config, 5, resume=True) == 0
    assert calls == ["Q3", "Q9", "Q9", "Q18"]
    assert (output / "cases.jsonl").read_bytes() == cases.read_bytes()
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["model"] == "fake"
    assert manifest["selected_case_ids"] == [3, 9, 18]
    assert manifest["source"]["answers_sha256"] == "abc"
    rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    assert [r["status"] for r in rows] == ["ok", "max_steps", "empty_answer"]
    assert rows[0]["raw_answer"] == "answer"
    assert rows[0]["steps"] == 1 and rows[0]["duration_s"] == 1
    assert rows[0]["prompt_tokens"] == 12 and rows[0]["completion_tokens"] == 4
    assert rows[0]["cached_tokens"] == 5 and rows[0]["cost_usd"] == 0.02
    assert rows[1]["error"] == "step limit"
    assert all(r["answer_type"] == "Set Answer" for r in rows)
    assert len({r["session_id"] for r in rows}) == len(rows)
    assert all((output / "traces" / r["session_id"]).is_dir() for r in rows)


def test_batch_main_translates_keyboard_interrupt(monkeypatch):
    async def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(batch, "batch", interrupted)
    monkeypatch.setattr(batch, "load_search_config", lambda: SearchConfig(LLMConfig("fake"), "search-key"))
    monkeypatch.setattr("sys.argv", ["batch", "--input", "cases", "--output", "out"])
    with pytest.raises(SystemExit) as exc:
        batch.main()
    assert exc.value.code == 130
