import asyncio
import json
from contextlib import asynccontextmanager

import pytest

from banso_psa.app.config import LLMConfig, SearchConfig
from banso_psa.core.models import RunFinished, StepRecord, UsageStats
from evaluation import batch


@pytest.fixture
def selection(tmp_path):
    cases = tmp_path / "derived" / "cases.jsonl"
    cases.parent.mkdir()
    cases.write_text("".join(json.dumps({
        "id": i, "question": f"Q{i}", "answer_type": "Set Answer", "category": "Test",
    }) + "\n" for i in (3, 18, 9)))
    (tmp_path / "source.json").write_text('{"answers_sha256": "abc"}')
    output = tmp_path / "run"
    config = SearchConfig(LLMConfig("fake"), "search-key")
    return cases, output, config


async def test_batch_resume_and_judge_format(selection, monkeypatch):
    cases, output, config = selection
    calls = []
    outcomes = iter(["completed", "interrupted", "max_steps", "completed"])

    class FakeAgent:
        async def run(self, task, session):
            calls.append(task)
            status = next(outcomes)
            if status == "interrupted":
                raise KeyboardInterrupt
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
    with pytest.raises(KeyboardInterrupt):
        await batch.batch(cases, output, config, 5)
    assert [r["id"] for r in batch.read_rows((output / "results.jsonl").read_bytes())] == [3]
    with pytest.raises(ValueError, match="Cannot resume"):
        await batch.batch(cases, output, config, 6, resume=True)
    assert await batch.batch(cases, output, config, 5, resume=True) == 0
    assert calls == ["Q3", "Q18", "Q18", "Q9"]
    assert (output / "cases.jsonl").read_bytes() == cases.read_bytes()
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["model"] == "fake"
    assert manifest["concurrency"] == 1
    assert manifest["selected_case_ids"] == [3, 18, 9]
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


async def test_parallel_checkpoint_and_resume(selection, monkeypatch):
    cases, output, config = selection
    started = []
    active = set()
    third_started = asyncio.Event()
    release = asyncio.Event()

    class FakeAgent:
        async def run(self, task, session):
            started.append(task)
            if task == "Q18":
                # Let other workers start while both slots are occupied.
                await asyncio.sleep(0)
                return RunFinished(run_id=task, status="max_steps", duration_s=1)
            if task == "Q9":
                third_started.set()
            await release.wait()
            return RunFinished(run_id=task, status="completed", duration_s=1, final_answer=task)

    @asynccontextmanager
    async def search(config, max_steps):
        agent = FakeAgent()
        active.add(agent)
        try:
            assert len(active) <= 2
            yield agent
        finally:
            active.remove(agent)

    monkeypatch.setattr(batch, "open_search_agent", search)
    results = output / "results.jsonl"
    task = asyncio.create_task(batch.batch(cases, output, config, 5, concurrency=2))
    try:
        await asyncio.wait_for(third_started.wait(), timeout=2)
        assert len(active) == 2
        checkpoint = batch.read_rows(results.read_bytes())
        assert [(r["id"], r["status"]) for r in checkpoint] == [(18, "max_steps")]
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not active
    assert json.loads((output / "manifest.json").read_bytes())["concurrency"] == 2
    with pytest.raises(ValueError, match="Cannot resume"):
        await batch.batch(cases, output, config, 5, resume=True)
    started.clear()
    release.set()
    assert await batch.batch(cases, output, config, 5, resume=True, concurrency=2) == 0
    assert sorted(started) == ["Q3", "Q9"]
    rows = batch.read_rows(results.read_bytes())
    assert [r["id"] for r in rows] == [3, 18, 9]
    assert rows[1] == checkpoint[0]
    assert len({r["session_id"] for r in rows}) == 3
    started.clear()
    await batch.batch(cases, output, config, 5, resume=True, concurrency=2)
    assert not started


async def test_parallel_worker_error_cleans_up_other_agents(selection, monkeypatch):
    cases, output, config = selection
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def answer(case, *args):
        if case["id"] == 3:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()
        await started.wait()
        raise OSError("write failed")

    monkeypatch.setattr(batch, "answer_case", answer)
    with pytest.raises(OSError, match="write failed"):
        await asyncio.wait_for(batch.batch(cases, output, config, 5, concurrency=2), timeout=2)
    assert stopped.is_set()


async def test_batch_rejects_invalid_concurrency_and_unknown_ids(selection, monkeypatch):
    cases, output, config = selection
    with pytest.raises(ValueError, match="concurrency"):
        await batch.batch(cases, output, config, 5, concurrency=0)
    assert not output.exists()

    async def answer(case, *args):
        return {"id": case["id"], "status": "ok", "duration_s": 1}

    monkeypatch.setattr(batch, "answer_case", answer)
    await batch.batch(cases, output, config, 5)
    batch.save_results(output / "results.jsonl", [{"id": 99}])
    with pytest.raises(ValueError, match="do not match"):
        await batch.batch(cases, output, config, 5, resume=True)


def test_batch_main_translates_keyboard_interrupt(monkeypatch):
    async def interrupted(*args, **kwargs):
        assert kwargs["concurrency"] == 2
        raise KeyboardInterrupt

    monkeypatch.setattr(batch, "batch", interrupted)
    monkeypatch.setattr(batch, "load_search_config", lambda: SearchConfig(LLMConfig("fake"), "search-key"))
    monkeypatch.setattr("sys.argv", ["batch", "--input", "cases", "--output", "out", "--concurrency", "2"])
    with pytest.raises(SystemExit) as exc:
        batch.main()
    assert exc.value.code == 130
