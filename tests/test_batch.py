import json

import pytest

from agent_core.config import AgentConfig
from agent_core.models import RunSummary
from evaluation import batch


async def test_batch_resume_and_judge_format(tmp_path, monkeypatch):
    cases = tmp_path / "derived" / "cases.jsonl"
    cases.parent.mkdir()
    cases.write_text("".join(json.dumps({
        "id": i, "question": f"Q{i}", "answer_type": "Set Answer", "category": "Test",
    }) + "\n" for i in (3, 9, 18)))
    (tmp_path / "source.json").write_text('{"answers_sha256": "abc"}')
    output = tmp_path / "run"
    config = AgentConfig("fake")
    calls = []
    outcomes = iter(["completed", "interrupted", "max_steps", "completed"])

    async def search(task, config, max_steps, *, runs_dir):
        calls.append(task)
        return RunSummary(
            run_id=task, task=task, model=config.model, status=next(outcomes),
            final_answer="answer" if task == "Q3" else None,
            total_prompt_tokens=12, run_dir=str(runs_dir / task),
        )

    monkeypatch.setattr(batch, "run_search", search)
    assert await batch.batch(cases, output, config, 5) == 130
    with pytest.raises(ValueError, match="Cannot resume"):
        await batch.batch(cases, output, config, 6, resume=True)
    assert await batch.batch(cases, output, config, 5, resume=True) == 0
    assert calls == ["Q3", "Q9", "Q9", "Q18"]
    assert (output / "cases.jsonl").read_bytes() == cases.read_bytes()
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["selected_case_ids"] == [3, 9, 18]
    assert manifest["source"]["answers_sha256"] == "abc"
    rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    assert [r["status"] for r in rows] == ["ok", "max_steps", "empty_answer"]
    assert rows[0]["raw_answer"] == "answer"
    assert rows[0]["total_prompt_tokens"] == 12
    assert rows[0]["run_dir"] == str(output / "traces" / "Q3")
