"""Answer a DeepSearchQA selection for the banso-dsh judge."""
import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path

from banso_psa.app.config import SearchConfig
from banso_psa.app.env import load_search_config
from banso_psa.app.presets import open_search_agent
from banso_psa.app.stats import run_stats
from banso_psa.core.agent import DEFAULT_MAX_STEPS
from banso_psa.core.trace import TraceSession


def read_rows(data: bytes) -> list[dict]:
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    ids = [row["id"] for row in rows]
    if any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Expected unique non-negative integer IDs")
    return rows


def save_results(path: Path, rows: list[dict]) -> None:
    # Replace the checkpoint atomically so Ctrl+C cannot leave a partial row.
    temp = path.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    temp.replace(path)


async def answer_case(case: dict, output: Path, config: SearchConfig, max_steps: int) -> dict:
    async with open_search_agent(config, max_steps) as agent:
        session = TraceSession.create(output / "traces")
        result = await agent.run(case["question"], session)

    status: str = result.status
    if status == "completed":
        status = "ok" if (result.final_answer or "").strip() else "empty_answer"
    return {
        "id": case["id"],
        "answer_type": case["answer_type"],
        "status": status,
        "raw_answer": result.final_answer,
        "session_id": session.session_id,
        "error": result.error,
        **run_stats(session.history, result),
    }


async def batch(
    input_path: Path, output: Path, config: SearchConfig, max_steps: int, *,
    resume: bool = False, concurrency: int = 1,
) -> int:
    if max_steps < 1:
        raise ValueError("--max-steps must be positive")
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("--concurrency must be a positive integer")
    data = input_path.read_bytes()
    cases = read_rows(data)
    if not cases or any(not case["question"].strip() or not case["category"]
                        or not case["answer_type"] for case in cases):
        raise ValueError("Expected a non-empty DeepSearchQA selection")
    source = json.loads((input_path.parent.parent / "source.json").read_bytes())
    manifest = {
        "benchmark": "deepsearchqa",
        "source": {"answers_sha256": source["answers_sha256"]},
        "cases_sha256": hashlib.sha256(data).hexdigest(),
        "selected_case_ids": [case["id"] for case in cases],
        "model": config.llm.model,
        "max_steps": max_steps,
        "concurrency": concurrency,
    }
    metadata = output / "manifest.json"
    snapshot = output / "cases.jsonl"
    results = output / "results.jsonl"
    if resume:
        if json.loads(metadata.read_bytes()) != manifest or snapshot.read_bytes() != data:
            raise ValueError("Cannot resume with different inputs or configuration")
        rows = read_rows(results.read_bytes())
        if not {r["id"] for r in rows}.issubset(manifest["selected_case_ids"]):
            raise ValueError("Saved results do not match the selection")
    else:
        output.mkdir(parents=True)
        metadata.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        snapshot.write_bytes(data)
        results.touch()
        rows = []

    completed = {row["id"]: row for row in rows}
    pending = (case for case in cases if case["id"] not in completed)
    started = time.monotonic()

    async def worker() -> None:
        for case in pending:
            print(f"Starting case {case['id']}", flush=True)
            row = await answer_case(case, output, config, max_steps)
            # No await between updating the shared results and replacing the checkpoint.
            completed[case["id"]] = row
            save_results(results, [completed[i] for i in manifest["selected_case_ids"] if i in completed])
            print(f"[{len(completed)}/{len(cases)}] Case {case['id']}: "
                  f"{row['status']}, {row['duration_s']:.1f}s", flush=True)

    worker_count = min(concurrency, len(cases) - len(rows))
    if worker_count <= 1:
        await worker()
    else:
        workers = [asyncio.create_task(worker()) for _ in range(worker_count)]
        try:
            await asyncio.gather(*workers)
        finally:
            for task in workers:
                task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

    answered = sum(r["status"] == "ok" for r in completed.values())
    cumulative = sum(r["duration_s"] for r in completed.values())
    print(f"{answered}/{len(cases)} answered. Results in {results}")
    print(f"Elapsed this invocation: {time.monotonic() - started:.1f}s; cumulative case time: {cumulative:.1f}s")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="DeepSearchQA derived/cases_*.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--concurrency", type=int, default=1, help="Maximum simultaneous cases (default: 1)")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        config = load_search_config()
        raise SystemExit(asyncio.run(batch(
            args.input, args.output, config, args.max_steps, resume=args.resume, concurrency=args.concurrency,
        )))
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
