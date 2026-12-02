import json
from pathlib import Path

from fastapi.testclient import TestClient

from main import app
from product_catalog_kit.search import rank

QUERIES = json.loads(
    (Path(__file__).resolve().parents[1] / "eval" / "queries.json").read_text()
)


def test_top1_accuracy(capsys):
    misses = []
    lines = []
    with TestClient(app):
        client = app.state.client
        for case in QUERIES:
            hits = rank(case["query"], client, app.state.embeddings, k=1)
            top = hits[0] if hits else None
            got = top["id"] if top else None
            name = top["name"] if top else None
            failed = got != case["expected_id"]
            if failed:
                misses.append(case["query"])
            mark = "FAIL" if failed else "OK"
            lines.append(f"{mark}  {case['query']}  ->  {got}  {name}")

    report = "\n".join(lines)
    report += f"\n\ntop-1 {len(QUERIES) - len(misses)}/{len(QUERIES)}"
    report += "\nfailing queries:"
    if misses:
        report += "\n" + "\n".join(f"- {query}" for query in misses)
    else:
        report += " none"

    with capsys.disabled():
        print(report)

    assert not misses, report
