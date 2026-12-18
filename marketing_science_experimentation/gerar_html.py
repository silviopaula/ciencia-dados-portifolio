"""Gera um HTML autônomo com os resumos e as repetições do holdout."""

import csv
import json
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "outputs" / "quick"


def read(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        fields = next(reader)
        return [fields, *[[v or None for v in row] for row in reader]]


def build():
    payload = {key: read(key) for key in ["summary", "harmonized", "sensitivity"]}
    payload["config"] = json.loads((DATA / "config.json").read_text())
    payload["dynamic"] = read("did_dinamico")
    payload["runs"] = pq.read_table(
        DATA / "replication_results.parquet",
        columns=["replication_id", "estimator", "effect", "true_effect", "lo", "hi"],
        filters=[("scenario_id", "=", "S01"), ("design_id", "=", "holdout")],
    ).to_pylist()
    template = (ROOT / "src" / "relatorio.html").read_text(encoding="utf8")
    raw = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    html = template.replace("__RESULTADOS__", raw.replace("<", r"\u003c"))
    (ROOT / "resultados.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    build()
