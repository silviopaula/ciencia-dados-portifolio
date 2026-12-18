import os
import argparse
import json
import time
from pathlib import Path


def main():
    for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
        os.environ[key] = "1"
    os.environ.setdefault("MPLCONFIGDIR", os.path.abspath(".mpl"))
    import pandas as pd
    from src.simulation import replication

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.json"))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    c = json.loads(args.config.read_text(encoding="utf-8-sig"))
    out = Path("outputs") / args.config.stem
    out.mkdir(exist_ok=True, parents=True)
    path = out / "replication_results.parquet"
    if not args.report_only:
        from src.export import export

        start = time.perf_counter()
        rows = []
        for r in range(c["reps"]):
            rows.extend(replication(c, r, lambda *a: export(out, *a)))
            if (r + 1) % 5 == 0 or r + 1 == c["reps"]:
                pd.DataFrame(rows).to_parquet(path, index=False)
                print(r + 1, round(time.perf_counter() - start, 2), flush=True)
        (out / "config.json").write_text(
            json.dumps(dict(c, seconds=time.perf_counter() - start), indent=2)
        )
    from src.metrics import report

    report(pd.read_parquet(path), out)


if __name__ == "__main__":
    main()
