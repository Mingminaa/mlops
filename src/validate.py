"""Stage 1. Refuse bad data before anything is trained (Pandera)."""
import sys

import hydra
import pandas as pd
import pandera.pandas as pa

from common import write_json


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg):
    df = pd.read_csv(cfg.data.raw, encoding="utf-8")
    # The schema is the list of rules the raw data must respect.
    schema = pa.DataFrameSchema(
        {
            cfg.data.label_column: pa.Column(
                str, pa.Check.isin(list(cfg.data.labels)), nullable=False),
            # str_matches(r"\S") means "contains at least one visible character"
            cfg.data.text_column: pa.Column(str, pa.Check.str_matches(r"\S"), nullable=False),
        },
        strict=True,      # no unexpected column is accepted
    )
    report_path = f"{cfg.paths.reports}/validation_report.json"
    try:
        schema.validate(df, lazy=True)      # lazy=True collects ALL errors
    except pa.errors.SchemaErrors as error:
        failures = error.failure_cases[["column", "check", "failure_case", "index"]]
        write_json(report_path, {"valid": False, "rows": len(df),
                                 "failures": failures.astype(str).to_dict("records")})
        print(failures.to_string(index=False))
        sys.exit(1)       # a non zero exit code makes DVC stop the pipeline
    write_json(report_path, {"valid": True, "rows": len(df), "failures": []})
    print(f"Data valid ({len(df)} rows)")


if __name__ == "__main__":
    main()
