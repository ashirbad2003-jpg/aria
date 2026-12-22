#!/usr/bin/env python3
"""
Builds tests/test_commands.json.

The expected values here are computed with plain pandas expressions
written independently of the ARIA code path. That independence is the
whole point: if the ground truth were produced by the system under test,
the evaluation would be circular and would agree with itself no matter
how wrong it was.
"""
import json
import os

import pandas as pd

HERE = os.path.dirname(__file__)
DF = pd.read_csv(os.path.join(HERE, "..", "data", "employees.csv"))
YEAR = pd.to_datetime(DF["join_date"]).dt.year


def rows(mask=None) -> int:
    return int(len(DF if mask is None else DF[mask]))


CASES = [
    # --- single intent, clean ---
    {"text": "show employees in finance",
     "intents": ["filter_employees"],
     "exec": {"filter_employees.rows": rows(DF.department == "Finance")}},

    {"text": "filter employees in marketing",
     "intents": ["filter_employees"],
     "exec": {"filter_employees.rows": rows(DF.department == "Marketing")}},

    {"text": "filter employees in pune",
     "intents": ["filter_employees"],
     "exec": {"filter_employees.rows": rows(DF.location == "Pune")}},

    {"text": "show employees in finance who joined after 2020",
     "intents": ["filter_employees"],
     "exec": {"filter_employees.rows": rows((DF.department == "Finance") & (YEAR > 2020))}},

    {"text": "summarize the data",
     "intents": ["summarize_data"],
     "exec": {"summarize_data.rows": rows()}},

    {"text": "compute average salary",
     "intents": ["compute_metric"],
     "exec": {"compute_metric.value": int(DF.salary.mean())}},

    {"text": "compute average performance",
     "intents": ["compute_metric"],
     "exec": {"compute_metric.value": round(float(DF.performance_score.mean()), 2)}},

    {"text": "count employees",
     "intents": ["compute_metric"],
     "exec": {"compute_metric.value": rows()}},

    {"text": "rank top 3 employees by performance",
     "intents": ["rank_employees"],
     "exec": {"rank_employees.names":
              DF.sort_values("performance_score", ascending=False).head(3)["name"].tolist()}},

    {"text": "rank bottom 3 employees by attendance",
     "intents": ["rank_employees"],
     "exec": {"rank_employees.names":
              DF.sort_values("attendance_pct", ascending=True).head(3)["name"].tolist()}},

    {"text": "compare departments by salary",
     "intents": ["compare_groups"],
     "exec": {"compare_groups.groups": int(DF.department.nunique())}},

    {"text": "export the data",
     "intents": ["export_data"],
     "exec": {"export_data.rows_exported": rows()}},

    {"text": "generate a report",
     "intents": ["generate_report"],
     "exec": {"generate_report.rows_covered": rows()}},

    {"text": "import the records",
     "intents": ["load_data"],
     "exec": {"load_data.rows": rows()}},

    # --- multi-intent: the report/export must cover the FILTERED set ---
    {"text": "filter finance and generate report",
     "intents": ["filter_employees", "generate_report"],
     "exec": {"filter_employees.rows": rows(DF.department == "Finance"),
              "generate_report.rows_covered": rows(DF.department == "Finance")}},

    {"text": "filter sales and export it",
     "intents": ["filter_employees", "export_data"],
     "exec": {"filter_employees.rows": rows(DF.department == "Sales"),
              "export_data.rows_exported": rows(DF.department == "Sales")}},

    {"text": "filter hr and summarize",
     "intents": ["filter_employees", "summarize_data"],
     "exec": {"filter_employees.rows": rows(DF.department == "HR"),
              "summarize_data.rows": rows(DF.department == "HR")}},

    {"text": "filter operations and rank top 2",
     "intents": ["filter_employees", "rank_employees"],
     "exec": {"filter_employees.rows": rows(DF.department == "Operations"),
              "rank_employees.rows": 2}},

    {"text": "load data then filter hr then summarize",
     "intents": ["load_data", "filter_employees", "summarize_data"],
     "exec": {"filter_employees.rows": rows(DF.department == "HR"),
              "summarize_data.rows": rows(DF.department == "HR")}},

    {"text": "filter marketing and generate a report and export it",
     "intents": ["filter_employees", "generate_report", "export_data"],
     "exec": {"filter_employees.rows": rows(DF.department == "Marketing"),
              "generate_report.rows_covered": rows(DF.department == "Marketing"),
              "export_data.rows_exported": rows(DF.department == "Marketing")}},

    # --- must be refused ---
    {"text": "asdkj qmwe zzxcv", "intents": [], "exec": {}, "expect_no_parse": True},
    {"text": "hello how are you today", "intents": [], "exec": {}, "expect_no_parse": True},
    {"text": "could you possibly go through the records and figure out who might be worth promoting",
     "intents": [], "exec": {}, "expect_no_parse": True},
]


def main():
    out = []
    for c in CASES:
        out.append({
            "text": c["text"],
            "expected_intents": c["intents"],
            "expected_execution": c["exec"],
            "expect_no_parse": c.get("expect_no_parse", False),
        })
    path = os.path.join(HERE, "test_commands.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {len(out)} cases to {path}")
    print(f"dataset: {rows()} rows, {DF.department.nunique()} departments")


if __name__ == "__main__":
    main()
