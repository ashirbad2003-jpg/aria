"""
Intent handlers — the role-based executor.

Each handler takes the shared Context and the entity dict from
nlp_engine.parse(), mutates the context, and returns a dict describing
what it did. The dict matters: it is the machine-checkable record of
what actually happened, which is what the execution-outcome objective
(contribution 2) is scored against. A handler that only returned a
sentence would be scoreable on text alone, which is the thing the paper
argues against.
"""

import os
import pandas as pd

from .executor import Context, ExecutionError


def _scope(ctx: Context) -> pd.DataFrame:
    return ctx.df_working if ctx.df_working is not None else ctx.df_full


def load_data(ctx: Context, entities: dict) -> dict:
    ctx.df_working = ctx.df_full.copy()
    return {"action": "load_data", "rows": int(len(ctx.df_working))}


def filter_employees(ctx: Context, entities: dict) -> dict:
    # A new filter command reads as "these employees", not "narrow the
    # previous result further", so it starts from the full table.
    df = ctx.df_full.copy()
    applied = {}

    if "department" in entities:
        df = df[df["department"].str.lower() == entities["department"].lower()]
        applied["department"] = entities["department"]
    if "location" in entities:
        df = df[df["location"].str.lower() == entities["location"].lower()]
        applied["location"] = entities["location"]
    if "join_after" in entities:
        df = df[pd.to_datetime(df["join_date"]).dt.year > entities["join_after"]]
        applied["join_after"] = entities["join_after"]
    if "join_before" in entities:
        df = df[pd.to_datetime(df["join_date"]).dt.year < entities["join_before"]]
        applied["join_before"] = entities["join_before"]
    if "min_score" in entities:
        df = df[df["performance_score"] >= entities["min_score"]]
        applied["min_score"] = entities["min_score"]
    if "min_salary" in entities:
        df = df[df["salary"] >= entities["min_salary"]]
        applied["min_salary"] = entities["min_salary"]

    ctx.df_working = df.reset_index(drop=True)
    return {"action": "filter_employees", "rows": int(len(df)), "filters": applied}


def summarize_data(ctx: Context, entities: dict) -> dict:
    df = _scope(ctx)
    summary = {
        "headcount": int(len(df)),
        "avg_performance": round(float(df["performance_score"].mean()), 2) if len(df) else None,
        "avg_salary": int(df["salary"].mean()) if len(df) else None,
        "by_department": df["department"].value_counts().to_dict(),
    }
    ctx.last_summary = summary
    return {"action": "summarize_data", "rows": int(len(df)), "summary": summary}


def compare_groups(ctx: Context, entities: dict) -> dict:
    df = _scope(ctx)
    field = entities.get("metric_field", "performance")
    col = {"salary": "salary", "attendance": "attendance_pct",
           "leaves": "leaves_taken"}.get(field, "performance_score")
    grouped = df.groupby("department")[col].mean().round(2).to_dict()
    ctx.last_summary = {"comparison": grouped, "field": col}
    return {"action": "compare_groups", "groups": len(grouped), "field": col,
            "values": grouped}


def rank_employees(ctx: Context, entities: dict) -> dict:
    df = _scope(ctx)
    top_n = entities.get("top_n", 5)
    field = entities.get("metric_field", "performance")
    col = {"salary": "salary", "attendance": "attendance_pct",
           "leaves": "leaves_taken"}.get(field, "performance_score")
    ascending = entities.get("rank_ascending", False)
    ranked = df.sort_values(col, ascending=ascending).head(top_n)
    ctx.last_rank = ranked.reset_index(drop=True)
    return {"action": "rank_employees", "rows": int(len(ranked)), "field": col,
            "names": ranked["name"].tolist()}


def compute_metric(ctx: Context, entities: dict) -> dict:
    df = _scope(ctx)
    field = entities.get("metric_field", "performance")
    if field == "headcount":
        value = int(len(df))
    elif field == "salary":
        value = int(df["salary"].mean()) if len(df) else None
    elif field == "attendance":
        value = round(float(df["attendance_pct"].mean()), 2) if len(df) else None
    elif field == "leaves":
        value = round(float(df["leaves_taken"].mean()), 2) if len(df) else None
    else:
        value = round(float(df["performance_score"].mean()), 2) if len(df) else None
    ctx.last_metric = {"field": field, "value": value}
    return {"action": "compute_metric", "field": field, "value": value,
            "rows": int(len(df))}


def generate_report(ctx: Context, entities: dict) -> dict:
    df = _scope(ctx)
    lines = [f"ARIA report — {len(df)} employee record(s) in scope"]
    if ctx.last_summary:
        lines.append(f"summary: {ctx.last_summary}")
    if ctx.last_rank is not None:
        lines.append(f"top: {ctx.last_rank[['name', 'performance_score']].to_dict('records')}")
    if ctx.last_metric:
        lines.append(f"metric: {ctx.last_metric}")
    ctx.last_report = "\n".join(lines)
    # rows_covered is the number that makes a wrong execution visible:
    # a report built before its filter covers the whole table.
    return {"action": "generate_report", "rows_covered": int(len(df))}


def export_data(ctx: Context, entities: dict) -> dict:
    df = _scope(ctx)
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data", "exports")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.abspath(os.path.join(out_dir, "export.csv"))
    df.to_csv(path, index=False)
    ctx.last_export_path = path
    return {"action": "export_data", "rows_exported": int(len(df)), "path": path}


def schedule_task(ctx: Context, entities: dict) -> dict:
    return {"action": "schedule_task", "scheduled": True,
            "detail": "stub — not wired to a real scheduler"}


def explain_result(ctx: Context, entities: dict) -> dict:
    have = any(x is not None for x in
                (ctx.last_report, ctx.last_summary, ctx.last_metric, ctx.last_rank))
    if not have:
        raise ExecutionError("no prior result in context to explain")
    return {"action": "explain_result", "explained": True}


HANDLERS = {
    "load_data": load_data,
    "filter_employees": filter_employees,
    "summarize_data": summarize_data,
    "compare_groups": compare_groups,
    "rank_employees": rank_employees,
    "compute_metric": compute_metric,
    "generate_report": generate_report,
    "export_data": export_data,
    "schedule_task": schedule_task,
    "explain_result": explain_result,
}
