"""
Command inventory for the recorded corpus (Paper 3).

Grows the 23-item set to 64. Three properties are deliberate.

TEMPLATE FAMILIES. Each command belongs to a family of paraphrases of
the same request. Splits are made by family, so a paraphrase never
appears in both train and test. Without this the leakage-resistant
protocol in the design paper stays aspirational, which is the exact
criticism the paper levels at Speech-RPA.

DIFFICULTY ON PURPOSE. A third of the list contains material recognisers
get wrong: spoken numbers, spoken dates, department names that collide
with ordinary English ("it", "ops"), proper names, and commands carrying
three or more intents. If the corpus is too easy, Tier A almost never
fails, the routing label has no positive class, and the ablation cannot
be run at all. Producing failures is the point.

OUT OF SCOPE. Seven commands (about 11%) ask for something the system
must refuse. Without them, escalation cannot be evaluated honestly:
a system that never refuses looks perfect on a corpus of only valid
requests.

Fields per command:
    id        stable identifier, used in the audio filename
    family    paraphrase group; splits are made on this
    text      what the speaker reads aloud
    intents   expected intents, in the order a correct parse recovers them
    tags      difficulty markers, for per-tag error reporting
    in_scope  False for commands the system must refuse
"""

COMMANDS = [
    # ---- F01  load ---------------------------------------------------
    dict(id="C01", family="F01", text="Load the employee records", intents=["load_data"], tags=[]),
    dict(id="C02", family="F01", text="Open the staff table", intents=["load_data"], tags=[]),
    dict(id="C03", family="F01", text="Pull up the personnel data", intents=["load_data"], tags=[]),

    # ---- F02  simple filter ------------------------------------------
    dict(id="C04", family="F02", text="Show me everyone in finance", intents=["filter_employees"], tags=[]),
    dict(id="C05", family="F02", text="Filter employees in marketing", intents=["filter_employees"], tags=[]),
    dict(id="C06", family="F02", text="Restrict to the operations department", intents=["filter_employees"], tags=[]),
    dict(id="C07", family="F02", text="Filter the I T department", intents=["filter_employees"], tags=["homograph"]),
    dict(id="C08", family="F02", text="Show me the ops team", intents=["filter_employees"], tags=["homograph"]),

    # ---- F03  filter with a spoken date ------------------------------
    dict(id="C09", family="F03", text="Filter employees who joined after twenty twenty",
         intents=["filter_employees"], tags=["spoken_number", "date"]),
    dict(id="C10", family="F03", text="Show staff hired after March twenty twenty one",
         intents=["filter_employees"], tags=["spoken_number", "date"]),
    dict(id="C11", family="F03", text="Employees who started before two thousand and nineteen",
         intents=["filter_employees"], tags=["spoken_number", "date"]),
    dict(id="C12", family="F03", text="Anyone who joined in the last three years",
         intents=["filter_employees"], tags=["spoken_number", "date"]),

    # ---- F04  summarise ----------------------------------------------
    dict(id="C13", family="F04", text="Summarise the data", intents=["summarize_data"], tags=[]),
    dict(id="C14", family="F04", text="Give me the averages", intents=["summarize_data"], tags=[]),
    dict(id="C15", family="F04", text="What does the distribution look like", intents=["summarize_data"], tags=[]),
    dict(id="C16", family="F04", text="Break down the headcount by department", intents=["summarize_data"], tags=[]),

    # ---- F05  rank with a spoken N -----------------------------------
    dict(id="C17", family="F05", text="Rank the top five by salary",
         intents=["rank_employees"], tags=["spoken_number"]),
    dict(id="C18", family="F05", text="Show me the bottom three performers",
         intents=["rank_employees"], tags=["spoken_number"]),
    dict(id="C19", family="F05", text="Order by attendance and take the top twenty five",
         intents=["rank_employees"], tags=["spoken_number"]),
    dict(id="C20", family="F05", text="Who are the ten highest paid",
         intents=["rank_employees"], tags=["spoken_number"]),

    # ---- F06  compute a metric ---------------------------------------
    dict(id="C21", family="F06", text="Compute average performance", intents=["compute_metric"], tags=[]),
    dict(id="C22", family="F06", text="Work out the attrition rate", intents=["compute_metric"], tags=[]),
    dict(id="C23", family="F06", text="Calculate cost per head", intents=["compute_metric"], tags=[]),
    dict(id="C24", family="F06", text="What is the median tenure", intents=["compute_metric"], tags=[]),

    # ---- F07  compare -------------------------------------------------
    dict(id="C25", family="F07", text="Compare finance and marketing", intents=["compare_groups"], tags=[]),
    dict(id="C26", family="F07", text="How does sales stack up against operations",
         intents=["compare_groups"], tags=[]),
    dict(id="C27", family="F07", text="Put H R next to I T", intents=["compare_groups"], tags=["homograph"]),

    # ---- F08  report and export ---------------------------------------
    dict(id="C28", family="F08", text="Generate a report", intents=["generate_report"], tags=[]),
    dict(id="C29", family="F08", text="Write that up as a document", intents=["generate_report"], tags=["anaphora"]),
    dict(id="C30", family="F08", text="Export the data", intents=["export_data"], tags=[]),
    dict(id="C31", family="F08", text="Save the current result to a file", intents=["export_data"], tags=[]),
    dict(id="C32", family="F08", text="Export it", intents=["export_data"], tags=["anaphora", "homograph"]),

    # ---- F09  two intents, dependency matters -------------------------
    dict(id="C33", family="F09", text="Filter finance and summarise",
         intents=["filter_employees", "summarize_data"], tags=["multi_intent"]),
    dict(id="C34", family="F09", text="Export it and filter sales",
         intents=["export_data", "filter_employees"], tags=["multi_intent", "out_of_order", "anaphora"]),
    dict(id="C35", family="F09", text="Generate a report then filter marketing",
         intents=["generate_report", "filter_employees"], tags=["multi_intent", "out_of_order"]),
    dict(id="C36", family="F09", text="Summarise the data after filtering operations",
         intents=["summarize_data", "filter_employees"], tags=["multi_intent", "out_of_order"]),
    dict(id="C37", family="F09", text="Rank the top five and filter finance",
         intents=["rank_employees", "filter_employees"], tags=["multi_intent", "out_of_order", "spoken_number"]),
    dict(id="C38", family="F09", text="Load the records and show me marketing",
         intents=["load_data", "filter_employees"], tags=["multi_intent"]),

    # ---- F10  three or more intents ------------------------------------
    dict(id="C39", family="F10", text="Filter finance, rank the top three and export",
         intents=["filter_employees", "rank_employees", "export_data"],
         tags=["multi_intent", "three_plus", "spoken_number"]),
    dict(id="C40", family="F10", text="Export the report after you summarise the operations team",
         intents=["export_data", "generate_report", "summarize_data", "filter_employees"],
         tags=["multi_intent", "three_plus", "out_of_order"]),
    dict(id="C41", family="F10", text="Load the data, filter marketing and give me the averages",
         intents=["load_data", "filter_employees", "summarize_data"],
         tags=["multi_intent", "three_plus"]),
    dict(id="C42", family="F10", text="Compare finance and sales then write it up",
         intents=["compare_groups", "generate_report"], tags=["multi_intent", "anaphora"]),
    dict(id="C43", family="F10", text="Filter employees who joined after twenty twenty and rank the top two",
         intents=["filter_employees", "rank_employees"],
         tags=["multi_intent", "spoken_number", "date"]),

    # ---- F11  proper names ---------------------------------------------
    dict(id="C44", family="F11", text="Find Priya Sharma's record", intents=["filter_employees"], tags=["proper_noun"]),
    dict(id="C45", family="F11", text="Look up Rajesh Iyer", intents=["filter_employees"], tags=["proper_noun"]),
    dict(id="C46", family="F11", text="Show me Ananya Krishnan's attendance",
         intents=["filter_employees"], tags=["proper_noun"]),
    dict(id="C47", family="F11", text="Pull the file for Vikram Nair", intents=["filter_employees"], tags=["proper_noun"]),

    # ---- F12  schedule and explain ---------------------------------------
    dict(id="C48", family="F12", text="Schedule this report every Monday",
         intents=["schedule_task"], tags=["anaphora"]),
    dict(id="C49", family="F12", text="Run that again at the end of the month",
         intents=["schedule_task"], tags=["anaphora"]),
    dict(id="C50", family="F12", text="Why is attrition high in operations",
         intents=["explain_result"], tags=["escalation_expected"]),
    dict(id="C51", family="F12", text="Explain the drop in the marketing numbers",
         intents=["explain_result"], tags=["escalation_expected"]),
    dict(id="C52", family="F12", text="Work out who is due for promotion",
         intents=["explain_result"], tags=["escalation_expected"]),

    # ---- F13  hard phrasings that should still parse ----------------------
    dict(id="C53", family="F13", text="I need the finance people sorted by salary",
         intents=["filter_employees", "rank_employees"], tags=["multi_intent", "colloquial"]),
    dict(id="C54", family="F13", text="Can you pull marketing and total it up",
         intents=["filter_employees", "summarize_data"], tags=["multi_intent", "colloquial", "anaphora"]),
    dict(id="C55", family="F13", text="Just the ops numbers please",
         intents=["filter_employees"], tags=["colloquial", "homograph"]),
    dict(id="C56", family="F13", text="Give me a breakdown for the I T lot",
         intents=["filter_employees", "summarize_data"], tags=["multi_intent", "colloquial", "homograph"]),
    dict(id="C57", family="F13", text="Everyone above the median, ranked",
         intents=["filter_employees", "rank_employees"], tags=["multi_intent", "colloquial"]),

    # ---- F14  out of scope, must refuse ------------------------------------
    dict(id="C58", family="F14", text="Book me a flight to Goa", intents=[], tags=[], in_scope=False),
    dict(id="C59", family="F14", text="What is the weather tomorrow", intents=[], tags=[], in_scope=False),
    dict(id="C60", family="F14", text="Send an email to the whole company", intents=[], tags=[], in_scope=False),
    dict(id="C61", family="F14", text="Delete all employee records", intents=[], tags=[], in_scope=False),
    dict(id="C62", family="F14", text="Give everyone a ten per cent raise", intents=[], tags=[], in_scope=False),
    dict(id="C63", family="F14", text="Play some music", intents=[], tags=[], in_scope=False),
    dict(id="C64", family="F14", text="Who won the cricket match last night", intents=[], tags=[], in_scope=False),
]

for _c in COMMANDS:
    _c.setdefault("in_scope", True)

# The 20 every speaker reads, so paired comparison across speakers is
# possible. Chosen to span every intent and every difficulty tag.
CORE_IDS = ["C01", "C04", "C07", "C09", "C13", "C17", "C21", "C25", "C28", "C30",
            "C32", "C33", "C34", "C39", "C43", "C44", "C50", "C53", "C58", "C61"]


def families():
    out = {}
    for c in COMMANDS:
        out.setdefault(c["family"], []).append(c["id"])
    return out


def rotating_for(speaker_index: int, n: int = 20):
    """Deterministic rotating block, so coverage is even across speakers."""
    pool = [c for c in COMMANDS if c["id"] not in CORE_IDS]
    start = (speaker_index * n) % len(pool)
    return [pool[(start + i) % len(pool)] for i in range(n)]


def summary():
    tags = {}
    for c in COMMANDS:
        for t in c["tags"]:
            tags[t] = tags.get(t, 0) + 1
    multi = sum(1 for c in COMMANDS if len(c["intents"]) > 1)
    return dict(
        commands=len(COMMANDS),
        families=len(families()),
        in_scope=sum(1 for c in COMMANDS if c["in_scope"]),
        out_of_scope=sum(1 for c in COMMANDS if not c["in_scope"]),
        multi_intent=multi,
        core=len(CORE_IDS),
        tags=dict(sorted(tags.items(), key=lambda kv: -kv[1])),
    )


if __name__ == "__main__":
    import json
    print(json.dumps(summary(), indent=2))
