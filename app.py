"""Dashboard: which config wins, by how much, and why. Run with `streamlit run app.py`.

Reads data/evals.sqlite (your runs), or results/demo.sqlite when there are none, as on the public demo.
"""
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from evals.env import load_env
from evals.labels import SAMPLE, TARGET, Label, agreement, answer_sha, load_checks, load_labels, sample_items, save_label
from evals.metrics import OUTCOMES, outcome, paired_p
from evals.report import leaderboard, passes, run_detail, test_sets
from evals.store import DEFAULT_DB, DEMO_DB, Store

load_env()
st.set_page_config(page_title="LLM eval dashboard", page_icon="📊", layout="wide")

DARK = st.context.theme.type == "dark"
SERIES = (["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"] if DARK else
          ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"])
SURFACE, GRID, MUTED = ("#191918", "#30343d", "#9c9c9c") if DARK else ("#ffffff", "#e6e6e6", "#666666")
COLOR = dict(zip(OUTCOMES, SERIES))
REPO = "https://github.com/shace-tariq/llm-eval-dashboard"
TESTED_APP = "https://github.com/shace-tariq/PageCite"
ICON = dict(zip(OUTCOMES, ["✅", "📄", "🚫", "❌", "⚠️"]))


@st.cache_resource
def open_store(path: str) -> Store:
    return Store(path)


def parts(run: dict) -> tuple[str, str]:
    """A setup in plain words: its model, then what it was given."""
    c = run["config"]
    model = c.get("model", "").split("/")[-1].removesuffix("-Instruct") or run["name"]
    extra = []
    if k := c.get("top_k"):
        extra.append(f"{k} passage" + "s" * (k != 1))
    if c.get("prompt", "default") != "default":
        extra.append(f"{c['prompt']} prompt")
    if c.get("rerank") is False:
        extra.append("no reranker")
    if c.get("effort"):
        extra.append(f"{c['effort']} effort")
    return model, ", ".join(extra)


def pct(x):
    return "–" if x is None else f"{x:.0%}"


def show(fig, height: int, **layout):
    fig.update_layout(height=height, margin=dict(l=10, r=20, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), **layout)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, fixedrange=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, fixedrange=True)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


demo = not DEFAULT_DB.exists()
store = open_store(str(DEMO_DB if demo else DEFAULT_DB))
sets = test_sets(store)
st.html("<style>.stMainBlockContainer{max-width:1120px;padding-top:3.5rem}"
        ".st-key-cards>*{flex:1 1 140px!important;min-width:140px;width:auto!important}</style>")
st.title("LLM eval dashboard")
st.markdown("Which AI setup answers questions about your documents best? Every setup here gets the same questions, "
            "and each answer is graded on its facts and on the page it cites.")
if not sets:
    st.info("No runs yet. Try `python -m evals run configs/local.yaml`, then reload.")
    st.stop()


def set_name(ts: str) -> str:
    qs = store.questions(ts)
    docs = ", ".join(sorted({q.source for q in qs if q.source}))
    return f"{docs or 'questions'}, {len(qs)} questions ({ts[:6]})"


links, options = st.columns([3, 1], vertical_alignment="center")
links.markdown(f"[Source code]({REPO})  ·  [The document chat app being tested]({TESTED_APP})")
with options.popover("Options", width="stretch"):
    ts = st.selectbox("Test set", sets, format_func=set_name)
    judge = st.selectbox("Judge", [*store.judges(), None], format_func=lambda j: j or "none",
                         help="The model that gives a second opinion on each answer.")
questions = store.questions(ts)
board = leaderboard(store, ts, judge)
runs = {r["run_id"]: r for r in store.runs(ts)}
split = {b["run_id"]: parts(runs[b["run_id"]]) for b in board}
same = {n for n in split.values() if list(split.values()).count(n) > 1}
split = {rid: (m, f"{x} ({rid.split('-')[-2][:4]})".strip() if (m, x) in same else x) for rid, (m, x) in split.items()}
label = {rid: ", ".join(filter(None, p)) for rid, p in split.items()}
tick = {rid: f"<b>{m}</b><br>{x}" if x else f"<b>{m}</b>" for rid, (m, x) in split.items()}  # two lines, to fit a phone
detail = {b["run_id"]: run_detail(store, runs[b["run_id"]]) for b in board}
best = board[0]
kinds = [outcome(s) for rows in detail.values() for *_, s in rows]
blocked = kinds.count(OUTCOMES[2])

with st.container(key="cards", horizontal=True):  # two by two on a phone, four across on a desktop
    for name, value, note in [
            ("Best setup", pct(best["pass_rate"]), label[best["run_id"]]),
            ("Weakest setup", pct(board[-1]["pass_rate"]), label[board[-1]["run_id"]]),
            ("Answers graded", f"{len(kinds)}", f"{len(board)} setups, {len(questions)} questions"),
            ("Lost to a bad citation", f"{blocked}", "right facts, but blocked by the app")]:
        with st.container(border=True, height="stretch", gap=None):
            st.metric(name, value)
            st.caption(note)

tab_board, tab_cost, tab_q, tab_judge = st.tabs(["Leaderboard", "Speed and cost", "Questions", "Judge check"])

with tab_board:
    if partial := [label[b["run_id"]] for b in board if b["answered"] < b["questions"]]:
        st.warning(f"Not finished, so ranked last: {', '.join(partial)}. Run the same command again to fill the gaps.")
    versus = {b["run_id"]: paired_p(passes(store, runs[best["run_id"]]), passes(store, runs[b["run_id"]])) for b in board[1:]}
    st.subheader("Share of questions passed")
    if len(board) > 1:
        second = board[1]
        wins, losses, p = versus[second["run_id"]]
        verdict = ("they are tied" if wins == losses else "that gap is bigger than chance would explain" if p < 0.05 else
                   "that gap could still be chance, so treat them as close")
        st.markdown(f"**{label[best['run_id']]}** ranks first with {pct(best['pass_rate'])}. Next is "
                    f"**{label[second['run_id']]}**. Head to head, the first wins {wins} questions and loses {losses}, so {verdict}.")
    order = [tick[b["run_id"]] for b in board][::-1]
    behind = {rid for rid, (w, l, p) in versus.items() if w > l and p < 0.05}
    fig = go.Figure()
    for name, group, color in (("Best, or too close to call", [b for b in board if b["run_id"] not in behind], SERIES[0]),
                               ("Clearly behind the best", [b for b in board if b["run_id"] in behind], MUTED)):
        if group:
            fig.add_scatter(
                name=name, x=[b["pass_rate"] for b in group], y=[tick[b["run_id"]] for b in group], mode="markers+text",
                marker=dict(size=13, color=color, line=dict(width=2, color=SURFACE)),
                text=[f"<b>{pct(b['pass_rate'])}</b>" for b in group], textposition="top center",
                error_x=dict(type="data", symmetric=False, thickness=2, width=0, color=color,
                             array=[b["ci"][1] - (b["pass_rate"] or 0) for b in group],
                             arrayminus=[(b["pass_rate"] or 0) - b["ci"][0] for b in group]),
                customdata=[[b["passed"], b["answered"], *b["ci"], label[b["run_id"]]] for b in group],
                hovertemplate="%{customdata[4]}<br>%{customdata[0]} of %{customdata[1]} passed"
                              "<br>95% range %{customdata[2]:.0%} to %{customdata[3]:.0%}<extra></extra>")
    show(fig, 110 + 54 * len(board), xaxis=dict(range=[-0.03, 1.03], tickformat=".0%"),
         yaxis=dict(categoryorder="array", categoryarray=order, range=[-0.5, len(board) - 0.3]))
    st.caption("A setup is a model, how many passages of the document it is given, and any change to its prompt. "
               "A pass needs the right facts and the right page, or a refusal when the documents have no answer. "
               "Each line is the 95% range: the shorter it is, the surer the score.")

    st.subheader("Why answers pass or fail")
    fig = go.Figure()
    for o in OUTCOMES:
        n = [sum(outcome(s) == o for *_, s in detail[b["run_id"]]) for b in board]
        fig.add_bar(name=o, y=[tick[b["run_id"]] for b in board], x=n, orientation="h", width=0.5,
                    marker=dict(color=COLOR[o], line=dict(width=2, color=SURFACE)),
                    customdata=[label[b["run_id"]] for b in board],
                    hovertemplate="%{customdata}<br>" + o + ": %{x}<extra></extra>")
    show(fig, 170 + 44 * len(board), barmode="stack", legend_traceorder="normal", xaxis=dict(title="questions"),
         yaxis=dict(showgrid=False, categoryorder="array", categoryarray=order))

    cols = {"pass_rate": "Passed", "facts": "Right facts", "citation": "Right page cited", "retrieval": "Page found by search",
            "refused_right": "Refused when it should", "wrongly_refused": "Refused when it should not",
            "lost_answer": "Blocked by citation check"}
    if judge:
        cols |= {"judge_correct": "Judge: correct", "judge_faithful": "Judge: faithful", "judged": "Answers judged"}
    cols |= {"answered": "Answered", "cost_per_1k": "$ per 1,000", "latency_s": "Median seconds", "errors": "Failed calls"}
    shares = [k for k in cols if k not in ("judged", "answered", "cost_per_1k", "latency_s", "errors")]
    df = pd.DataFrame([{"Setup": label[b["run_id"]],
                        **{v: 100 * b[k] if k in shares and b[k] is not None else b[k] for k, v in cols.items()},
                        "Config name": b["name"]} for b in board])
    share = {cols[k]: st.column_config.NumberColumn(format="%.0f%%") for k in shares}
    with st.expander("Every metric in a table"):
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={**share, "Passed": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
                                    "$ per 1,000": st.column_config.NumberColumn(format="$%.2f"),
                                    "Median seconds": st.column_config.NumberColumn(format="%.1f")})
        if judge:
            st.caption("The judge reads only real answers. Refusals are scored in code, so its columns cover fewer questions.")

with tab_cost:
    paid = any(b["cost_per_1k"] for b in board)
    axis = st.radio("Compare score with", ["Cost", "Speed"], index=0 if paid else 1, horizontal=True)
    if axis == "Cost" and not paid:
        st.info("Every run here used a free model, so there is no cost to plot. Speed is the trade-off to look at.")
    else:
        key, title = ("cost_per_1k", "US dollars per 1,000 questions") if axis == "Cost" else \
                     ("latency_s", "median seconds per answer (model time only)")
        pts = [b for b in board if b[key] is not None and b["pass_rate"] is not None]
        # On the frontier: nothing else is at least as good and also cheaper (or faster).
        front = [b for b in pts if not any((o["pass_rate"], -o[key]) != (b["pass_rate"], -b[key]) and
                                           o["pass_rate"] >= b["pass_rate"] and o[key] <= b[key] for o in pts)]
        front.sort(key=lambda b: b[key])
        fig = go.Figure()
        for name, group, color in (("Best trade-off", front, SERIES[0]),
                                   ("Beaten by another", [b for b in pts if b not in front], MUTED)):
            fig.add_scatter(name=name, x=[b[key] for b in group], y=[b["pass_rate"] for b in group], mode="markers+text" if group is front else "markers",
                            text=[tick[b["run_id"]] for b in group], cliponaxis=False,
                            textposition=[("top center", "bottom center")[i % 2] for i in range(len(group))],  # so neighbours do not overlap
                            hovertext=[label[b["run_id"]] for b in group],
                            marker=dict(size=13, color=color, line=dict(width=2, color=SURFACE)),
                            hovertemplate="%{hovertext}<br>%{y:.0%} passed<br>%{x:.2f} " + title.split(" (")[0] + "<extra></extra>")
        top = max((b[key] for b in pts), default=1) or 1
        show(fig, 440, xaxis=dict(title=title, range=[-0.05 * top, top * 1.15]),
             yaxis=dict(title="questions passed", tickformat=".0%", range=[0, 1.08]))
        st.caption("Top left is best. Grey setups are beaten by another one that is at least as good and at least as "
                   + ("cheap." if axis == "Cost" else "fast.")
                   + " Point at a dot for its name; the Leaderboard tab has every number in a table.")

with tab_q:
    by_run = {rid: {q.id: (o, s) for q, o, s in rows} for rid, rows in detail.items()}
    st.subheader("Look inside a question")
    q = st.selectbox("Question", questions, format_func=lambda q: f"{q.id}: {q.question}", label_visibility="collapsed")
    with st.container(border=True):
        st.markdown(f"**Right answer:** {q.expected_answer}" + (f"  \n**Found in:** {q.source}, page {q.page}" if q.answerable else
                                                                "  \nThe documents do not contain this, so a refusal is right."))
    for b in board:
        rid = b["run_id"]
        if q.id not in by_run[rid]:
            err = store.outputs(rid).get(q.id)
            st.caption(f"{label[rid]}: {'failed: ' + err.error if err and err.error else 'not run'}")
            continue
        o, s = by_run[rid][q.id]
        with st.expander(f"{ICON[outcome(s)]} {label[rid]}: {outcome(s)}"):
            st.text(o.answer)
            if o.raw and o.raw != o.answer:
                st.caption("What the model wrote before the app blocked it:")
                st.text(o.raw)
            v = store.judgements(rid, judge).get(q.id) if judge else None
            if v:
                st.caption(f"Judge: {'correct' if v['correct'] else 'not correct'}, "
                           f"{'faithful' if v['faithful'] else 'not faithful'}. {v['reason']}")
            for i, c in enumerate(o.contexts, 1):
                hit = " ← expected page" if (c.source, c.page) == (q.source, q.page) else ""
                st.caption(f"Source {i}: {c.source}, p. {c.page}{hit}")
                st.text(c.text[:300] + ("…" if len(c.text) > 300 else ""))

    st.subheader("All questions at a glance")
    st.caption("  ·  ".join(f"{ICON[o]} {o}" for o in OUTCOMES) + "  ·  blank: no answer")
    grid = pd.DataFrame([{"Passed by": sum(q.id in d and d[q.id][1].passed for d in by_run.values()), "Question": q.question,
                          **{label[rid]: ICON[outcome(d[q.id][1])] if q.id in d else "" for rid, d in by_run.items()}}
                         for q in questions])
    st.dataframe(grid, hide_index=True, width="stretch", height=430, column_config={
        "Passed by": st.column_config.NumberColumn(format=f"%d of {len(board)}", width="small",
                                                   help="How many setups passed. Low means a hard question."),
        "Question": st.column_config.TextColumn(width="medium")})

with tab_judge:
    st.markdown(f"A judge is a model too, so it has to be tested before its scores mean anything. The bar is {TARGET:.0%} "
                f"right on both verdicts: first on answers with planted errors, then against a person on {SAMPLE} real answers.")
    labels = load_labels()
    compared = [{"judge": j, "labeler": "planted errors", **r} for j, r in load_checks().items()]
    compared += [r for lab in sorted({x.labeler for x in labels}) for j in store.judges()
                 if (r := agreement(store, j, lab))["n"]]
    table = [{"Judge": r["judge"], "Compared with": r["labeler"], "Answers": r["n"],
              **{f"{k.title()}: agreement": 100 * r[k]["agreement"] for k in ("correct", "faithful")},
              **{f"{k.title()}: kappa": r[k]["kappa"] for k in ("correct", "faithful")},
              "Above the bar": "✓ yes" if r["trusted"] else "✗ no"}
             for r in compared]
    if table:
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch", column_config={
            f"{k}: agreement": st.column_config.NumberColumn(format="%.0f%%") for k in ("Correct", "Faithful")} | {
            f"{k}: kappa": st.column_config.NumberColumn(format="%.2f") for k in ("Correct", "Faithful")})
        st.caption("Kappa is agreement beyond luck: 0 is no better than chance, 1 is perfect.")
        for r in load_checks().values():
            with st.expander(f"What it got wrong ({len(r['misses'])} verdicts)"):
                st.dataframe(pd.DataFrame([{"Answer": m["answer"], "What is planted": m["why"], "Verdict": m["verdict"],
                                            "Truth": m["truth"], "Judge": m["judge"]} for m in r["misses"]]),
                             hide_index=True, width="stretch")
        if not labels:
            st.info("Not yet compared with a person's labels, so treat its scores as provisional.")
    else:
        st.info("No judge has been compared with labels yet.")
    if who := os.getenv("EVALS_LABELLER"):
        mine = {(x.run_id, x.question_id, x.answer_sha) for x in labels if x.labeler == who}
        items = [(rid, qid, store.outputs(rid)[qid]) for rid, qid in sample_items(store)]
        todo = [i for i in items if (i[0], i[1], answer_sha(i[2])) not in mine]
        st.subheader("Label answers yourself")
        st.progress((len(items) - len(todo)) / max(len(items), 1), f"{len(items) - len(todo)} of {len(items)} done as {who}")
        if todo:
            rid, qid, o = todo[0]
            tq = next(x for x in store.questions(next(r for r in store.runs() if r["run_id"] == rid)["test_set"]) if x.id == qid)
            st.markdown(f"**Question:** {tq.question}  \n**Expected:** {tq.expected_answer}")
            st.text("Answer: " + o.answer)
            with st.expander("Sources the model saw", expanded=True):
                for c in o.contexts:
                    st.caption(f"{c.source}, p. {c.page}")
                    st.text(c.text)
            with st.form(f"label-{rid}-{qid}", clear_on_submit=True):
                ok = st.radio("Is it correct? Every expected fact is there and nothing contradicts it.", ["Yes", "No"], index=None, horizontal=True)
                faithful = st.radio("Is it faithful? Every claim is in the sources.", ["Yes", "No"], index=None, horizontal=True)
                note = st.text_input("Note (optional)")
                if st.form_submit_button("Save"):
                    if ok and faithful:
                        save_label(Label(run_id=rid, question_id=qid, answer_sha=answer_sha(o), labeler=who,
                                         correct=ok == "Yes", faithful=faithful == "Yes", note=note))
                        st.rerun()
                    st.warning("Answer both questions first.")
        else:
            st.success("All done. Run `python -m evals agreement` or see the table above.")
