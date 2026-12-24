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
ICON = dict(zip(OUTCOMES, ["✅", "📄", "🚫", "❌", "⚠️"]))


@st.cache_resource
def open_store(path: str) -> Store:
    return Store(path)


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
st.title("LLM eval dashboard")
if not sets:
    st.info("No runs yet. Try `python -m evals run configs/local.yaml`, then reload.")
    st.stop()



def set_name(ts: str) -> str:
    qs = store.questions(ts)
    docs = ", ".join(sorted({q.source for q in qs if q.source}))
    return f"{docs or 'questions'}, {len(qs)} questions ({ts[:6]})"


left, right = st.columns(2)
ts = left.selectbox("Test set", sets, format_func=set_name)
judge = right.selectbox("Judge", [*store.judges(), None], format_func=lambda j: j or "none")
questions = store.questions(ts)
board = leaderboard(store, ts, judge)
runs = {r["run_id"]: r for r in store.runs(ts)}
dupes = {n for n in (b["name"] for b in board) if sum(b["name"] == n for b in board) > 1}
label = {b["run_id"]: b["name"] + (f" ({b['run_id'].split('-')[-2][:4]})" if b["name"] in dupes else "") for b in board}
detail = {b["run_id"]: run_detail(store, runs[b["run_id"]]) for b in board}
if demo:
    st.caption("Showing the results that ship with the project.")

tab_board, tab_cost, tab_q, tab_judge = st.tabs(["Leaderboard", "Score vs cost", "Questions", "Judge check"])

with tab_board:
    best = board[0]
    if partial := [label[b["run_id"]] for b in board if b["answered"] < b["questions"]]:
        st.warning(f"Not finished, so ranked last: {', '.join(partial)}. Run the same command again to fill the gaps.")
    if len(board) > 1:
        second = board[1]
        wins, losses, p = paired_p(passes(store, runs[best["run_id"]]), passes(store, runs[second["run_id"]]))
        verdict = ("They are tied." if wins == losses else "That gap is bigger than chance would explain." if p < 0.05 else
                   "That gap could still be chance, so treat them as close.")
        st.markdown(f"**{label[best['run_id']]}** is first with {pct(best['pass_rate'])} of questions passed. Against "
                    f"{label[second['run_id']]} it wins {wins} questions and loses {losses} (p = {p:.2f}). {verdict}")
    st.caption("A pass means the right facts and the right page cited, or a refusal when the documents have no answer. "
               "Lines show the 95% range: with a small test set, overlapping lines are not a clear win.")
    order = [label[b["run_id"]] for b in board][::-1]
    fig = go.Figure(go.Scatter(
        x=[b["pass_rate"] for b in board], y=[label[b["run_id"]] for b in board], mode="markers+text",
        marker=dict(size=12, color=SERIES[0], line=dict(width=2, color=SURFACE)),
        text=[pct(b["pass_rate"]) for b in board], textposition="top center",
        error_x=dict(type="data", symmetric=False, thickness=2, width=0, color=SERIES[0],
                     array=[b["ci"][1] - (b["pass_rate"] or 0) for b in board],
                     arrayminus=[(b["pass_rate"] or 0) - b["ci"][0] for b in board]),
        customdata=[[b["passed"], b["answered"], *b["ci"]] for b in board],
        hovertemplate="%{y}<br>%{customdata[0]} of %{customdata[1]} passed"
                      "<br>95% range %{customdata[2]:.0%} to %{customdata[3]:.0%}<extra></extra>"))
    show(fig, 100 + 52 * len(board), xaxis=dict(range=[-0.03, 1.03], tickformat=".0%"),
         yaxis=dict(categoryorder="array", categoryarray=order, range=[-0.5, len(board) - 0.3]))

    st.subheader("Why answers pass or fail")
    fig = go.Figure()
    for o in OUTCOMES:
        n = [sum(outcome(s) == o for *_, s in detail[b["run_id"]]) for b in board]
        fig.add_bar(name=o, y=[label[b["run_id"]] for b in board], x=n, orientation="h", width=0.45,
                    marker=dict(color=COLOR[o], line=dict(width=2, color=SURFACE)),
                    hovertemplate="%{y}<br>" + o + ": %{x}<extra></extra>")
    show(fig, 130 + 44 * len(board), barmode="stack", legend_traceorder="normal", xaxis=dict(title="questions"),
         yaxis=dict(showgrid=False, categoryorder="array", categoryarray=order))

    st.subheader("All metrics")
    cols = {"pass_rate": "Passed", "facts": "Right facts", "citation": "Right page cited", "retrieval": "Page found by search",
            "refused_right": "Refused when it should", "wrongly_refused": "Refused when it should not",
            "lost_answer": "Blocked by citation check"}
    if judge:
        cols |= {"judge_correct": "Judge: correct", "judge_faithful": "Judge: faithful", "judged": "Answers judged"}
    cols |= {"answered": "Answered", "cost_per_1k": "$ per 1,000", "latency_s": "Median seconds", "errors": "Failed calls"}
    shares = [k for k in cols if k not in ("judged", "answered", "cost_per_1k", "latency_s", "errors")]
    df = pd.DataFrame([{"Config": label[b["run_id"]], "Model": b["model"], "Top-k": b["top_k"],
                        **{v: 100 * b[k] if k in shares and b[k] is not None else b[k] for k, v in cols.items()}}
                       for b in board])
    share = {cols[k]: st.column_config.NumberColumn(format="%.0f%%") for k in shares}
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={**share, "$ per 1,000": st.column_config.NumberColumn(format="$%.2f"),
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
        fig = go.Figure()
        for name, group, color in (("Best trade-off", front, SERIES[0]),
                                   ("Beaten by another", [b for b in pts if b not in front], MUTED)):
            fig.add_scatter(name=name, x=[b[key] for b in group], y=[b["pass_rate"] for b in group], mode="markers+text" if group is front else "markers",
                            text=[label[b["run_id"]] for b in group], textposition="top center", cliponaxis=False,
                            marker=dict(size=13, color=color, line=dict(width=2, color=SURFACE)),
                            hovertemplate="%{text}<br>%{y:.0%} passed<br>%{x:.2f} " + title.split(" (")[0] + "<extra></extra>")
        top = max((b[key] for b in pts), default=1) or 1
        show(fig, 440, xaxis=dict(title=title, range=[-0.05 * top, top * 1.15]),
             yaxis=dict(title="questions passed", tickformat=".0%", range=[0, 1.08]))
        st.caption("Top left is best. Grey configs are beaten by another one that is at least as good and at least as "
                   + ("cheap." if axis == "Cost" else "fast.")
                   + " Hover for names; the Leaderboard tab has every number in a table.")

with tab_q:
    by_run = {rid: {q.id: (o, s) for q, o, s in rows} for rid, rows in detail.items()}
    st.markdown("  ·  ".join(f"{ICON[o]} {o}" for o in OUTCOMES) + "  ·  blank: no answer")
    grid = pd.DataFrame([{"Question": q.question, "Passed by": sum(q.id in d and d[q.id][1].passed for d in by_run.values()),
                          **{label[rid]: ICON[outcome(d[q.id][1])] if q.id in d else "" for rid, d in by_run.items()}}
                         for q in questions])
    st.dataframe(grid, hide_index=True, width="stretch", height=320,
                 column_config={"Passed by": st.column_config.NumberColumn(help="How many configs passed. Low means a hard question.")})
    q = st.selectbox("Look inside a question", questions, format_func=lambda q: f"{q.id}: {q.question}")
    st.markdown(f"**Expected:** {q.expected_answer}" + (f"  \n**Page:** {q.source}, p. {q.page}" if q.answerable else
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
                st.caption("What the model wrote before the citation check:")
                st.text(o.raw)
            v = store.judgements(rid, judge).get(q.id) if judge else None
            if v:
                st.caption(f"Judge: {'correct' if v['correct'] else 'not correct'}, "
                           f"{'faithful' if v['faithful'] else 'not faithful'}. {v['reason']}")
            for i, c in enumerate(o.contexts, 1):
                hit = " ← expected page" if (c.source, c.page) == (q.source, q.page) else ""
                st.caption(f"Source {i}: {c.source}, p. {c.page}{hit}")
                st.text(c.text[:300] + ("…" if len(c.text) > 300 else ""))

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
