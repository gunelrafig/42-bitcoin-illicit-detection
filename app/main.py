"""Executive-facing transaction analysis workspace backed by real checkpoints."""

import argparse
import html
from pathlib import Path

import gradio as gr
from gradio.themes.utils.fonts import Font

CSS = Path(__file__).with_name("theme.css").read_text(encoding="utf-8")
QUEUE_HEADERS = ["Case ID", "Recorded at", "Transaction", "Model", "Score", "Decision", "Review status"]


def _escape(value):
    return html.escape(str(value), quote=True)


def _status(runs):
    ready = bool(runs)
    return (
        f'<div class="connection-status {"ready" if ready else "waiting"}"><span class="status-dot"></span>'
        f'{"Models connected" if ready else "Models not connected"}'
        f'<span class="status-count">{len(runs)} trained runs</span></div>'
    )


def _stats(stats, runs):
    return '<section class="summary-strip" aria-label="Workspace summary">' + ''.join(
        f'<div class="summary-item"><span class="summary-label">{label}</span><strong>{int(value)}</strong>'
        f'<span class="summary-note">{note}</span></div>'
        for label, value, note in (
            ("Recorded cases", stats.get("receipts", 0), "All recorded analysis attempts"),
            ("Flagged cases", stats.get("flagged", 0), "At least one model raised a flag"),
            ("Reviewed cases", stats.get("reviewed", 0), "Marked by an analyst"),
            ("Available model runs", len(runs), "Saved checkpoints, ready to compare"),
        )
    ) + '</section>'


def _empty_score(title):
    return (
        '<section class="model-readout empty-readout">'
        f'<div class="readout-kicker">{_escape(title)}</div>'
        '<div class="score-placeholder">—<span>model score</span></div>'
        '<h3>Ready for analysis</h3><p>Look up a transaction to see the model decision and review threshold.</p>'
        '<div class="empty-baseline"></div></section>'
    )


def _score_card(result, title):
    if result is None:
        return _empty_score(title)
    score, threshold = float(result["score"]), float(result["threshold"])
    flagged = score >= threshold
    return (
        f'<section class="model-readout {"flagged" if flagged else "below"}">'
        f'<div class="readout-top"><span class="readout-kicker">{_escape(title)}</span>'
        f'<span class="model-tag">{_escape(result["model"]).upper()}</span></div>'
        f'<div class="score-value">{score:.3f}<span>model score</span></div>'
        f'<div class="decision-label"><span class="decision-dot"></span>{"Flagged for review" if flagged else "Below review threshold"}</div>'
        '<div class="score-track" aria-hidden="true">'
        f'<div class="score-fill" style="width:{max(0,min(score,1))*100:.2f}%"></div>'
        f'<div class="threshold-tick" style="left:{max(0,min(threshold,1))*100:.2f}%"></div></div>'
        f'<div class="threshold-caption"><span>Review threshold</span><strong>{threshold:.3f}</strong></div>'
        '<div class="score-foot">'
        f'<span>{int(result["feature_count"])} input features</span>'
        f'<span>{float(result["elapsed_ms"]):.1f} ms · {"cached" if result.get("cached") else "inference"}</span>'
        '</div></section>'
    )


def _graph_frame(graph_html):
    if not graph_html:
        return (
            '<div class="graph-empty"><div class="empty-network" aria-hidden="true">'
            '<span></span><span></span><span></span><span></span></div>'
            '<strong>Follow the connections</strong><p>The selected transaction and its neighbours will appear here.</p></div>'
        )
    return ('<iframe title="Selected transaction neighbourhood" class="graph-frame" '
            'sandbox="allow-scripts" referrerpolicy="no-referrer" '
            f'srcdoc="{_escape(graph_html)}"></iframe>')


def _events(events):
    return '<ol class="event-list">' + ''.join(
        f'<li><span class="event-number">{i:02d}</span><span>{_escape(event)}</span></li>'
        for i, event in enumerate(events, 1)
    ) + '</ol>'


def _run_order(run):
    return (run.get("features") != "local", run.get("seed") != 42,
            {"rf": 0, "sage": 0, "gcn": 1, "gat": 2, "mlp": 1, "lr": 2}.get(run.get("model"), 9),
            run.get("edge_mode", "real") != "real", run["id"])


def _default_model_pair(runs):
    features = sorted([r for r in runs if r.get("model") in {"rf", "mlp", "lr"}], key=_run_order)
    graphs = sorted([r for r in runs if r.get("model") in {"sage", "gcn", "gat"}
                     and r.get("edge_mode", "real") == "real"], key=_run_order)
    for feature in features:
        match = next((r for r in graphs if r.get("features") == feature.get("features")
                      and r.get("seed") == feature.get("seed")), None)
        if match:
            return feature["id"], match["id"]
    first = features[0]["id"] if features else (runs[0]["id"] if runs else None)
    second = next((r["id"] for r in graphs if r["id"] != first), None)
    return first, second


def _replacement_partner(runs, first_id, fallback):
    first = next((r for r in runs if r["id"] == first_id), None)
    if first:
        opposite = {"sage", "gcn", "gat"} if first.get("model") in {"rf", "lr", "mlp"} else {"rf", "lr", "mlp"}
        matching = sorted([r for r in runs if r["id"] != first_id and r.get("model") in opposite
                           and r.get("features") == first.get("features") and r.get("seed") == first.get("seed")
                           and (r.get("model") in {"rf", "lr", "mlp"} or r.get("edge_mode", "real") == "real")], key=_run_order)
        if matching:
            return matching[0]["id"]
    return fallback if fallback != first_id else None


def _case_choices(rows):
    seen = set()
    choices = []
    for row in rows:
        if row[0] not in seen:
            seen.add(row[0])
            choices.append((f"{row[0]} · {row[2]}", row[0]))
    return choices


def build_app(service=None):
    """Build the application with an injectable inference/review service."""
    if service is None:
        from app.service import DemoService
        service = DemoService()
    startup_error = ""
    try:
        runs = service.list_runs()
    except (OSError, ValueError, RuntimeError) as error:
        runs, startup_error = [], str(error)
    samples = []
    if runs:
        try:
            samples = service.list_samples("any", limit=30)
        except (OSError, ValueError, RuntimeError) as error:
            startup_error = str(error)
    choices = [(r["label"], r["id"]) for r in runs]
    first, second = _default_model_pair(runs)
    queue_rows = service.review_queue()
    stats = service.queue_stats()

    def queue_state():
        rows = service.review_queue()
        cases = _case_choices(rows)
        return rows, gr.update(choices=cases, value=cases[0][1] if cases else None), _stats(service.queue_stats(), service.list_runs())

    def refresh(category, chosen_first, chosen_second):
        try:
            current = service.list_runs()
            ids = {r["id"] for r in current}
            updated = [(r["label"], r["id"]) for r in current]
            new_first, new_second = _default_model_pair(current)
            left = chosen_first if chosen_first in ids else new_first
            right = chosen_second if chosen_second in ids else _replacement_partner(current, left, new_second)
            examples = service.list_samples(category, limit=30) if current else []
            rows, cases, summary = queue_state()
            message = "Enter an ID or choose a suggested transaction." if examples else "Connect trained checkpoints and the Elliptic CSVs to enable analysis."
            return (_status(current), gr.update(choices=updated,value=left,interactive=bool(current)),
                    gr.update(choices=updated,value=right,interactive=bool(current)),
                    gr.update(choices=examples,value=examples[0] if examples else None),
                    gr.update(interactive=bool(current and examples)), message, rows, cases, summary)
        except (OSError, ValueError, RuntimeError) as error:
            raise gr.Error(str(error)) from error

    def choose_samples(category):
        try:
            values = service.list_samples(category, limit=30)
            return gr.update(choices=values,value=values[0] if values else None)
        except (OSError, ValueError, RuntimeError) as error:
            raise gr.Error(str(error)) from error

    def evaluate(tx_id, first_run, second_run):
        if not tx_id or not str(tx_id).strip():
            raise gr.Error("Enter a transaction ID before starting analysis.")
        selected = list(dict.fromkeys(r for r in (first_run, second_run) if r))
        if not selected:
            raise gr.Error("Connect and select a trained model first.")
        try:
            record = service.analyze(str(tx_id).strip(), selected)
            results = {r["run"]: r for r in record["results"]}
            left = results.get(first_run) or record["results"][0]
            right = results.get(second_run)
            receipt_html = ('<div class="receipt-line"><span class="receipt-check">Analysis recorded</span>'
                            f'<strong>{_escape(record["receipt_id"])}</strong><span>Transaction {_escape(record["tx_id"])}</span></div>')
            rows, cases, summary = queue_state()
            primary_title = "Feature-only model" if left["model"].lower() in {"rf", "lr", "mlp"} else "Graph model"
            return (_score_card(left,primary_title),_score_card(right,"Comparison model"),
                    _graph_frame(record.get("graph_html","")),_events(record.get("events",[])),receipt_html,
                    rows,str(record["tx_id"]),"Dataset label hidden",gr.update(interactive=True),cases,summary)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            raise gr.Error(str(error)) from error

    def reveal(scored_tx_id):
        if not scored_tx_id:
            raise gr.Error("Analyze a transaction before revealing the dataset label.")
        try:
            return service.reveal(scored_tx_id)
        except (OSError, ValueError, RuntimeError) as error:
            raise gr.Error(str(error)) from error

    def review(receipt_id):
        if not receipt_id:
            raise gr.Error("Choose a case to mark as reviewed.")
        try:
            service.mark_reviewed(receipt_id)
            rows, cases, summary = queue_state()
            return rows,cases,summary,f"Case {receipt_id} marked as reviewed."
        except (OSError, ValueError, RuntimeError) as error:
            raise gr.Error(str(error)) from error

    with gr.Blocks(title="Transaction Intelligence · Team 42") as demo:
        scored_id = gr.State("")
        gr.HTML('<header class="app-header"><div class="app-identity"><div class="brand-mark">42</div>'
                '<div><span class="brand-eyebrow">TEAM 42 / ANALYST WORKSPACE</span><h1>Transaction Intelligence</h1></div></div>'
                '<div class="header-context"><span class="context-dot"></span>Historical analysis<span class="workspace-tag">RESEARCH</span></div></header>')
        with gr.Row(elem_id="workspace-toolbar"):
            status = gr.HTML(_status(runs),scale=8)
            refresh_button = gr.Button("Refresh workspace",variant="secondary",size="sm",scale=2,elem_id="refresh-workspace")
        summary = gr.HTML(_stats(stats,runs),elem_id="workspace-summary")
        with gr.Tabs(elem_id="workspace-tabs"):
            with gr.Tab("Analyze transaction",id="analyze"):
                gr.HTML('<div class="section-heading"><div><span class="eyebrow">TRANSACTION LOOKUP</span><h2>One transaction. Two perspectives.</h2>'
                        '<p>Compare its own indicators with the information in its connections.</p></div><span class="section-step">01 / ANALYZE</span></div>')
                with gr.Row(equal_height=False,elem_id="analysis-layout"):
                    with gr.Column(scale=4,min_width=285,elem_id="lookup-panel"):
                        gr.HTML('<div class="panel-heading"><span class="panel-number">01</span><h3>Find a transaction</h3></div>')
                        tx_id = gr.Dropdown(choices=samples,value=samples[0] if samples else None,allow_custom_value=True,
                                            label="Transaction ID",info="Type an existing ID or select a suggested example.",elem_id="transaction-id")
                        input_note = gr.Markdown(startup_error or ("Enter an ID or choose a suggested transaction." if samples else
                            "**Connect your models to begin.** Trained checkpoints and the Elliptic CSVs are required. No scores are generated without them."),elem_classes=["input-note"])
                        evaluate_button = gr.Button("Analyze transaction →",variant="primary",interactive=bool(runs and samples),elem_id="evaluate-button")
                        gr.HTML('<div class="lookup-method"><span class="method-dot"></span><span>Uses existing transaction features<br>and graph connections.</span></div>')
                        with gr.Accordion("Model comparison",open=False,elem_id="model-settings"):
                            run_a = gr.Dropdown(choices=choices,value=first,label="Primary model / run",interactive=bool(runs))
                            run_b = gr.Dropdown(choices=choices,value=second,label="Comparison / run (optional)",interactive=bool(runs))
                            gr.Markdown("Compare matching feature sets and seeds for a fair interpretation.",elem_classes=["small-note"])
                        with gr.Accordion("Example selection",open=False):
                            category = gr.Dropdown(choices=[("Source order · any label","any"),("Licit examples","licit"),("Illicit examples","illicit"),("Unknown label","unknown")],
                                                   value="any",label="Example filter")
                            gr.Markdown("Filters use dataset labels. The default source-order list is not selected by model score.",elem_classes=["small-note"])
                    with gr.Column(scale=8,min_width=340,elem_id="results-panel"):
                        with gr.Row(elem_id="results-heading"):
                            gr.HTML('<div class="panel-heading"><span class="panel-number">02</span><h3>Model assessment</h3></div>',scale=8)
                            gr.HTML('<span class="human-review-tag">Human review required</span>',scale=3)
                        receipt = gr.HTML('<div class="receipt-empty">Your analysis will appear here</div>')
                        with gr.Row(equal_height=True,elem_id="score-comparison"):
                            card_a = gr.HTML(_empty_score("Primary model"),elem_classes=["score-column"])
                            card_b = gr.HTML(_empty_score("Comparison model"),elem_classes=["score-column"])
                        gr.Markdown("A model score supports prioritization. It is not proof of illicit activity.",elem_classes=["score-disclaimer"])
                        with gr.Accordion("Check against the dataset label",open=False,elem_id="label-check"):
                            gr.Markdown("Reveal the known label after analysis. Unknown labels cannot verify correctness.",elem_classes=["small-note"])
                            with gr.Row():
                                reveal_button = gr.Button("Reveal dataset label",interactive=False,size="sm")
                                ground_truth = gr.Textbox(value="Dataset label hidden",label="Ground truth",interactive=False,container=False)
                with gr.Row(elem_id="network-section"):
                    with gr.Column():
                        gr.HTML('<div class="section-heading compact"><div><span class="eyebrow">CONTEXT & TRACE</span><h2>See the surrounding activity</h2></div><span class="section-step">03 / EXPLORE</span></div>')
                        with gr.Tabs(elem_id="context-tabs"):
                            with gr.Tab("Transaction network"):
                                graph = gr.HTML(_graph_frame(""))
                                gr.Markdown("Original transaction links, limited for display. Model inputs follow the selected run; this view is context, not an explanation. Links alone do not imply illicit activity.",elem_classes=["small-note"])
                            with gr.Tab("Processing trace"):
                                events = gr.HTML('<div class="trace-empty">The processing steps are recorded when you run an analysis.</div>')
            with gr.Tab("Review queue",id="queue"):
                gr.HTML('<div class="section-heading"><div><span class="eyebrow">ANALYST WORKFLOW</span><h2>From signal to review.</h2>'
                        '<p>Model assessments are recorded locally. An analyst makes the review decision.</p></div><span class="section-step">02 / REVIEW</span></div>')
                ledger = gr.Dataframe(headers=QUEUE_HEADERS,value=queue_rows,interactive=False,
                    datatype=["str","str","str","str","number","str","str"],wrap=True,elem_id="review-ledger")
                with gr.Row(elem_id="review-controls"):
                    receipt_choice = gr.Dropdown(choices=_case_choices(queue_rows),value=queue_rows[0][0] if queue_rows else None,label="Choose a case",scale=5)
                    review_button = gr.Button("Mark reviewed",variant="primary",scale=2,elem_id="mark-reviewed")
                    refresh_history = gr.Button("Refresh queue",variant="secondary",scale=2)
                review_note = gr.Markdown("Review status is an analyst workflow record, not a correction to the model or dataset label.",elem_classes=["small-note"])
            with gr.Tab("About this workspace",id="method"):
                gr.HTML('<div class="section-heading"><div><span class="eyebrow">METHOD & SCOPE</span><h2>Clear inputs. Traceable decisions.</h2>'
                        '<p>A working research application with explicitly bounded claims.</p></div></div>')
                gr.Markdown("""### What happens when you analyze an ID?
1. The ID selects an existing historical Elliptic transaction from validation steps 30–34.
2. The workspace loads its anonymized features and, for graph models, prepared connections.
3. A trained checkpoint produces a score. Its saved validation threshold determines the review flag.
4. The assessment is saved in a local review ledger. A dataset label can be revealed separately.

### What the workspace does not claim
This is not a live banking connection or a payment processor. It does not learn a customer's personal history from the ID. No new training takes place during analysis. Displayed scores are model outputs, not verified probabilities of criminal activity.

### Fair comparisons
Feature-only models use transaction indicators; graph models additionally use links. Match feature set and seed when comparing runs. The graph shown on screen displays original transaction links as context. The selected run determines model inputs; this view is not a model explanation. Test labels are not exposed through this workspace.
""",elem_id="method-copy")
        gr.HTML('<footer class="app-footer"><span><strong>TEAM 42</strong> &nbsp; Does the Network Matter?</span><span>Historical data · Real checkpoints · Analyst review</span></footer>')
        refresh_button.click(refresh,inputs=[category,run_a,run_b],outputs=[status,run_a,run_b,tx_id,evaluate_button,input_note,ledger,receipt_choice,summary])
        category.change(choose_samples,inputs=[category],outputs=[tx_id])
        evaluate_button.click(evaluate,inputs=[tx_id,run_a,run_b],outputs=[card_a,card_b,graph,events,receipt,ledger,scored_id,ground_truth,reveal_button,receipt_choice,summary],concurrency_limit=1)
        reveal_button.click(reveal,inputs=[scored_id],outputs=[ground_truth])
        review_button.click(review,inputs=[receipt_choice],outputs=[ledger,receipt_choice,summary,review_note])
        refresh_history.click(queue_state,outputs=[ledger,receipt_choice,summary])
    demo.team42_callbacks = {"refresh":refresh,"evaluate":evaluate,"reveal":reveal,"choose_samples":choose_samples,"review":review,"queue_state":queue_state}
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",default="runs")
    parser.add_argument("--root",default="data/elliptic")
    parser.add_argument("--db",default="outputs/demo.sqlite")
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--port",type=int,default=7860)
    args = parser.parse_args()
    from app.service import DemoService
    service = DemoService(runs_dir=args.runs,data_root=args.root,db_path=args.db)
    build_app(service).queue().launch(server_name=args.host,server_port=args.port,share=False,css=CSS,
        theme=gr.themes.Base(primary_hue="emerald",neutral_hue="slate",font=[Font("Segoe UI"),Font("system-ui"),Font("sans-serif")]))


if __name__ == "__main__":
    main()
