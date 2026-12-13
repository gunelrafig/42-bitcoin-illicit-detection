"""Transaction intake illustration backed by trained Elliptic models."""

import argparse
import html
import math
from pathlib import Path

import gradio as gr


CSS = Path(__file__).with_name("theme.css").read_text(encoding="utf-8")
HISTORY_HEADERS = [
    "Receipt", "Time", "Tx ID", "Channel", "Illustrative amount",
    "Model", "Score", "Decision",
]
INTAKE_NOTE = (
    "Payment channel and amount illustrate intake only. Predictions use the selected "
    "Elliptic transaction features and graph."
)


def _escape(value):
    return html.escape(str(value), quote=True)


def _status(runs):
    if runs:
        return (
            '<div class="lab-status is-ready"><span class="status-dot"></span>'
            f'Real model inference <span class="status-detail">{len(runs)} trained runs available</span></div>'
        )
    return (
        '<div class="lab-status is-waiting"><span class="status-dot"></span>'
        'Awaiting trained artifacts <span class="status-detail">No model scores are fabricated</span></div>'
    )


def _empty_score(title):
    return (
        '<section class="model-readout empty-readout">'
        f'<div class="readout-kicker">{_escape(title)}</div>'
        '<div class="score-placeholder">—</div>'
        '<h3>No prediction yet</h3>'
        '<p>Select a trained run, then receive an existing validation transaction.</p>'
        '</section>'
    )


def _score_card(result, title):
    if result is None:
        return _empty_score(title)
    score = float(result["score"])
    threshold = float(result["threshold"])
    flagged = score >= threshold
    decision = "Flagged for review" if flagged else "Below review threshold"
    cache = "Reused inference cache" if result.get("cached") else "Fresh model inference"
    return (
        f'<section class="model-readout {"flagged" if flagged else "below"}">'
        f'<div class="readout-kicker">{_escape(title)} · {_escape(result["model"]).upper()}</div>'
        f'<div class="score-value">{score:.3f}<span>model score</span></div>'
        f'<div class="decision-label">{decision}</div>'
        '<div class="score-track" aria-hidden="true">'
        f'<div class="score-fill" style="width:{max(0, min(score, 1)) * 100:.2f}%"></div>'
        f'<div class="threshold-tick" style="left:{max(0, min(threshold, 1)) * 100:.2f}%"></div></div>'
        f'<p class="threshold-caption">Validation threshold <strong>{threshold:.3f}</strong></p>'
        '<dl class="model-details">'
        f'<div><dt>Input</dt><dd>{int(result["feature_count"])} features</dd></div>'
        f'<div><dt>Execution</dt><dd>{float(result["elapsed_ms"]):.1f} ms</dd></div>'
        f'<div><dt>Source</dt><dd>{_escape(cache)}</dd></div>'
        '</dl>'
        f'<p class="checkpoint-path">{_escape(result["checkpoint"])}</p>'
        '</section>'
    )


def _graph_frame(graph_html):
    if not graph_html:
        return '<div class="graph-empty">The selected transaction neighbourhood appears after evaluation.</div>'
    return (
        '<iframe title="Selected transaction neighbourhood" class="graph-frame" '
        'sandbox="allow-scripts" referrerpolicy="no-referrer" '
        f'srcdoc="{_escape(graph_html)}"></iframe>'
    )


def _events(events):
    items = "".join(
        f'<li><span class="event-number">{i:02d}</span><span>{_escape(event)}</span></li>'
        for i, event in enumerate(events, 1)
    )
    return f'<ol class="event-list">{items}</ol>'


def _default_model_pair(runs):
    """Prefer a feature-only/graph comparison with matching inputs and seed."""
    feature_models = {"mlp", "rf", "lr"}
    graph_models = {"gcn", "sage", "gat"}
    features = [run for run in runs if run.get("model") in feature_models]
    graphs = [run for run in runs if run.get("model") in graph_models]
    for feature in features:
        match = next((
            graph for graph in graphs
            if graph.get("features") == feature.get("features")
            and graph.get("seed") == feature.get("seed")
        ), None)
        if match:
            return feature["id"], match["id"]
    if features and graphs:
        return features[0]["id"], graphs[0]["id"]
    first = runs[0]["id"] if runs else None
    second = next((run["id"] for run in runs if run["id"] != first), None)
    return first, second


def _replacement_partner(runs, first_id, fallback):
    """Fill a missing second selection without changing a valid first choice."""
    first = next((run for run in runs if run["id"] == first_id), None)
    if first is not None:
        opposite = {"gcn", "sage", "gat"} if first.get("model") in {"mlp", "rf", "lr"} else {"mlp", "rf", "lr"}
        match = next((
            run for run in runs
            if run["id"] != first_id and run.get("model") in opposite
            and run.get("features") == first.get("features")
            and run.get("seed") == first.get("seed")
        ), None)
        if match:
            return match["id"]
    if fallback != first_id:
        return fallback
    return next((run["id"] for run in runs if run["id"] != first_id), None)


def build_app(service=None):
    """Build the demo; injectable service supports small synthetic UI checks."""
    if service is None:
        from app.service import DemoService
        service = DemoService()

    startup_error = ""
    try:
        runs = service.list_runs()
    except (OSError, ValueError, RuntimeError) as error:
        runs = []
        startup_error = str(error)
    choices = [(run["label"], run["id"]) for run in runs]
    initial_samples = []
    if runs:
        try:
            initial_samples = service.list_samples("any", limit=30)
        except (OSError, ValueError, RuntimeError) as error:
            startup_error = str(error)
    first, second = _default_model_pair(runs)

    def refresh(category, chosen_first, chosen_second):
        try:
            current = service.list_runs()
            updated = [(run["label"], run["id"]) for run in current]
            ids = [run["id"] for run in current]
            samples = service.list_samples(category, limit=30) if current else []
            default_left, default_right = _default_model_pair(current)
            left = chosen_first if chosen_first in ids else default_left
            right = chosen_second if chosen_second in ids else _replacement_partner(current, left, default_right)
            message = "Validation transactions only. Ground truth stays hidden until revealed."
            if not current:
                message = "Place a trained checkpoint with its config.json and metrics.json in the runs directory, then refresh."
            return (
                _status(current),
                gr.update(choices=updated, value=left, interactive=bool(current)),
                gr.update(choices=updated, value=right, interactive=bool(current)),
                gr.update(choices=samples, value=samples[0] if samples else None),
                gr.update(interactive=bool(current)),
                message,
                service.history(),
            )
        except (OSError, ValueError, RuntimeError) as error:
            raise gr.Error(str(error)) from error

    def choose_samples(category):
        try:
            samples = service.list_samples(category, limit=30)
            return gr.update(choices=samples, value=samples[0] if samples else None)
        except (OSError, ValueError, RuntimeError) as error:
            raise gr.Error(str(error)) from error

    def evaluate(tx_id, first_run, second_run, channel, amount):
        if not tx_id or not str(tx_id).strip():
            raise gr.Error("Choose an existing validation transaction ID.")
        selected = list(dict.fromkeys(run for run in (first_run, second_run) if run))
        if not selected:
            raise gr.Error("No trained run selected. Add trained artifacts and refresh first.")
        try:
            amount = float(amount)
            if not math.isfinite(amount) or amount <= 0:
                raise ValueError("Illustrative amount must be a finite number greater than zero.")
            receipt = service.inspect(str(tx_id).strip(), selected, channel, amount)
            results_by_id = {row["run"]: row for row in receipt["results"]}
            left = results_by_id.get(first_run)
            right = results_by_id.get(second_run)
            if left is None and receipt["results"]:
                left = receipt["results"][0]
            receipt_html = (
                '<div class="receipt-line"><span class="receipt-check">Recorded</span>'
                f'<strong>{_escape(receipt["receipt_id"])}</strong>'
                f'<span>Transaction {_escape(receipt["tx_id"])}</span>'
                f'<span>{_escape(receipt["created_at"])}</span></div>'
            )
            return (
                _score_card(left, "Model A"), _score_card(right, "Model B"),
                _graph_frame(receipt.get("graph_html", "")),
                _events(receipt.get("events", [])), receipt_html,
                service.history(), str(receipt["tx_id"]),
                "Ground truth hidden", gr.update(interactive=True),
            )
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            raise gr.Error(str(error)) from error

    def reveal(scored_tx_id):
        if not scored_tx_id:
            raise gr.Error("Evaluate a transaction before revealing its dataset label.")
        try:
            return service.reveal(scored_tx_id)
        except (OSError, ValueError, RuntimeError) as error:
            raise gr.Error(str(error)) from error

    with gr.Blocks(title="Team 42 · Transaction Review Lab") as demo:
        scored_id = gr.State("")
        gr.HTML(
            '<header class="lab-header"><div class="lab-brand">42<span>RESEARCH LAB</span></div>'
            '<div class="lab-heading"><p>Does the Network Matter?</p>'
            '<h1>Transaction review lab</h1></div>'
            '<div class="lab-context">ELLIPTIC<br><span>Validation workspace</span></div></header>'
        )
        status = gr.HTML(_status(runs))
        gr.HTML(f'<div class="intake-notice"><strong>Intake simulation.</strong> {_escape(INTAKE_NOTE)}</div>')
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=300, elem_id="intake-panel"):
                gr.Markdown("### 01 / Receive a transaction")
                channel = gr.Radio(["Mobile payment", "Cash terminal"], value="Mobile payment", label="Illustrative payment channel")
                amount = gr.Number(value=50, label="Illustrative amount (AZN)", minimum=0.01, precision=2)
                with gr.Row():
                    category = gr.Dropdown(
                        choices=[("Any label", "any"), ("Licit examples", "licit"), ("Illicit examples", "illicit"), ("Unknown label", "unknown")],
                        value="any", label="Sample filter",
                    )
                    refresh_button = gr.Button("Refresh artifacts", variant="secondary", size="sm")
                tx_id = gr.Dropdown(
                    choices=initial_samples, value=initial_samples[0] if initial_samples else None,
                    allow_custom_value=True, label="Elliptic transaction ID",
                    info="An existing validation transaction supplies the real model features.",
                )
                input_note = gr.Markdown(
                    _escape(startup_error) if startup_error else (
                        "Validation transactions only. Ground truth stays hidden until revealed." if runs else
                        "**No trained artifacts found.** Add a checkpoint, config.json and metrics.json to a run folder, then refresh."
                    ), elem_classes=["input-note"],
                )
                run_a = gr.Dropdown(choices=choices, value=first, label="Model A / run", interactive=bool(runs))
                run_b = gr.Dropdown(choices=choices, value=second, label="Model B / run (optional)", interactive=bool(runs))
                evaluate_button = gr.Button("Receive and evaluate", variant="primary", interactive=bool(runs), elem_id="evaluate-button")
                gr.Markdown("The channel and amount are ledger metadata, not model inputs.", elem_classes=["small-note"])
            with gr.Column(scale=8, min_width=360, elem_id="analysis-panel"):
                gr.Markdown("### 02 / Compare model decisions")
                receipt = gr.HTML('<div class="receipt-empty">Waiting for an incoming transaction</div>')
                with gr.Row(equal_height=True):
                    card_a = gr.HTML(_empty_score("Model A"), elem_classes=["score-column"])
                    card_b = gr.HTML(_empty_score("Model B"), elem_classes=["score-column"])
                gr.Markdown("Scores are model outputs, not verified probabilities of criminal activity.", elem_classes=["small-note"])
                with gr.Row():
                    reveal_button = gr.Button("Reveal dataset label", interactive=False, size="sm")
                    ground_truth = gr.Textbox(value="Ground truth hidden", label="Dataset label", interactive=False, container=False)
                with gr.Tabs():
                    with gr.Tab("Transaction neighbourhood"):
                        graph = gr.HTML(_graph_frame(""))
                        gr.Markdown("A limited neighbourhood is displayed. Inference uses the run's full prepared validation graph.", elem_classes=["small-note"])
                    with gr.Tab("Processing events"):
                        events = gr.HTML('<div class="graph-empty">Recorded processing events appear here after evaluation.</div>')
        gr.Markdown("### 03 / Recorded review queue")
        gr.Markdown("A local SQLite ledger stores intake metadata and actual model outputs. No payment is transmitted.", elem_classes=["small-note"])
        ledger = gr.Dataframe(
            headers=HISTORY_HEADERS, value=service.history(), interactive=False,
            datatype=["str", "str", "str", "str", "number", "str", "number", "str"],
            wrap=True, elem_id="review-ledger",
        )
        refresh_history = gr.Button("Refresh queue", size="sm", variant="secondary")
        gr.HTML('<footer class="lab-footer"><span>TEAM 42 · AI ACADEMY</span><span>Research demonstration · Human review required</span></footer>')
        refresh_button.click(
            refresh, inputs=[category, run_a, run_b],
            outputs=[status, run_a, run_b, tx_id, evaluate_button, input_note, ledger],
        )
        category.change(choose_samples, inputs=[category], outputs=[tx_id])
        evaluate_button.click(
            evaluate, inputs=[tx_id, run_a, run_b, channel, amount],
            outputs=[card_a, card_b, graph, events, receipt, ledger, scored_id, ground_truth, reveal_button],
            concurrency_limit=1,
        )
        reveal_button.click(reveal, inputs=[scored_id], outputs=[ground_truth])
        refresh_history.click(service.history, outputs=[ledger])
    demo.team42_callbacks = {"refresh": refresh, "evaluate": evaluate, "reveal": reveal, "choose_samples": choose_samples}
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--root", default="data/elliptic")
    parser.add_argument("--db", default="outputs/demo.sqlite")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    from app.service import DemoService
    service = DemoService(runs_dir=args.runs, data_root=args.root, db_path=args.db)
    build_app(service).queue().launch(
        server_name=args.host, server_port=args.port, share=False, css=CSS,
        theme=gr.themes.Base(primary_hue="slate", neutral_hue="slate", font=["system-ui", "sans-serif"]),
    )


if __name__ == "__main__":
    main()
