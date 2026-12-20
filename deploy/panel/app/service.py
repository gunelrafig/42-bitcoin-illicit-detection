"""Real checkpoint inference and an illustrative intake ledger for the demo.

Payment channel and amount are presentation metadata only. Model inputs are
the selected Elliptic transaction features and graph. Only validation nodes
are exposed, so using the demo does not repeatedly inspect test labels.
"""

from contextlib import closing
import json
import math
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import torch

from scripts.train import MODELS
from scripts.train_baselines import illicit_probabilities
from src.data import N_LOCAL_FEATURES, load_graphs, prepare_edges


class DemoService:
    """Read trusted run folders, score real inputs and save intake events."""

    def __init__(self, runs_dir="runs", data_root="data/elliptic", db_path="outputs/demo.sqlite"):
        self.runs_dir = Path(runs_dir).resolve()
        self.data_root = Path(data_root)
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._graphs, self._predictions = {}, {}
        self._lock = threading.RLock()
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS receipts (
                id TEXT PRIMARY KEY, created_at TEXT, tx_id TEXT, channel TEXT,
                amount REAL, status TEXT, results TEXT, error TEXT)""")
            columns = {row[1] for row in db.execute("PRAGMA table_info(receipts)")}
            if "review_status" not in columns:
                db.execute("ALTER TABLE receipts ADD COLUMN review_status TEXT NOT NULL DEFAULT 'pending'")
            if "reviewed_at" not in columns:
                db.execute("ALTER TABLE receipts ADD COLUMN reviewed_at TEXT")

    def list_runs(self):
        """Discover finished static neural/LR/RF runs with a decision threshold."""
        choices = []
        for metrics_path in sorted(self.runs_dir.glob("*/metrics.json")):
            run = metrics_path.parent
            try:
                config = json.loads((run / "config.json").read_text())
                metrics = json.loads(metrics_path.read_text())
                model = config.get("model")
                if config.get("protocol") == "rolling" or model not in {*MODELS, "rf", "lr"}:
                    continue
                if config.get("features") not in {"local", "all"}:
                    continue
                artifact = run / ("best.pt" if model in MODELS else "model.joblib")
                threshold = float(metrics["threshold"])
                if not artifact.is_file() or not math.isfinite(threshold) or not 0 <= threshold <= 1:
                    continue
                choices.append({"id": str(run), "model": model, "features": config["features"],
                                "seed": int(config["seed"]), "edge_mode": config.get("edge_mode", "none"),
                                "label": f"{model.upper()} / {config['features']} / {config.get('edge_mode', 'none')} / seed {config['seed']}"})
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return choices

    def _graph(self, features):
        raw = self.data_root / "raw"
        required = ["elliptic_txs_features.csv", "elliptic_txs_edgelist.csv", "elliptic_txs_classes.csv"]
        if not all((raw / name).is_file() for name in required):
            raise FileNotFoundError("Elliptic CSV files are missing. Run make data outside the demo first.")
        if features not in self._graphs:
            self._graphs[features] = load_graphs(str(self.data_root), features, splits=("validation",))["validation"]
        return self._graphs[features]

    def list_samples(self, category="any", limit=30):
        """Return example IDs in source order without using scores to cherry-pick."""
        with self._lock:
            graph = self._graph("local")
            categories = {"licit": 0, "illicit": 1, "unknown": -1}
            if category != "any" and category not in categories:
                raise ValueError("Unknown sample category")
            mask = torch.ones(graph.num_nodes, dtype=torch.bool) if category == "any" else graph.y == categories[category]
            return [str(int(value)) for value in graph.tx_id[mask][:limit]]

    def ranked_transactions(self, first_run, second_run, sort_model="rf", limit=50):
        """Rank all validation nodes by one named model, without consulting labels."""
        if sort_model not in {"rf", "sage"} or not 1 <= int(limit) <= 100:
            raise ValueError("Invalid ranking options")
        with self._lock:
            left, lc, lm, _, _ = self._scores(first_run)
            right, rc, rm, _, _ = self._scores(second_run)
            graph = self._graph(lc["features"])
            other = self._graph(rc["features"])
            ids = graph.tx_id.numpy()
            if not np.array_equal(ids, other.tx_id.numpy()):
                raise ValueError("Model transaction orders differ")
            if lc["model"] != "rf" or rc["model"] != "sage":
                raise ValueError("Ranking requires the RF and GraphSAGE demonstration pair")
            scores = left if sort_model == "rf" else right
            order = np.lexsort((ids, -scores))[:int(limit)]
            return [dict(tx_id=str(int(ids[i])), rf=float(left[i]), sage=float(right[i]),
                         flagged=bool(left[i] >= float(lm["threshold"]) or right[i] >= float(rm["threshold"])))
                    for i in order]

    def _row(self, tx_id, graph):
        try:
            value = int(tx_id)
        except (ValueError, TypeError) as error:
            raise ValueError("Enter an integer Elliptic transaction ID") from error
        if not 0 <= value <= 2**63 - 1:
            raise ValueError("Enter a valid transaction ID")
        rows = torch.where(graph.tx_id == value)[0]
        if rows.numel() != 1:
            raise ValueError("Transaction is not in the validation period (steps 30-34)")
        return int(rows[0])

    def reveal(self, tx_id):
        with self._lock:
            graph = self._graph("local")
            label = int(graph.y[self._row(tx_id, graph)])
            return {0: "Licit (0)", 1: "Illicit (1)", -1: "Unknown (-1)"}[label]

    def _scores(self, run_id):
        run = Path(run_id).resolve()
        available = {item["id"] for item in self.list_runs()}
        if str(run) not in available:
            raise ValueError("Choose a finished model run listed by this demo")
        config = json.loads((run / "config.json").read_text())
        metrics = json.loads((run / "metrics.json").read_text())
        artifact = run / ("best.pt" if config["model"] in MODELS else "model.joblib")
        key = (str(run), artifact.stat().st_mtime_ns, (run / "metrics.json").stat().st_mtime_ns,
               (run / "config.json").stat().st_mtime_ns)
        if key in self._predictions:
            return self._predictions[key], config, metrics, artifact, True
        graph = self._graph(config["features"])
        width = N_LOCAL_FEATURES if config["features"] == "local" else 165
        if graph.num_node_features != width:
            raise ValueError("Dataset feature width does not match the run")
        if config["model"] in MODELS:
            saved = torch.load(artifact, map_location="cpu", weights_only=True)
            self._check_config(config, saved["config"])
            model = MODELS[config["model"]](width, config["hidden"], config["dropout"])
            model.load_state_dict(saved["model"])
            model.eval()
            prepared = prepare_edges(graph, config["edge_mode"], config["seed"])
            with torch.inference_mode():
                scores = model(prepared.x, prepared.edge_index).softmax(dim=1)[:, 1].numpy()
        else:
            # Run folders are local trusted artifacts, never user-uploaded pickles.
            saved = joblib.load(artifact)
            self._check_config(config, saved["config"])
            scores = illicit_probabilities(saved["model"], graph.x.numpy())
        if scores.shape != (graph.num_nodes,) or not np.isfinite(scores).all():
            raise ValueError("Model returned invalid scores")
        self._predictions[key] = scores
        return scores, config, metrics, artifact, False

    @staticmethod
    def _check_config(config, saved):
        if config != saved:
            raise ValueError("Checkpoint configuration differs from the selected run")

    def _network_details(self, tx_id):
        """Describe actual directed input/output links, without consulting labels."""
        graph = self._graph("local")
        center = self._row(tx_id, graph)
        source, target = graph.edge_index
        touching = (source == center) | (target == center)
        nearby = torch.unique(graph.edge_index[:, touching]).tolist()
        neighbors = [n for n in nearby if n != center]
        selected = {center, *neighbors[:29]}
        relations = []
        for a, b in graph.edge_index[:, touching].t().tolist():
            if a in selected and b in selected:
                relations.append(dict(source=str(int(graph.tx_id[a])), target=str(int(graph.tx_id[b])),
                                      direction="Daxil olur" if b == center else "Çıxır",
                                      time_step=int(graph.time_step[center])))
        return dict(incoming=int((target == center).sum()), outgoing=int((source == center).sum()),
                    total_neighbors=len(neighbors), shown_neighbors=min(29, len(neighbors)), relations=relations)

    def _network(self, tx_id):
        from pyvis.network import Network
        graph = self._graph("local")
        center = self._row(tx_id, graph)
        source, target = graph.edge_index
        touching = (source == center) | (target == center)
        nearby = torch.unique(graph.edge_index[:, touching]).tolist()
        selected = [center] + [n for n in nearby if n != center][:29]
        keep = set(selected)
        net = Network(height="400px", width="100%", directed=True, cdn_resources="in_line")
        for position, row in enumerate(selected):
            angle = 2 * math.pi * max(0, position - 1) / max(1, len(selected) - 1)
            ident = str(int(graph.tx_id[row]))
            sends = bool(((source == row) & (target == center)).any())
            receives = bool(((source == center) & (target == row)).any())
            role = "Seçilən əməliyyat" if row == center else (
                "İkitərəfli əlaqə" if sends and receives else ("Vəsait göndərən" if sends else "Vəsait alan"))
            net.add_node(ident, label=f"{role}\n{ident}", title=f"{role}: {ident}", font={"size": 13},
                         color="#172c3e" if row == center else "#62b5a8", size=26 if row == center else 16,
                         x=0 if row == center else 170 * math.cos(angle),
                         y=0 if row == center else 170 * math.sin(angle))
        for a, b in graph.edge_index[:, touching].t().tolist():
            if a in keep and b in keep:
                net.add_edge(str(int(graph.tx_id[a])), str(int(graph.tx_id[b])), color="#8c9ca8")
        net.set_options('{"physics":{"enabled":false},"interaction":{"hover":true}}')
        return net.generate_html()

    def analyze(self, tx_id, run_ids):
        """Look up an existing transaction and record actual checkpoint inference."""
        return self.inspect(tx_id, run_ids, "Historical lookup", None)

    def explain(self, tx_id, run_id):
        """Probe RF sensitivity against validation medians; not causal attribution.

        Probe the five globally most important RF features independently. This
        deliberately does not claim they are the five largest local effects.
        Labels, original graph features and model weights are never modified.
        """
        with self._lock:
            scores, config, metrics, artifact, _ = self._scores(run_id)
            graph = self._graph(config["features"])
            row = self._row(tx_id, graph)
            output = dict(model=config["model"].upper(), score=float(scores[row]),
                          threshold=float(metrics["threshold"]), feature_count=graph.num_node_features,
                          method="unsupported", items=[], reference="validation median",
                          global_ranked_only=True)
            if config["model"] != "rf":
                return output
            saved = joblib.load(artifact)
            self._check_config(config, saved["config"])
            model = saved["model"]
            importance = np.asarray(model.feature_importances_)
            if importance.shape != (graph.num_node_features,) or not np.isfinite(importance).all():
                raise ValueError("Invalid feature importance information")
            x = graph.x.numpy()
            original = x[row].copy()
            reference = np.median(x, axis=0)
            selected = np.argsort(-importance, kind="stable")[:5]
            probes = np.repeat(original[None, :], len(selected) + 1, axis=0)
            for index, feature in enumerate(selected, 1):
                probes[index, feature] = reference[feature]
            values = illicit_probabilities(model, probes)
            if not np.isfinite(values).all() or not np.isclose(values[0], scores[row], atol=1e-12, rtol=0):
                raise ValueError("Explanation baseline differs from the recorded inference")
            output["method"] = "rf_reference_sensitivity"
            output["items"] = [
                dict(feature=f"F{int(feature)+1:03d}", value=float(original[feature]),
                     reference_value=float(reference[feature]), score_if_reference=float(values[index]),
                     delta=float(values[0] - values[index]))
                for index, feature in enumerate(selected, 1)
            ]
            return output

    def inspect(self, tx_id, run_ids, channel, amount):
        """Persist the illustrative receipt, then score actual validation features."""
        if channel not in {"Mobile payment", "Cash terminal", "Historical lookup"}:
            raise ValueError("Choose a supported illustrative channel")
        if channel == "Historical lookup":
            if amount is not None:
                raise ValueError("Historical lookup does not require an amount")
        elif amount is None or not math.isfinite(float(amount)) or not 0 < float(amount) <= 1e9:
            raise ValueError("Illustrative amount must be positive and finite")
        ids = list(dict.fromkeys(run_ids))
        if not ids or len(ids) > 2:
            raise ValueError("Choose one or two real model runs")
        with self._lock:
            graph = self._graph("local")
            row = self._row(tx_id, graph)
            receipt = "DEMO-" + uuid.uuid4().hex[:10].upper()
            created = datetime.now(timezone.utc).isoformat(timespec="seconds")
            with closing(sqlite3.connect(self.db_path)) as db, db:
                db.execute("INSERT INTO receipts (id,created_at,tx_id,channel,amount,status,results,error) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                           (receipt, created, str(tx_id), channel, None if amount is None else float(amount), "received", "[]", None))
            events = ["Transaction lookup recorded", "Existing transaction features and connections loaded"]
            results = []
            try:
                for run_id in ids:
                    started = time.perf_counter()
                    scores, config, metrics, artifact, cached = self._scores(run_id)
                    score = float(scores[row])
                    threshold = float(metrics["threshold"])
                    results.append({"model": config["model"].upper(), "run": str(Path(run_id).resolve()),
                                    "score": score, "threshold": threshold,
                                    "decision": "Flagged for review" if score >= threshold else "Below review threshold",
                                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                                    "cached": cached, "feature_count": 93 if config["features"] == "local" else 165,
                                    "checkpoint": artifact.name})
                graph_html = self._network(tx_id)
                with closing(sqlite3.connect(self.db_path)) as db, db:
                    db.execute("UPDATE receipts SET status='scored', results=? WHERE id=?", (json.dumps(results), receipt))
                events.extend(["Model scores compared with saved validation thresholds", "Results stored in the review ledger"])
            except Exception as error:
                with closing(sqlite3.connect(self.db_path)) as db, db:
                    db.execute("UPDATE receipts SET status='failed', error=? WHERE id=?", (str(error), receipt))
                raise
            return {"receipt_id": receipt, "tx_id": str(tx_id), "created_at": created, "results": results,
                    "graph_html": graph_html, "network_details": self._network_details(tx_id), "events": events,
                    "time_step": int(graph.time_step[row]),
                    "source": "Actual checkpoint inference on historical validation data. No payment is transmitted."}

    def history(self):
        rows = []
        with closing(sqlite3.connect(self.db_path)) as db, db:
            receipts = db.execute("SELECT id,created_at,tx_id,channel,amount,results,status FROM receipts ORDER BY rowid DESC LIMIT 50").fetchall()
        for ident, created, tx_id, channel, amount, results, status in receipts:
            for result in json.loads(results) or [{"model": "-", "score": None, "decision": status}]:
                rows.append([ident, created, tx_id, channel, amount, result["model"], result["score"], result["decision"]])
        return rows


    def review_queue(self):
        """Return persisted model decisions and human review state, newest first."""
        with closing(sqlite3.connect(self.db_path)) as db:
            receipts = db.execute("SELECT id,created_at,tx_id,results,status,review_status FROM receipts ORDER BY rowid DESC LIMIT 100").fetchall()
        rows = []
        for ident, created, tx_id, results, status, review in receipts:
            for result in json.loads(results) or [{"model": "-", "score": None, "decision": status}]:
                rows.append([ident, created, tx_id, result["model"], result["score"], result["decision"], review if status == "scored" else status])
        return rows

    def mark_reviewed(self, receipt_id):
        """Record a human review action; it never changes the model decision."""
        with self._lock, closing(sqlite3.connect(self.db_path)) as db, db:
            row = db.execute("SELECT status FROM receipts WHERE id=?", (str(receipt_id),)).fetchone()
            if row is None:
                raise ValueError("Choose an existing receipt from the review queue")
            if row[0] != "scored":
                raise ValueError("Only successfully analysed receipts can be marked reviewed")
            db.execute("UPDATE receipts SET review_status='reviewed',reviewed_at=? WHERE id=? AND review_status='pending'",
                       (datetime.now(timezone.utc).isoformat(timespec='seconds'), str(receipt_id)))
        return self.review_queue()

    def queue_stats(self):
        """Receipt-level counts from the local ledger, never illustrative KPIs."""
        with closing(sqlite3.connect(self.db_path)) as db:
            records = db.execute("SELECT results,status,review_status FROM receipts").fetchall()
        return dict(receipts=len(records),
                    flagged=sum(status == 'scored' and any(r['score'] >= r['threshold'] for r in json.loads(results))
                                for results,status,review in records),
                    reviewed=sum(review == 'reviewed' for results,status,review in records))
