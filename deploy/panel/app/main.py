"""Executive-facing transaction analysis workspace backed by real checkpoints."""

import argparse
import os
import html
import sqlite3
from datetime import datetime, timezone, timedelta
from pathlib import Path

import gradio as gr
from gradio.themes.utils.fonts import Font

CSS = Path(__file__).with_name("theme.css").read_text(encoding="utf-8")
QUEUE_HEADERS = ["Analiz qeydi", "Bakı vaxtı", "Əməliyyat", "1-ci modelin nəticəsi", "2-ci modelin nəticəsi", "Tövsiyə", "Vəziyyət"]


def _escape(value):
    return html.escape(str(value), quote=True)


def _number(value, digits=3):
    return f"{float(value):.{digits}f}".replace(".", ",")


def _exact_number(value):
    return repr(float(value)).replace(".", ",")


def _translate(value):
    return {
        "Flagged for review": "Yoxlama üçün işarələndi",
        "Below review threshold": "Yoxlama həddindən aşağıdır",
        "pending": "Yoxlama gözləyir",
        "reviewed": "Yoxlanılıb",
        "received": "Qəbul edilib",
        "failed": "Analiz alınmayıb",
        "scored": "Qiymətləndirilib",
        "Transaction lookup recorded": "Əməliyyat axtarışı qeydə alındı",
        "Existing transaction features and connections loaded": "Mövcud əməliyyat göstəriciləri və əlaqələri yükləndi",
        "Model scores compared with saved validation thresholds": "Model risk göstəriciləri saxlanmış yoxlama hədləri ilə müqayisə edildi",
        "Results stored in the review ledger": "Nəticələr yoxlama növbəsində saxlanıldı",
        "Illustrative receipt saved to SQLite": "Nümayiş qeydi lokal bazada saxlanıldı",
        "Selected real validation transaction features": "Mövcud yoxlama əməliyyatının göstəriciləri seçildi",
    }.get(str(value), "Emal addımı qeydə alındı")


def _queue_rows(rows):
    """Present both model assessments as one persisted analysis, not two transactions."""
    grouped = {}
    for row in rows:
        ident, created, tx_id, model, score, decision, review = row
        if ident not in grouped:
            try:
                stamp = datetime.fromisoformat(created).astimezone(timezone(timedelta(hours=4))).strftime("%d.%m %H:%M")
            except (TypeError, ValueError):
                stamp = str(created)
            grouped[ident] = dict(created=stamp, tx_id=tx_id, results=[], flagged=False, has_score=False, review=review)
        item = grouped[ident]
        value = "Risk göstəricisi yoxdur" if score is None else _number(score)
        outcome = "yoxlama təklif edir" if decision == "Flagged for review" else ("həddən aşağı" if decision == "Below review threshold" else _translate(decision))
        item["results"].append(f"{_model_name(str(model).lower())}: {value} / {outcome}")
        item["flagged"] |= decision == "Flagged for review"
        item["has_score"] |= score is not None
    return [[ident, item["created"], item["tx_id"],
             item["results"][0], item["results"][1] if len(item["results"]) > 1 else "Seçilməyib",
             "Analiz alınmayıb" if item["review"] == "failed" else ("Qiymətləndirilməyib" if not item["has_score"] else ("Əlavə yoxlama" if item["flagged"] else "Yoxlama həddinə çatmayıb")),
             _translate(item["review"])] for ident, item in grouped.items()]


def _run_label(run):
    features = "93 lokal göstərici" if run.get("features") == "local" else "165 göstərici"
    edge = {"real": "real əlaqələr", "shuffled": "qarışdırılmış əlaqələr", "none": "əlaqəsiz"}.get(run.get("edge_mode"), "")
    if run.get("model") in {"rf", "lr", "mlp"}:
        edge = "yalnız göstəricilər"
    return f"{_model_name(run['model'])} / {features} / {edge} / seed {run.get('seed')}"


def _model_name(model):
    return {"rf": "Random Forest (RF)", "sage": "GraphSAGE (SAGE)",
            "gcn": "Qraf neyron şəbəkəsi (GCN)", "gat": "Qraf diqqət modeli (GAT)",
            "mlp": "Sadə neyron şəbəkəsi (MLP)", "lr": "Logistik reqressiya (LR)"}.get(str(model).lower(), str(model).upper())


def _result_title(result, runs):
    if result is None:
        return "Müqayisə modeli"
    if str(result["model"]).lower() in {"rf", "lr", "mlp"}:
        return "Əməliyyat göstəricilərinə baxır"
    run = next((run for run in runs if run["id"] == result.get("run")), {})
    return {"real": "Əlaqələrdən də məlumat alır", "shuffled": "Qarışdırılmış əlaqələrlə yoxlama",
            "none": "Əlaqəsiz qraf modeli"}.get(run.get("edge_mode"), "Qraf modeli")


def _label_text(value):
    return {
        "Licit (0)": "Qanuni kimi etiketlənib (licit)",
        "Illicit (1)": "Qanunsuz kimi etiketlənib (illicit)",
        "Unknown (-1)": "Etiket naməlumdur — proqnozun düzgünlüyü təsdiqlənə bilmir",
    }.get(str(value), "Etiket naməlumdur — proqnozun düzgünlüyü təsdiqlənə bilmir")


def _error_message(error):
    message = str(error)
    known = {
        "Enter an integer Elliptic transaction ID": "Əməliyyat ID-si tam ədəd olmalıdır.",
        "Transaction is not in the validation period (steps 30-34)": "Bu ID yoxlama dövründə (30–34-cü zaman addımları) tapılmadı. Təklif olunan ID-lərdən birini seçin.",
        "Unknown sample category": "Nümunə filtri tanınmadı. Filtri yenidən seçin.",
        "Choose one or two real model runs": "Bir və ya iki öyrədilmiş model versiyası seçin.",
        "Choose a finished model run listed by this demo": "Siyahıdan hazır model versiyası seçin.",
        "Choose an existing receipt from the review queue": "Yoxlama növbəsində mövcud olan qeydi seçin.",
        "Only successfully analysed receipts can be marked reviewed": "Yalnız uğurla analiz olunan qeydləri yoxlanılmış kimi işarələmək olar.",
        "Elliptic CSV files are missing. Run make data outside the demo first.": "Elliptic məlumat faylları qoşulmayıb. Əvvəlcə məlumatları hazırlamaq lazımdır.",
        "Checkpoint configuration differs from the selected run": "Model faylı ilə seçilən versiyanın sazlamaları uyğun gəlmir. Başqa model seçin və ya iş sahəsini yeniləyin.",
        "Dataset feature width does not match the run": "Məlumatın göstərici sayı seçilən modelə uyğun deyil.",
        "Model returned invalid scores": "Model etibarlı risk göstəricisi qaytarmadı. Bu nəticə istifadə olunmur.",
    }
    return known.get(message, "Əməliyyat tamamlanmadı. Daxil etdiyiniz ID-ni və seçilmiş modeli yoxlayıb yenidən cəhd edin.")


def _explanation_empty():
    return '<div class="explanation-empty"><strong>Modelin nəyə həssas olduğunu yoxlayın</strong><p>Əvvəlcə əməliyyatı analiz edin. Sonra beş girişin hər birini tipik qiymətlə əvəz edib risk göstəricisinin necə dəyişdiyini görə bilərsiniz. Əsl məlumat dəyişdirilmir.</p></div>'


def _explanation_report(report):
    if report.get("method") != "rf_reference_sensitivity":
        return '<div class="explanation-empty"><strong>Bu yoxlama RF üçün hazırlanıb</strong><p>Əsas model kimi Random Forest seçib yenidən analiz edin. Əlaqə qrafı GNN qərarının səbəb izahı deyil.</p></div>'
    items = report.get("items", [])
    original = float(report["score"])
    threshold = float(report["threshold"])
    rows = "".join('<tr>' + ''.join(f'<td>{_escape(value)}</td>' for value in (
        item["feature"], _number(item["value"], 4), _number(item["reference_value"], 4),
        _number(item["score_if_reference"]),
        ("+" if float(item["score_if_reference"]) > original else "") + _number(float(item["score_if_reference"]) - original),
    )) + '</tr>' for item in items)
    example = ""
    if items:
        item = max(items, key=lambda x: abs(float(x["score_if_reference"]) - original))
        changed = float(item["score_if_reference"])
        change = changed - original
        action = "yüksəlir" if change > 0 else ("azalır" if change < 0 else "dəyişmir")
        before_review = original >= threshold
        after_review = changed >= threshold
        outcome = ("Yoxlama tövsiyəsi dəyişmir." if before_review == after_review else
                   ("Yeni risk göstəricisi həddə çatdığı üçün əlavə yoxlama təklif olunardı." if after_review else "Yeni risk göstəricisi həddən aşağı qaldığı üçün işarələnmə aradan qalxardı."))
        example = (f'<div class="worked-example"><strong>Bu əməliyyatdan nümunə</strong><p>Yalnız {_escape(item["feature"])} tipik qiymətlə əvəz ediləndə risk göstəricisi '
                   f'<b>{_number(original)} → {_number(changed)}</b> olur: {_number(abs(change))} qədər {action}. '
                   f'Yoxlama həddi {_number(threshold)} olaraq qalır. {outcome}</p>'
                   '<p>Bu kodun real həyatda hansı məlumatı ifadə etdiyi açıqlanmayıb: mənbə sütun adlarını anonim saxlayıb. Ona “məbləğ” və ya “müştəri davranışı” adı vermirik.</p></div>')
    return ('<section class="sensitivity-report"><h3>Bir göstərici dəyişəndə risk necə dəyişir?</h3>'
        f'<p>Başlanğıc risk göstəricisi <strong>{_number(original)}</strong>. Hər sətirdə yalnız bir göstərici müqayisə üçün seçilən rəqəmlə əvəz edilir; qalanları dəyişmir.</p>'
        + example + '<div class="sensitivity-table-wrap"><table class="sensitivity-table"><thead><tr><th>Göstəricinin kodu</th><th>Mövcud rəqəm</th><th>Müqayisə üçün rəqəm</th><th>Dəyişiklikdən sonra risk göstəricisi</th><th>Artım / azalma</th></tr></thead><tbody>' + rows + '</tbody></table></div>'
        '<p><b>+ işarəsi:</b> əvəzləmədən sonra risk göstəricisi artdı. <b>− işarəsi:</b> risk göstəricisi azaldı. Sətirlərin təsiri cəmlənmir.</p>'
        '<details class="method-detail"><summary>Tipik qiymət və bu yoxlamanın sərhədi</summary><p>Tipik qiymət bu nümayişin yoxlama dövrünün medianıdır: qiymətlərin yarısı ondan aşağı, yarısı yuxarıdır. Beş giriş RF-in ümumi əhəmiyyət sırasından seçilib; bu əməliyyatın ən təsirli beş səbəbi olduğu iddia edilmir. Bu, həssaslıq sınağıdır; səbəb-nəticə izahı və ya düzgünlük sübutu deyil. Model və əsl əməliyyat məlumatı dəyişmir.</p></details></section>')


def _status(runs):
    ready = bool(runs)
    return (
        f'<div class="connection-status {"ready" if ready else "waiting"}"><span class="status-dot"></span>'
        f'{"Modellər qoşulub" if ready else "Modellər qoşulmayıb"}'
        f'<span class="status-count">{len(runs)} öyrədilmiş model versiyası</span></div>'
    )


def _stats(stats, runs):
    return '<section class="summary-strip" aria-label="İş sahəsinin xülasəsi">' + ''.join(
        f'<div class="summary-item"><span class="summary-label">{label}</span><strong>{"—" if value is None else int(value)}</strong>'
        f'<span class="summary-note">{"Məlumat hazırda əlçatan deyil" if value is None else note}</span></div>'
        for label, value, note in (
            ("Qeydə alınan hallar", None if stats.get("unavailable") else stats.get("receipts", 0), "Bütün qeydə alınmış analiz cəhdləri"),
            ("İşarələnən hallar", None if stats.get("unavailable") else stats.get("flagged", 0), "Ən azı bir model yoxlama təklif edib"),
            ("Yoxlanılan hallar", None if stats.get("unavailable") else stats.get("reviewed", 0), "Analitik tərəfindən qeyd edilib"),
            ("Hazır model versiyaları", len(runs), "Müqayisə üçün saxlanmış modellər"),
        )
    ) + '</section>'


def _empty_score(title):
    return (
        '<section class="model-readout empty-readout">'
        f'<div class="readout-kicker">{_escape(title)}</div>'
        '<div class="score-placeholder">—<span>risk göstəricisi (0–1)</span></div>'
        '<h3>Analizə hazırdır</h3><p>Modelin qərarını və yoxlama həddini görmək üçün əməliyyat seçin.</p>'
        '<div class="empty-baseline"></div></section>'
    )


def _score_card(result, title):
    if result is None:
        return _empty_score(title)
    score, threshold = float(result["score"]), float(result["threshold"])
    flagged = score >= threshold
    near_boundary = score != threshold and _number(score) == _number(threshold)
    if near_boundary:
        comparison = "Risk göstəricisi və hədd ekranda yuvarlaqlaşdırıldığı üçün eyni görünür. Dəqiq risk göstəricisi həddən " + ("yuxarıdır." if flagged else "aşağıdır.")
    elif score == threshold:
        comparison = f"Risk göstəricisi {_number(score)} yoxlama həddinə bərabərdir. Bərabərlik də əlavə yoxlamaya daxil edilir."
    else:
        comparison = f"Risk göstəricisi {_number(score)}, yoxlama həddi {_number(threshold)}. Risk göstəricisi həddən " + ("yuxarı olduğu üçün əlavə yoxlama təklif edilir." if flagged else "aşağı olduğu üçün bu model əlavə yoxlama təklif etmir.")
    inputs = "Model əməliyyatın göstəricilərində öyrəndiyi nümunələri qiymətləndirir." if str(result["model"]).lower() in {"rf", "lr", "mlp"} else "Model əməliyyatın göstəricilərini əlaqəli əməliyyatlardan topladığı məlumatla birlikdə qiymətləndirir."
    return (
        f'<section class="model-readout {"flagged" if flagged else "below"}">'
        f'<div class="readout-top"><span class="readout-kicker">{_escape(title)}</span>'
        f'<span class="model-tag">{_escape(_model_name(result["model"]))}</span></div>'
        f'<div class="score-value">{_number(score)}<span>risk göstəricisi (0–1)</span></div>'
        f'<div class="decision-label"><span class="decision-dot"></span>{"Yoxlama üçün işarələndi" if flagged else "Yoxlama həddindən aşağıdır"}</div>'
        '<div class="score-track" aria-hidden="true">'
        f'<div class="score-fill" style="width:{max(0,min(score,1))*100:.2f}%"></div>'
        f'<div class="threshold-tick" style="left:{max(0,min(threshold,1))*100:.2f}%"></div></div>'
        f'<div class="threshold-caption"><span>Yoxlama həddi</span><strong>{_number(threshold)}</strong></div>'
        f'<details class="decision-detail"><summary>Model niyə yoxlama təklif edir?</summary><p>{_escape(inputs)}</p><p class="decision-reason">{_escape(comparison)}</p><p>Bu hədd əvvəlki yoxlama nəticələri ilə seçilib; analiz zamanı dəyişmir. Bu izah risk göstəricisinin tövsiyəyə necə çevrildiyini göstərir, bütün model səbəblərini açıqlamır.</p></details>'
        '<div class="score-foot">'
        f'<span>{int(result["feature_count"])} göstərici{" + əlaqələr" if str(result["model"]).lower() in {"sage", "gcn", "gat"} else " / əməliyyatın özü"}</span>'
        f'<span>{float(result["elapsed_ms"]):.1f} ms · {"keşdən" if result.get("cached") else "hesablanıb"}</span>'
        '</div></section>'
    )


def _graph_frame(graph_html, details=None):
    if not graph_html:
        return (
            '<div class="graph-empty"><div class="empty-network" aria-hidden="true">'
            '<span></span><span></span><span></span><span></span></div>'
            '<strong>Əlaqələrə baxın</strong><p>Seçilmiş əməliyyat və onun qonşuları burada görünəcək.</p></div>'
        )
    info = ""
    if details:
        links = ''.join('<tr><td>' + _escape(r["source"]) + '</td><td>' + _escape(r["target"]) + '</td><td>' + _escape(r["direction"]) + '</td><td>' + _escape(r["time_step"]) + '</td></tr>' for r in details.get("relations", []))
        info = (f'<div class="network-facts"><span><b>{details["incoming"]}</b> daxil olan əlaqə</span><span><b>{details["outgoing"]}</b> çıxan əlaqə</span><span><b>{details["shown_neighbors"]} / {details["total_neighbors"]}</b> qonşu göstərilir</span></div>'
                '<details class="method-detail"><summary>Əlaqə siyahısı: kimdən kimə?</summary><div class="sensitivity-table-wrap"><table class="sensitivity-table"><thead><tr><th>Vəsait göndərən ID</th><th>Vəsait alan ID</th><th>Seçilən əməliyyata görə</th><th>Dövr</th></tr></thead><tbody>' + links + '</tbody></table></div></details>')
    return (info + '<iframe title="Seçilmiş əməliyyatın qonşuluğu" class="graph-frame" '
            'sandbox="allow-scripts" referrerpolicy="no-referrer" '
            f'srcdoc="{_escape(graph_html)}"></iframe>')


def _events(events):
    return '<ol class="event-list">' + ''.join(
        f'<li><span class="event-number">{i:02d}</span><span>{_escape(_translate(event))}</span></li>'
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
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        runs, startup_error = [], _error_message(error)
    samples = []
    if runs:
        try:
            samples = service.list_samples("any", limit=30)
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
            startup_error = _error_message(error)
    choices = [(_run_label(r), r["id"]) for r in runs]
    first, second = _default_model_pair(runs)
    try:
        queue_rows = _queue_rows(service.review_queue())
        stats = service.queue_stats()
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        queue_rows, stats = [], {"unavailable": True}
        startup_error = _error_message(error)

    def queue_state():
        try:
            rows = _queue_rows(service.review_queue())
            cases = _case_choices(rows)
            return rows, gr.update(choices=cases, value=cases[0][1] if cases else None), _stats(service.queue_stats(), service.list_runs())
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
            raise gr.Error(_error_message(error)) from error

    def refresh(category, chosen_first, chosen_second):
        try:
            current = service.list_runs()
            ids = {r["id"] for r in current}
            updated = [(_run_label(r), r["id"]) for r in current]
            new_first, new_second = _default_model_pair(current)
            left = chosen_first if chosen_first in ids else new_first
            right = chosen_second if chosen_second in ids else _replacement_partner(current, left, new_second)
            examples = service.list_samples(category, limit=30) if current else []
            rows, cases, summary = queue_state()
            message = "ID daxil edin və ya təklif olunan əməliyyatı seçin." if examples else "Analizi aktivləşdirmək üçün saxlanmış modelləri və Elliptic CSV fayllarını qoşun."
            return (_status(current), gr.update(choices=updated,value=left,interactive=bool(current)),
                    gr.update(choices=updated,value=right,interactive=bool(current)),
                    gr.update(choices=examples,value=examples[0] if examples else None),
                    gr.update(interactive=bool(current and examples)), message, rows, cases, summary)
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
            raise gr.Error(_error_message(error)) from error

    def choose_samples(category):
        try:
            values = service.list_samples(category, limit=30)
            return gr.update(choices=values,value=values[0] if values else None)
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
            raise gr.Error(_error_message(error)) from error

    def evaluate(tx_id, first_run, second_run):
        if not tx_id or not str(tx_id).strip():
            raise gr.Error("Analizə başlamazdan əvvəl əməliyyat ID-si daxil edin.")
        selected = list(dict.fromkeys(r for r in (first_run, second_run) if r))
        if not selected:
            raise gr.Error("Əvvəlcə öyrədilmiş model qoşun və seçin.")
        try:
            record = service.analyze(str(tx_id).strip(), selected)
            results = {r["run"]: r for r in record["results"]}
            left = results.get(first_run) or record["results"][0]
            right = results.get(second_run)
            receipt_html = ('<div class="receipt-line"><span class="receipt-check">Analiz qeydə alındı</span>'
                            f'<strong>{_escape(record["receipt_id"])}</strong><span>Əməliyyat {_escape(record["tx_id"])}</span></div>')
            rows, cases, summary = queue_state()
            current_runs = service.list_runs()
            primary_title = _result_title(left, current_runs)
            comparison_title = _result_title(right, current_runs)
            return (_score_card(left,primary_title),_score_card(right,comparison_title),
                    _graph_frame(record.get("graph_html",""), record.get("network_details")),_events(record.get("events",[])),receipt_html,
                    rows,str(record["tx_id"]),"Həqiqi etiket gizlidir",gr.update(interactive=True),cases,summary,
                    str(left["run"]),gr.update(interactive=True),_explanation_empty())
        except (OSError, ValueError, RuntimeError, KeyError, sqlite3.Error) as error:
            raise gr.Error(_error_message(error)) from error

    def reveal(scored_tx_id):
        if not scored_tx_id:
            raise gr.Error("Həqiqi etiketi göstərməzdən əvvəl əməliyyatı analiz edin.")
        try:
            return _label_text(service.reveal(scored_tx_id))
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
            raise gr.Error(_error_message(error)) from error

    def review(receipt_id):
        if not receipt_id:
            raise gr.Error("Yoxlanılmış kimi qeyd etmək üçün bir hal seçin.")
        try:
            service.mark_reviewed(receipt_id)
            rows, cases, summary = queue_state()
            return rows,cases,summary,f"{receipt_id} yoxlanılmış kimi qeyd edildi."
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
            raise gr.Error(_error_message(error)) from error

    def explain(scored_tx_id, scored_primary_run):
        if not scored_tx_id or not scored_primary_run:
            raise gr.Error("Təsiri yoxlamaq üçün əvvəlcə əməliyyatı analiz edin.")
        try:
            return _explanation_report(service.explain(scored_tx_id, scored_primary_run))
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, sqlite3.Error) as error:
            raise gr.Error(_error_message(error)) from error

    with gr.Blocks(title="Əməliyyat analitikası · Komanda 42") as demo:
        scored_id = gr.State("")
        scored_primary_run = gr.State("")
        gr.HTML('<header class="app-header"><div class="app-identity"><div class="brand-mark">42</div>'
                '<div><span class="brand-eyebrow">KOMANDA 42 / ƏMƏLİYYAT ANALİTİKASI</span><h1>Əvvəlcə hansı əməliyyata baxaq?</h1></div></div>'
                '<div class="header-context"><span class="context-dot"></span>Tarixi məlumatların analizi<span class="workspace-tag">TƏDQİQAT</span></div></header>')
        with gr.Row(elem_id="workspace-toolbar"):
            status = gr.HTML(_status(runs),scale=8)
            refresh_button = gr.Button("İş sahəsini yenilə",variant="secondary",size="sm",scale=2,elem_id="refresh-workspace")
        summary = gr.HTML(_stats(stats,runs),elem_id="workspace-summary")
        gr.HTML('<div class="model-version-note"><strong>Bu paneldə nə işləyir?</strong><p>RF və GraphSAGE üçün hər əməliyyatın 93 öz göstəricisi istifadə olunur; GraphSAGE əlavə olaraq əlaqələrdən məlumat toplayır. Hazır demo modelləri əvvəlki 135 nömrəli eksperimentin seed 42 versiyalarıdır.</p><details><summary>Slayddakı 0,79 nəticəsi ilə fərqi</summary><p>Slayddakı təxminən 0,79 F1 ayrıca hibrid eksperimentə aiddir: RF-in 165 girişinə GNN-in öyrəndiyi 64 rəqəmlik təsvir əlavə edilir (229 giriş). Orada üç təkrarın ortalaması göstərilir. Buradakı iki kart həmin hibridi göstərmir; seçilən bir əməliyyata bu iki demo modelinin verdiyi risk göstəriciləridir.</p></details></div>')
        with gr.Tabs(elem_id="workspace-tabs"):
            with gr.Tab("Əməliyyatı analiz et",id="analyze"):
                gr.HTML('<div class="section-heading"><div><span class="eyebrow">ƏMƏLİYYATI ARAŞDIRIN</span><h2>Seçin. Analiz edin. Yoxlayın.</h2>'
                        '<p>İki modelin eyni əməliyyat üçün əlavə yoxlama təklif edib-etmədiyini görün.</p></div><span class="section-step">01 / ANALİZ</span></div>'
                        '<div class="workflow-guide" aria-label="İş prosesi"><span><b>1</b> Əməliyyat seçin</span><span><b>2</b> Nəticəyə və əlaqələrə baxın</span><span><b>3</b> Yoxlama növbəsində qeyd edin</span></div>')
                with gr.Row(equal_height=False,elem_id="analysis-layout"):
                    with gr.Column(scale=4,min_width=285,elem_id="lookup-panel"):
                        gr.HTML('<div class="panel-heading"><span class="panel-number">01</span><h3>Əməliyyat tapın</h3></div>')
                        tx_id = gr.Dropdown(choices=samples,value=samples[0] if samples else None,allow_custom_value=True,
                                            label="Əməliyyat ID-si",info="Siyahıdan nümunə seçin və ya mövcud ID-ni yazın.",elem_id="transaction-id")
                        input_note = gr.Markdown(startup_error or ("Tarixi məlumatdan hazır nümunə seçilib. Başlamaq üçün analiz düyməsinə basın." if samples else
                            "**Başlamaq üçün modelləri qoşun.** Saxlanmış modellər və Elliptic CSV faylları tələb olunur. Onlar olmadan risk göstəricisi hesablanmır."),elem_classes=["input-note"])
                        evaluate_button = gr.Button("Əməliyyatı analiz et →",variant="primary",interactive=bool(runs and samples),elem_id="evaluate-button")
                        gr.HTML('<div class="lookup-method"><span class="method-dot"></span><span>Eyni əməliyyat, iki müstəqil model qiymətləndirməsi.</span></div>')
                        with gr.Accordion("Model seçimi · texniki sazlamalar",open=False,elem_id="model-settings"):
                            run_a = gr.Dropdown(choices=choices,value=first,label="Əsas model / versiya",interactive=bool(runs))
                            run_b = gr.Dropdown(choices=choices,value=second,label="Müqayisə modeli / versiya (istəyə görə)",interactive=bool(runs))
                            gr.Markdown("Düzgün müqayisə üçün eyni göstərici dəstini və təsadüfi başlanğıc dəyərini (seed) seçin.",elem_classes=["small-note"])
                        with gr.Accordion("Nümunələrin seçilməsi",open=False):
                            category = gr.Dropdown(choices=[("Mənbədəki sıra · bütün etiketlər","any"),("Qanuni etiketli nümunələr","licit"),("Qanunsuz etiketli nümunələr","illicit"),("Etiketi naməlum nümunələr","unknown")],
                                                   value="any",label="Nümunə filtri")
                            gr.Markdown("Filtr bazadakı etiketlərdən istifadə edir. İlkin siyahı risk göstəricisinə görə deyil, mənbədəki sıraya görə verilir.",elem_classes=["small-note"])
                    with gr.Column(scale=8,min_width=340,elem_id="results-panel"):
                        with gr.Row(elem_id="results-heading"):
                            gr.HTML('<div class="panel-heading"><span class="panel-number">02</span><h3>Yoxlama tövsiyəsi</h3></div>',scale=8)
                            gr.HTML('<span class="human-review-tag">Son qərarı insan verir</span>',scale=3)
                        receipt = gr.HTML('<div class="receipt-empty">Analiz nəticəsi burada görünəcək</div>')
                        with gr.Row(equal_height=True,elem_id="score-comparison"):
                            card_a = gr.HTML(_empty_score("Əsas model"),elem_classes=["score-column"])
                            card_b = gr.HTML(_empty_score("Müqayisə modeli"),elem_classes=["score-column"])
                        gr.Markdown("**Risk göstəricisi 0–1 arasındadır:** yüksək rəqəm həmin modelin əməliyyatı daha şübhəli qiymətləndirdiyini bildirir. Məsələn, 0,100 “10% qanunsuzdur” demək deyil. Hər model öz yoxlama həddindən istifadə edir. İşarələnmə qanunsuzluğun sübutu deyil; əlavə araşdırma tövsiyəsidir.",elem_classes=["score-disclaimer"])
                        with gr.Accordion("Məlumatda cavab məlumdurmu?",open=False,elem_id="label-check",elem_classes=["truth-panel"]):
                            gr.Markdown("Modelin nəticəsini məlumatdakı əvvəlcədən verilmiş etiketlə müqayisə edin.",elem_classes=["small-note"])
                            with gr.Row():
                                reveal_button = gr.Button("Həqiqi etiketi göstər",interactive=False,size="sm")
                                ground_truth = gr.Textbox(value="Həqiqi etiket gizlidir",label="Bazadakı həqiqi etiket",interactive=False,container=False)
                            gr.Markdown("**Naməlum etiket normal demək deyil.** Belə əməliyyat da risk göstəricisi alır, amma modelin düzgün cavab verib-vermədiyini təsdiqləmək olmur.",elem_classes=["small-note"])
                with gr.Row(elem_id="network-section"):
                    with gr.Column():
                        gr.HTML('<div class="section-heading compact"><div><span class="eyebrow">ƏLAVƏ BAXIŞ</span><h2>Əməliyyat kimlərlə əlaqəlidir?</h2><p>Oxlar vəsaitin bir əməliyyatdan digərinə keçməsini göstərir.</p></div><span class="section-step">03 / ARAŞDIR</span></div>')
                        with gr.Tabs(elem_id="context-tabs"):
                            with gr.Tab("Əməliyyat şəbəkəsi"):
                                graph = gr.HTML(_graph_frame(""))
                                gr.Markdown("**Əlaqə necə müəyyən edilir?** Mənbədə A → B əlaqəsi A əməliyyatının vəsaitinin B əməliyyatında istifadə edildiyini göstərir. Ox məbləğ və ya göstərici oxşarlığına görə çəkilmir. ID-lər müştəri adı deyil, əməliyyat kodudur. Qrafda yalnız birbaşa əlaqələrin bir hissəsi göstərilir; əlaqə özü şübhənin sübutu deyil.",elem_classes=["small-note"])
                            with gr.Tab("Emal addımları"):
                                events = gr.HTML('<div class="trace-empty">Analizi başladanda emal addımları burada qeydə alınacaq.</div>')
                            with gr.Tab("Model nəyə həssasdır?"):
                                gr.Markdown("Bir göstəricinin rəqəmini dəyişsək, model əməliyyatı daha şübhəli qiymətləndirər, yoxsa daha az şübhəli? Bu sınaq RF-in reaksiyasını göstərir; əsl əməliyyatı dəyişmir.",elem_classes=["small-note"])
                                explain_button = gr.Button("Dəyişikliyi yoxla",interactive=False,variant="secondary",elem_id="explain-button")
                                explanation = gr.HTML(_explanation_empty(),elem_id="sensitivity-output")
            with gr.Tab("Yoxlama növbəsi",id="queue"):
                gr.HTML('<div class="section-heading"><div><span class="eyebrow">ANALİTİKİN İŞ SİYAHISI</span><h2>Analiz olunan əməliyyatlar</h2>'
                        '<p>Əvvəlki analizləri burada görün. Araşdırmanı tamamladıqdan sonra halı “Yoxlanılıb” kimi qeyd edin.</p></div><span class="section-step">04 / QEYD ET</span></div>')
                gr.Markdown("Bir sətir bir analizdir. İki model seçilibsə, eyni əməliyyatın iki ayrı qiymətləndirməsi yan-yana görünür. Ən azı bir model işarələyibsə “Əlavə yoxlama” yazılır. Siyahı analiz vaxtına görədir.",elem_classes=["small-note"])
                ledger = gr.Dataframe(headers=QUEUE_HEADERS,value=queue_rows,interactive=False,
                    datatype=["str"] * 7,wrap=True,column_widths=["14%", "9%", "12%", "21%", "21%", "11%", "12%"],elem_id="review-ledger")
                with gr.Row(elem_id="review-controls"):
                    receipt_choice = gr.Dropdown(choices=_case_choices(queue_rows),value=queue_rows[0][0] if queue_rows else None,label="Hal seçin",scale=5)
                    review_button = gr.Button("Yoxlanılmış kimi qeyd et",variant="primary",scale=2,elem_id="mark-reviewed")
                    refresh_history = gr.Button("Növbəni yenilə",variant="secondary",scale=2)
                review_note = gr.Markdown("Yoxlama vəziyyəti analitikin iş qeydidir; modelin qərarını və bazadakı etiketi dəyişmir.",elem_classes=["small-note"])
            with gr.Tab("İş sahəsi haqqında",id="method"):
                gr.HTML('<div class="section-heading"><div><span class="eyebrow">QISA BƏLƏDÇİ</span><h2>Panel nə edir?</h2>'
                        '<p>Model araşdırmaya kömək edir; əməliyyatı bloklamır və hüquqi hökm vermir.</p></div></div>')
                gr.Markdown("""### 1. Seçin və analiz edin
Hazır siyahıdan tarixi əməliyyat seçin. Öyrədilmiş modellər həmin əməliyyat üçün risk göstəricisi hesablayır. Analiz zamanı model yenidən öyrədilmir.

### 2. Tövsiyəni anlayın
Risk göstəricisi modelin saxlanmış həddinə çatırsa, əlavə yoxlama təklif olunur. Məsələn, hədd 0,56 olduqda 0,60 risk göstəricisi işarələnir. Bu, “60% qanunsuzdur” demək deyil. Həddən aşağı risk göstəricisi da təhlükəsizliyə zəmanət vermir.

### 3. Əlaqələrə və məlum etiketə baxın
Qraf vəsaitin əməliyyatlar arasında hərəkətini göstərir. Əlaqə özü qanunsuzluğun sübutu deyil. Məlumatdakı etiket ayrıca açılır; naməlum etiket isə normal hesab olunmur.

### 4. Yoxlamanı qeyd edin
“Yoxlama növbəsi”ndən analiz qeydini seçib “Yoxlanılmış kimi qeyd et” düyməsinə basın. Bu işarə modelin risk göstəricisini və məlumatdakı etiketi dəyişmir.
""",elem_id="method-copy")
                with gr.Accordion("Məlumat, model versiyası və texniki məhdudiyyətlər",open=False,elem_id="method-details"):
                    gr.Markdown("""- Panel Elliptic məlumatının **validation dövründəki 30-34-cü zaman addımlarını** göstərir. Test etiketləri burada açılmır.
- Lokal nümayişdə əvvəlki 135 nömrəli eksperimentdən saxlanmış RF və GraphSAGE versiyaları qoşulub. Bunlar son test cədvəlinin avtomatik yenilənən modeli deyil. Panel həddi seçilmiş modelin öz faylından oxuyur.
- 93 lokal göstərici əməliyyatın öz məlumatıdır. 165 göstəricili variantda 72 hazır qonşuluq xülasəsi də var. Qraf modelləri əlavə olaraq hazırlanmış əlaqələrdən istifadə edir.
- Düzgün müqayisədə göstərici dəsti və seed (təsadüfi başlanğıc) eyni olmalıdır. Model seçimi əsas analiz səhifəsində açılan texniki sazlamalardadır.
- Naməlum etiketlər qrafda iştirak edə bilər, amma nəzarətli təlim itkisinə və düzgünlük metriklərinə daxil edilmir.
- RF göstərici yoxlaması beş göstəricini ayrıca validation medianı ilə əvəz edir. Bu, bütün lokal səbəblərin siyahısı, SHAP və ya səbəb-nəticə sübutu deyil. Göstəricilər anonimdir.
- Bu, canlı bank bağlantısı deyil; ödəniş qəbul etmir, müştərinin şəxsi tarixçəsini qurmur və əməliyyat bloklamır. Analizlər nümayiş serverinin ortaq bazasında saxlanılır; server yenidən başladıqda qeydlər silinə bilər.
""",elem_classes=["small-note"])
        gr.HTML('<footer class="app-footer"><span><strong>KOMANDA 42</strong> &nbsp; Şəbəkə məlumatı kömək edirmi?</span><span>Tarixi məlumatlar · Öyrədilmiş modellər · Analitik yoxlaması</span></footer>')
        refresh_button.click(refresh,inputs=[category,run_a,run_b],outputs=[status,run_a,run_b,tx_id,evaluate_button,input_note,ledger,receipt_choice,summary])
        category.change(choose_samples,inputs=[category],outputs=[tx_id])
        evaluate_button.click(evaluate,inputs=[tx_id,run_a,run_b],outputs=[card_a,card_b,graph,events,receipt,ledger,scored_id,ground_truth,reveal_button,receipt_choice,summary,scored_primary_run,explain_button,explanation],concurrency_limit=1)
        reveal_button.click(reveal,inputs=[scored_id],outputs=[ground_truth])
        review_button.click(review,inputs=[receipt_choice],outputs=[ledger,receipt_choice,summary,review_note])
        refresh_history.click(queue_state,outputs=[ledger,receipt_choice,summary])
        explain_button.click(explain,inputs=[scored_id,scored_primary_run],outputs=[explanation],concurrency_limit=1)
    demo.team42_callbacks = {"refresh":refresh,"evaluate":evaluate,"reveal":reveal,"choose_samples":choose_samples,"review":review,"queue_state":queue_state,"explain":explain}
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",default="runs")
    parser.add_argument("--root",default="data/elliptic")
    parser.add_argument("--db",default="outputs/demo.sqlite")
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--port",type=int,default=int(os.environ.get("PORT", "7860")))
    parser.add_argument("--share",action="store_true",help="Create a temporary public Gradio link")
    args = parser.parse_args()
    from app.service import DemoService
    service = DemoService(runs_dir=args.runs,data_root=args.root,db_path=args.db)
    build_app(service).queue().launch(server_name=args.host,server_port=args.port,share=args.share,css=CSS,footer_links=[],
        theme=gr.themes.Base(primary_hue="emerald",neutral_hue="slate",font=[Font("Segoe UI"),Font("system-ui"),Font("sans-serif")]))


if __name__ == "__main__":
    main()
