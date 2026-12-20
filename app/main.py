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
        "pending": "Analitik baxışı qeyd edilməyib",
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
    """A ranked worklist opens a selected transaction and a concrete next step."""
    if service is None:
        from app.service import DemoService
        service = DemoService()
    runs = service.list_runs()
    first, second = _default_model_pair(runs)

    def history():
        return _queue_rows(service.review_queue())

    def refresh_ranking(sort_model):
        try:
            ranked = service.ranked_transactions(first, second, sort_model, limit=50)
            rows = [[i, r["tx_id"], _number(r["rf"]), _number(r["sage"]),
                     "Əlavə yoxlama" if r["flagged"] else "Model siqnalı yoxdur"]
                    for i, r in enumerate(ranked, 1)]
            model = "RF" if sort_model == "rf" else "GraphSAGE"
            note = (f"**{model} göstəricisinə görə yüksəkdən aşağıya ilk {len(rows)} əməliyyat.** "
                    "Hər əməliyyat bir dəfə göstərilir. Etiketlər sıralamada istifadə olunmur. "
                    "İki modelin balları birləşdirilmir; hər modelin öz həddi var.")
            return rows, note, history()
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
            raise gr.Error(_error_message(error)) from error

    def analyze(tx_id):
        if not tx_id or not str(tx_id).strip():
            raise gr.Error("Siyahıdan əməliyyat seçin və ya mövcud ID-ni yazın.")
        try:
            record = service.analyze(str(tx_id).strip(), [first, second])
            results = {r["run"]: r for r in record["results"]}
            left, right = results[first], results[second]
            flagged = any(r["score"] >= r["threshold"] for r in record["results"])
            title = f'<div class="detail-title"><span class="eyebrow">SEÇİLMİŞ ƏMƏLİYYAT</span><h2>{_escape(record["tx_id"])}</h2></div>'
            if flagged:
                recommendation = '<div class="action-note flagged"><strong>Tövsiyə: əlavə araşdırın</strong><p>Ən azı bir model öz yoxlama həddinə çatıb. Əlaqələrə və mövcud sübutlara baxın; qanunsuzluq barədə yekun qərar verməzdən əvvəl insan yoxlaması aparın.</p></div>'
            else:
                recommendation = '<div class="action-note"><strong>Tövsiyə: model əlavə yoxlama siqnalı vermir</strong><p>Hər iki nəticə öz həddindən aşağıdır. Digər şübhəli məlumat yoxdursa, əvvəlcə işarələnən əməliyyatlara baxın. Bu nəticə əməliyyatın qanuni olduğuna zəmanət deyil.</p></div>'
            return (str(record["tx_id"]), title, _score_card(left, "Əməliyyatın öz göstəriciləri"),
                    _score_card(right, "Göstəricilər və əlaqələr"), recommendation,
                    _graph_frame(record["graph_html"], record["network_details"]),
                    "Etiket gizlidir", record["receipt_id"], gr.update(interactive=True), "", history(), str(record["tx_id"]))
        except (OSError, ValueError, RuntimeError, KeyError, sqlite3.Error) as error:
            raise gr.Error(_error_message(error)) from error

    def select_transaction(rows, event: gr.SelectData):
        if not event.selected:
            return tuple(gr.skip() for _ in range(12))
        row = event.index[0] if isinstance(event.index, (list, tuple)) else event.index
        return analyze(rows[int(row)][1])

    def reveal(tx_id):
        if not tx_id:
            raise gr.Error("Əvvəlcə əməliyyat seçin.")
        return _label_text(service.reveal(tx_id))

    def reviewed(receipt_id):
        if not receipt_id:
            raise gr.Error("Əvvəlcə əməliyyat seçin.")
        service.mark_reviewed(receipt_id)
        return "Analitik baxışı qeyd edildi. Model nəticələri dəyişmir.", history()

    with gr.Blocks(title="Əməliyyat analitikası · Komanda 42") as demo:
        gr.HTML('<header class="app-header"><div class="app-identity"><div class="brand-mark">42</div><div><span class="brand-eyebrow">KOMANDA 42 / ƏMƏLİYYAT ANALİTİKASI</span><h1>Əvvəlcə hansı əməliyyata baxaq?</h1></div></div></header>')
        gr.Markdown("**1. Sıralanmış siyahıya baxın → 2. Bir sətri seçin → 3. Tövsiyəni yoxlayın.**")
        with gr.Row():
            sort_model = gr.Dropdown(choices=[("RF-ə görə", "rf"), ("GraphSAGE-yə görə", "sage")], value="rf", label="Sıralama modeli", scale=3)
            refresh_button = gr.Button("Siyahını yenilə", scale=1)
        ranking_note = gr.Markdown("Əməliyyatların model nəticələri yüklənir…")
        ranking = gr.Dataframe(headers=["Sıra", "Əməliyyat ID-si", "RF göstəricisi", "GraphSAGE göstəricisi", "Tövsiyə"],
                               datatype=["number", "str", "str", "str", "str"], type="array", interactive=False,
                               label="Araşdırma üçün əməliyyatlar · açmaq üçün sətri seçin", elem_id="ranked-transactions", max_height=370)
        with gr.Row():
            tx_id = gr.Textbox(label="Seçilmiş əməliyyat / ID ilə axtarış", placeholder="Siyahıdan seçin və ya mövcud ID-ni yazın", scale=4)
            analyze_button = gr.Button("Əməliyyatı aç", variant="primary", scale=1)
        detail_title = gr.HTML('<div class="detail-title"><h2>Siyahıdan əməliyyat seçin</h2><p>Nəticə, tövsiyə və əlaqələr aşağıda açılacaq.</p></div>')
        recommendation = gr.HTML()
        with gr.Row(equal_height=True):
            card_a = gr.HTML(_empty_score("Random Forest"))
            card_b = gr.HTML(_empty_score("GraphSAGE"))
        gr.Markdown("Risk göstəricisi **0–1** arasındadır; təsdiqlənmiş qanunsuzluq faizi deyil. Yekun qərarı insan verir.", elem_classes=["small-note"])
        with gr.Accordion("Əməliyyatın əlaqələrinə bax", open=False):
            graph = gr.HTML(_graph_frame(""))
            gr.Markdown("Oxlar mənbədəki vəsait axınını göstərir. Əlaqə oxşar göstəricilərə görə yaradılmır və özü qanunsuzluq sübutu deyil.")
        with gr.Row():
            receipt_id = gr.Textbox(visible=False)
            analyzed_id = gr.Textbox(visible=False)
            review_button = gr.Button("Analitik baxışını tamamladım", interactive=False)
            review_note = gr.Markdown()
        with gr.Accordion("Məlumatdakı həqiqi etiketlə müqayisə et", open=False):
            reveal_button = gr.Button("Etiketi göstər")
            ground_truth = gr.Textbox(label="Mənbədəki etiket", interactive=False)
            gr.Markdown("Naməlum etiket normal demək deyil. Etiket sıralama və model balının hesablanmasında istifadə olunmur.")
        with gr.Accordion("Analiz tarixçəsi", open=False):
            ledger = gr.Dataframe(headers=QUEUE_HEADERS, value=[], type="array", interactive=False, elem_id="review-ledger")
            gr.Markdown("Bu siyahı analiz vaxtına görədir. Baxış vəziyyəti modelin yoxlama tövsiyəsindən ayrıdır. Qeydlər nümayiş serverində ortaqdır və yenidən başladıqda silinə bilər.")
        with gr.Accordion("Model və nümayiş haqqında", open=False):
            gr.Markdown("RF və GraphSAGE: **93 öz göstəricisi**, seed 42. GraphSAGE əlavə olaraq real əlaqələrdən istifadə edir. Saxlanmış yoxlama hədləri RF üçün **0,560**, GraphSAGE üçün **0,860**-dır. Yalnız tarixi validation dövrü göstərilir; canlı ödəniş qəbul olunmur. Slayddakı təxminən 0,79 F1 ayrı hibrid eksperimentə aiddir və buradakı fərdi əməliyyat balı ilə eyni deyil.")
        outputs = [tx_id, detail_title, card_a, card_b, recommendation, graph, ground_truth, receipt_id, review_button, review_note, ledger, analyzed_id]
        demo.load(refresh_ranking, inputs=[sort_model], outputs=[ranking, ranking_note, ledger], concurrency_limit=1)
        refresh_button.click(refresh_ranking, inputs=[sort_model], outputs=[ranking, ranking_note, ledger], concurrency_limit=1)
        sort_model.change(refresh_ranking, inputs=[sort_model], outputs=[ranking, ranking_note, ledger], concurrency_limit=1)
        ranking.select(select_transaction, inputs=[ranking], outputs=outputs, concurrency_limit=1, scroll_to_output=True)
        analyze_button.click(analyze, inputs=[tx_id], outputs=outputs, concurrency_limit=1)
        reveal_button.click(reveal, inputs=[analyzed_id], outputs=[ground_truth])
        review_button.click(reviewed, inputs=[receipt_id], outputs=[review_note, ledger])
    demo.team42_callbacks = dict(refresh_ranking=refresh_ranking, analyze=analyze, reveal=reveal, reviewed=reviewed)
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
