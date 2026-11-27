"""Console Gradio de l'application ALPR - Détection de Plaques Tunisiennes & Véhicules Suspects.

Navigation par Top Navbar (Onglets horizontaux modernes), Logo iconique en haut à gauche,
et boutons Actualiser + Thème empilés en haut à droite.
"""

from __future__ import annotations

import html
import os
import sys
import time
from pathlib import Path

import gradio as gr
import httpx
from dotenv import load_dotenv
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from api_client import APIClient

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

SEVERITY_TO_API = {
    "Faible": "low",
    "Moyenne": "medium",
    "Élevée": "high",
    "Critique": "critical",
}
SEVERITY_FROM_API = {value: key for key, value in SEVERITY_TO_API.items()}

STATUS_TO_API = {
    "Acquitter": "acknowledged",
    "Confirmer": "confirmed",
    "Classer en faux positif": "false_positive",
}
STATUS_FROM_API = {
    "new": "Nouvelle",
    "acknowledged": "Acquittée",
    "confirmed": "Confirmée",
    "false_positive": "Faux positif",
}

VEHICLE_STATUS = {
    "suspect": "⚠️ VÉHICULE SUSPECT SIGNALÉ",
    "ok": "Plaque tunisienne valide",
    "low_confidence": "Lecture OCR faible confiance",
    "unreadable": "Plaque non conforme",
    "no_plate": "Aucune plaque détectée",
}

CSS = (Path(__file__).resolve().parent / "assets" / "gradio.css").read_text(encoding="utf-8")

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.slate,
).set(
    body_background_fill="#F8FAFC",
    body_background_fill_dark="#0B0F19",
    body_text_color="#0F172A",
    body_text_color_dark="#F9FAFB",
    body_text_color_subdued="#475569",
    body_text_color_subdued_dark="#9CA3AF",
    background_fill_primary="#FFFFFF",
    background_fill_primary_dark="#111827",
    background_fill_secondary="#F1F5F9",
    background_fill_secondary_dark="#1F2937",
    block_background_fill="#FFFFFF",
    block_background_fill_dark="#111827",
    block_border_color="#E2E8F0",
    block_border_color_dark="#374151",
    button_primary_background_fill="#1E40AF",
    button_primary_background_fill_dark="#3B82F6",
    button_primary_text_color="#FFFFFF",
)

THEME_JS = """
(mode) => {
  window.__cvisionThemeMode = mode || "Système";
  const apply = () => {
    const systemDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    const selected = window.__cvisionThemeMode || "Système";
    const dark = selected === "Sombre" || (selected === "Système" && systemDark);
    [document.documentElement, document.body].forEach((element) => {
      element.classList.toggle("dark", dark);
      element.classList.toggle("light", !dark);
    });
  };
  apply();
  if (!window.__cvisionThemeListener) {
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", apply);
    window.__cvisionThemeListener = true;
  }
  return [];
}
"""


def _client() -> APIClient:
    return APIClient()


def _paths(files) -> list[Path]:
    if not files:
        return []
    items = files if isinstance(files, list) else [files]
    found: list[Path] = []
    for item in items:
        raw = item if isinstance(item, str) else getattr(item, "name", "")
        if raw:
            found.append(Path(raw))
    return found


def _image_from(client: APIClient, path: str | None) -> Image.Image | None:
    if not path:
        return None
    try:
        from io import BytesIO
        return Image.open(BytesIO(client.download(path))).convert("RGB")
    except Exception:
        return None


def probe() -> str:
    try:
        payload = _client().health()
    except (httpx.HTTPError, OSError, RuntimeError) as exc:
        message = html.escape(str(exc))
        return (
            "<div class='status offline'>"
            "<strong>Backend API Injoignable</strong>"
            f"<p>{message}</p></div>"
        )
    online = payload.get("status") == "ok"
    mode_text = (
        "⚠️ Mode Mock"
        if payload.get("mock_models")
        else "✅ YOLOv8 Réel (Véhicules & Plaques)"
    )
    backend_ocr = html.escape(str(payload.get("ocr_backend") or "Tesseract ara+eng"))
    device = html.escape(str(payload.get("device") or "CPU"))

    return (
        f"<div class='status ok'>"
        f"<strong>Système Opérationnel ({device})</strong> — {mode_text} | Moteur : <strong>{backend_ocr}</strong> | Formats tunisiens : <em>Standard تونس, TU/TUN, RS (ن ت), Étatique, Diplomatique, IT, Motos</em>"
        f"</div>"
    )


def _vehicle_card(vehicle: dict) -> str:
    status_raw = vehicle.get("status", "")
    status_label = VEHICLE_STATUS.get(status_raw, status_raw)
    plate = vehicle.get("plate") or {}
    ocr = plate.get("ocr") or {}
    match = vehicle.get("match") or plate.get("match") or {}

    plate_text = html.escape(str(ocr.get("text") or "—"))
    profile = html.escape(str(ocr.get("matched_profile") or "aucun profil"))
    confidence = float(vehicle.get("confidence") or 0)
    ocr_confidence = float(ocr.get("confidence") or 0)
    variant = html.escape(str(ocr.get("variant") or "standard"))
    class_name = html.escape(str(vehicle.get("class") or "véhicule").upper())
    veh_id = vehicle.get("id", 0) + 1

    badge_class = "badge-neutral"
    if status_raw == "suspect":
        badge_class = "badge-suspect"
    elif status_raw == "ok":
        badge_class = "badge-ok"
    elif status_raw in {"low_confidence", "unreadable"}:
        badge_class = "badge-warning"

    plate_box_html = ""
    if plate_text and plate_text != "—":
        plate_box_html = f"<div class='plate-display'>{plate_text}</div>"

    card = (
        f"<article class='finding'>"
        f"<div class='finding-header'>"
        f"<span class='finding-title'>🚗 Véhicule #{veh_id} — {class_name}</span>"
        f"<span class='badge {badge_class}'>{html.escape(status_label)}</span>"
        f"</div>"
        f"{plate_box_html}"
        f"<dl>"
        f"<dt>Confiance Détection Véhicule</dt><dd>{confidence:.1%}</dd>"
        f"<dt>Plaque d'immatriculation lue</dt><dd><strong>{plate_text}</strong></dd>"
        f"<dt>Confiance Lecture OCR</dt><dd>{ocr_confidence:.1%}</dd>"
        f"<dt>Profil Tunisien Validé</dt><dd><code>{profile}</code></dd>"
        f"<dt>Variante de Prétraitement</dt><dd>{variant}</dd>"
        f"</dl>"
        f"</article>"
    )

    if not match.get("is_suspect"):
        return card

    severity = SEVERITY_FROM_API.get(match.get("severity"), match.get("severity") or "Moyenne")
    match_kind = "Correspondance exacte" if match.get("match_type") == "exact" else f"Correspondance approximative (Distance {match.get('distance', 1)})"

    alert_banner = (
        "<section class='alert-band' role='alert'>"
        f"<h3>🚨 VÉHICULE SUSPECT IDENTIFIÉ — MATCH WATCHLIST</h3>"
        f"<p>Ce véhicule figure sur la liste des véhicules recherchés / surveillés.</p>"
        "<dl>"
        f"<dt>Plaque lue sur l'image</dt><dd><strong>{plate_text}</strong></dd>"
        f"<dt>Plaque enregistrée (Référence)</dt><dd><strong>{html.escape(str(match.get('matched_plate') or '—'))}</strong></dd>"
        f"<dt>Type de Correspondance</dt><dd>{match_kind}</dd>"
        f"<dt>Niveau de Sévérité</dt><dd><span class='badge badge-suspect'>{html.escape(str(severity))}</span></dd>"
        f"<dt>Motif du Signalement</dt><dd><strong>{html.escape(str(match.get('reason') or 'Véhicule signalé'))}</strong></dd>"
        "</dl>"
        "</section>"
    )
    return alert_banner + card


def _report(name: str, result: dict) -> str:
    timings = result.get("timings_ms") or {}
    vehicles = result.get("vehicles") or []
    total_vehicles = len(vehicles)
    suspects = sum(1 for v in vehicles if v.get("status") == "suspect" or (v.get("match") or {}).get("is_suspect"))

    timing_badges = " ".join(
        f"<span class='badge badge-neutral'>{html.escape(k)}: {v}ms</span>" for k, v in timings.items()
    )

    cards = "".join(_vehicle_card(v) for v in vehicles) or (
        "<p class='quiet'>Aucun véhicule détecté sur cette prise de vue.</p>"
    )

    summary_class = "badge-suspect" if suspects > 0 else "badge-ok"
    summary_text = f"🚨 {suspects} SUSPECT(S) DÉTECTÉ(S)" if suspects > 0 else "✅ AUCUN VÉHICULE SUSPECT"

    return (
        f"<div style='margin-top: 1rem;'>"
        f"<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom: 0.5rem;'>"
        f"<h3>📷 Résultat : {html.escape(name)}</h3>"
        f"<span class='badge {summary_class}'>{summary_text} ({total_vehicles} véhicule(s))</span>"
        f"</div>"
        f"<div style='margin-bottom: 0.75rem;'>{timing_badges}</div>"
        f"{cards}"
        f"</div>"
    )


def analyze_images(files, vehicle_conf: float, plate_conf: float, enhance: bool, pipeline_mode: str):
    paths = _paths(files)
    if not paths:
        raise gr.Error("Veuillez sélectionner au moins une photographie à analyser.")
    client = _client()
    annotated: list[Image.Image] = []
    crops: list[Image.Image] = []
    sections: list[str] = []
    skip_vehicle = (pipeline_mode == "🔍 Détection Plaque → OCR  (vue rapprochée)")

    try:
        for path in paths:
            result = client.post_image(
                path.read_bytes(),
                path.name,
                vehicle_conf=float(vehicle_conf),
                plate_conf=float(plate_conf),
                enhance=bool(enhance),
                skip_vehicle_detection=skip_vehicle,
            )
            image = _image_from(client, result.get("annotated_image_url"))
            if image is not None:
                annotated.append(image)
            for vehicle in result.get("vehicles") or []:
                plate = vehicle.get("plate") or {}
                crop = _image_from(client, plate.get("crop_url"))
                if crop is not None:
                    crops.append(crop)
            sections.append(_report(path.name, result))
    except Exception as exc:
        raise gr.Error(f"Erreur d'analyse : {exc}") from exc

    return annotated, crops, "".join(sections)


def analyze_video(video, interval_seconds: float, annotate: bool):
    paths = _paths(video)
    if not paths:
        raise gr.Error("Veuillez importer une séquence vidéo valide.")
    client = _client()

    try:
        created = client.post_video(
            str(paths[0]),
            annotate_video=bool(annotate),
            interval_seconds=float(interval_seconds),
        )
    except Exception as exc:
        raise gr.Error(f"Impossible d'initier le traitement vidéo : {exc}") from exc

    job_id = created["job_id"]

    while True:
        try:
            state = client.get_job(job_id)
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

        progress = float(state.get("progress") or 0)
        alerts = state.get("live_alerts") or []
        summary = state.get("summary") or {}
        duration = summary.get("duration_seconds", 0.0)
        sampled = summary.get("total_frames_sampled", 0)
        suspects_count = len(alerts)

        # --- Build frames gallery images list ---
        sampled_frames = state.get("sampled_frames") or []
        frame_images: list[tuple[Image.Image, str]] = []
        for sf in sampled_frames:
            img = _image_from(client, sf.get("frame_url"))
            if img is not None:
                label = sf.get("timecode", "")
                n_veh = sf.get("vehicles_count", 0)
                suspect_flag = "🚨 SUSPECT" if sf.get("has_suspect") else f"🚗 {n_veh} véh."
                frame_images.append((img, f"{label} — {suspect_flag}"))

        if alerts:
            rows = "".join(
                f"<div class='alert-band' style='margin: 0.4rem 0; padding: 0.6rem 0.9rem;'>"
                f"<strong>🚨 ALERTE TEMPS RÉEL (Timecode : {html.escape(str(item.get('timecode') or ''))})</strong><br/>"
                f"Plaque : <span class='plate-display' style='font-size:1.05rem; padding: 0.15rem 0.5rem;'>{html.escape(str(item.get('plate_read') or '—'))}</span> "
                f"— Référence : <strong>{html.escape(str(item.get('plate_matched') or '—'))}</strong> "
                f"— Sévérité : <span class='badge badge-suspect'>{html.escape(str(SEVERITY_FROM_API.get(item.get('severity'), item.get('severity') or '')))}</span><br/>"
                f"Motif : <em>{html.escape(str(item.get('reason') or ''))}</em>"
                f"</div>"
                for item in alerts
            )
            live_panel = f"<div style='margin-top: 0.75rem;'>{rows}</div>"
        else:
            live_panel = "<p class='quiet'>Aucune correspondance suspecte relevée pour l'instant.</p>"

        annotated_link = ""
        annotated_url = state.get("annotated_video_url")
        if annotated_url:
            href = html.escape(client.file_url(annotated_url))
            annotated_link = (
                f"<div style='margin-top:0.75rem; padding: 0.75rem; background: var(--cv-panel); border-radius: 6px; border: 1px solid var(--cv-border);'>"
                f"<strong>Vidéo annotée générée :</strong> <a href='{href}' target='_blank' style='color: var(--cv-primary); font-weight:700;'>Télécharger la séquence annotée</a>"
                f"</div>"
            )

        failed = state.get("status") == "failed"
        title = "❌ Traitement interrompu" if failed else "⏳ Traitement Vidéo en cours..."
        if state.get("status") == "done":
            title = "✅ Analyse Vidéo terminée avec succès"

        report = (
            f"<div class='finding'>"
            f"<h3>{title}</h3>"
            f"<p>Progression : <strong>{progress:.0%}</strong> | Échantillonnage : <strong>1 image/{interval_seconds}s</strong> | Durée : <strong>{duration}s</strong> | Images testées : <strong>{sampled}</strong> | Suspects : <strong>{suspects_count}</strong></p>"
            f"<h4>Signalements en direct ({suspects_count})</h4>"
            f"{live_panel}"
            f"{annotated_link}"
            f"</div>"
        )
        yield report, frame_images

        if state.get("status") in {"done", "failed"}:
            break
        time.sleep(1.2)


def load_watchlist():
    try:
        rows = _client().watchlist()
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    table = [
        [
            row["id"],
            row.get("plate_display") or row.get("plate"),
            SEVERITY_FROM_API.get(row.get("severity"), row.get("severity")),
            row.get("reason") or "",
            "Active" if row.get("active") else "Inactive",
            row.get("notes") or "",
        ]
        for row in rows
    ]
    return table, f"📋 {len(table)} véhicule(s) enregistré(s) dans la liste de surveillance."


def add_watch(plate: str, reason: str, severity: str, notes: str):
    if not plate.strip():
        raise gr.Error("Veuillez indiquer le matricule de la plaque à surveiller.")
    try:
        _client().add_watch(plate.strip(), reason.strip(), SEVERITY_TO_API[severity], notes.strip())
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    table, note = load_watchlist()
    return table, f"✅ Véhicule ajouté avec succès ! {note}"


def add_preset_suspects():
    presets = [
        ("180تونس4567", "Véhicule recherché - Vol de voiture", "Critique", "Signalement police judiciaire"),
        ("RS123456", "Défaut d'immatriculation douanière", "Élevée", "Contrôle frontalier"),
        ("01-12345", "Usage non autorisé véhicule de fonction", "Moyenne", "Parc automobile de l'État"),
        ("12CD3456", "Immatriculation consulaire sous enquête", "Faible", "Vérification protocole"),
    ]
    client = _client()
    for p, r, s, n in presets:
        try:
            client.add_watch(p, r, SEVERITY_TO_API[s], n)
        except Exception:
            pass
    return load_watchlist()


def remove_watch(item_id: float):
    try:
        _client().delete_watch(int(item_id))
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    table, note = load_watchlist()
    return table, f"Entrée supprimée. {note}"


def load_alerts():
    try:
        rows = _client().alerts()
        unread = _client().get("/api/v1/alerts/unread-count")
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    table = [
        [
            row["id"],
            STATUS_FROM_API.get(row.get("status"), row.get("status")),
            row.get("plate_read"),
            row.get("plate_matched"),
            SEVERITY_FROM_API.get(row.get("severity"), row.get("severity")),
            "Exacte" if row.get("match_type") == "exact" else "Approximative",
            row.get("source"),
            row.get("timecode") or "",
            row.get("reason") or "",
        ]
        for row in rows
    ]
    count = unread.get("count", 0)
    note = f"⚠️ {count} correspondance(s) non acquittée(s) en attente d'arbitrage opérateur (sur {len(table)} au total)."
    return table, note


def review_alert(alert_id: float, decision: str):
    try:
        _client().set_alert_status(int(alert_id), STATUS_TO_API[decision])
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    table, note = load_alerts()
    return table, f"Décision enregistrée avec succès. {note}"


def build() -> gr.Blocks:
    with gr.Blocks(title="CVision ALPR | Détection de Plaques Tunisiennes") as demo:

        # ----------------------------------------------------
        # 1. TOP HEADER: ICONIC LOGO (LEFT) & VERTICAL CONTROLS (RIGHT)
        # ----------------------------------------------------
        with gr.Row():
            # Iconic Brand Name on Top-Left
            with gr.Column(scale=5):
                gr.HTML(
                    "<div class='cv-brand'>"
                    "<span class='cv-logo-icon'>⚡</span>"
                    "<div>"
                    "<span class='cv-brand-name'>CVision ALPR</span>"
                    "<span class='cv-brand-tag'>Tunisie 🇹🇳</span>"
                    "</div>"
                    "</div>"
                )

            # Refresh Button and Theme Selector stacked under each other on Top-Right
            with gr.Column(scale=1, min_width=170):
                refresh_status = gr.Button("🔄 Actualiser l'état", size="sm", variant="secondary")
                appearance = gr.Dropdown(
                    choices=["Système", "Clair", "Sombre"],
                    value="Système",
                    label="Thème",
                    elem_id="appearance-mode",
                )

        # Compact live status bar
        status = gr.HTML("<div class='status ok'><strong>Connexion en cours...</strong></div>")

        refresh_status.click(probe, inputs=None, outputs=status, show_progress="hidden")
        appearance.change(fn=None, inputs=appearance, outputs=None, js=THEME_JS, show_progress="hidden")

        # ----------------------------------------------------
        # 2. TOP NAVBAR TABS (MODERN HORIZONTAL PILLS)
        # ----------------------------------------------------
        with gr.Tabs(elem_classes=["main-navbar-tabs"]):

            # TAB 1: IMAGE DETECTION
            with gr.Tab("📸 Analyse par Image"):
                gr.Markdown("### Détection & Analyse de Plaques sur Photos")
                with gr.Row():
                    with gr.Column(scale=3):
                        images = gr.File(
                            label="Sélectionner ou déposer des photographies (JPG, PNG, WEBP)",
                            file_count="multiple",
                            file_types=[".jpg", ".jpeg", ".png", ".webp"],
                        )
                    with gr.Column(scale=2):
                        with gr.Accordion("⚙️ Paramètres de Détection", open=True):
                            pipeline_mode = gr.Radio(
                                choices=[
                                    "🚗 Véhicule → Plaque → OCR  (vue normale)",
                                    "🔍 Détection Plaque → OCR  (vue rapprochée)",
                                ],
                                value="🚗 Véhicule → Plaque → OCR  (vue normale)",
                                label="Mode du pipeline de détection",
                                info="Vue normale : détecte d'abord les véhicules. Vue rapprochée : cherche directement la plaque (utile pour les photos en gros plan).",
                            )
                            vehicle_conf = gr.Slider(0.10, 0.90, value=0.25, step=0.05, label="Seuil Détection Véhicule (YOLO)")
                            plate_conf = gr.Slider(0.10, 0.90, value=0.20, step=0.05, label="Seuil Détection Plaque (YOLO)")
                            enhance = gr.Checkbox(value=True, label="Amélioration adaptative globale (Bilatéral, Gamma, CLAHE)")
                            run_images = gr.Button("🚀 Analyser les Photographies", variant="primary")

                with gr.Row():
                    annotated = gr.Gallery(label="Visualisation Annotée (Véhicules & Plaques)", columns=2, height=420, object_fit="contain")
                    crops = gr.Gallery(label="Recadrages des Plaques Détectées", columns=3, height=220, object_fit="contain")

                image_report = gr.HTML(elem_id="image-analysis-report")

                run_images.click(
                    analyze_images,
                    inputs=[images, vehicle_conf, plate_conf, enhance, pipeline_mode],
                    outputs=[annotated, crops, image_report],
                )

            # TAB 2: VIDEO DETECTION
            with gr.Tab("🎥 Analyse Vidéo"):
                gr.Markdown("### Surveillance Vidéo par Échantillonnage Temporel")
                with gr.Row():
                    with gr.Column(scale=3):
                        video = gr.File(label="Fichier vidéo (MP4, AVI, MOV, WEBM — Max 50 Mo)", file_types=[".mp4", ".avi", ".mov", ".mkv", ".webm"])
                    with gr.Column(scale=2):
                        with gr.Accordion("⚙️ Échantillonnage Temporel (1 frame chaque N sec)", open=True):
                            interval_sec = gr.Slider(
                                0.5, 5.0, value=1.0, step=0.5,
                                label="Fréquence d'échantillonnage (Prendre 1 frame toutes les N secondes)",
                                info="Exemple : 1.0s = dans une vidéo de 10s, teste exactement 1 frame par seconde."
                            )
                            annotate_vid = gr.Checkbox(value=False, label="Générer la vidéo annotée finale (plus lent)")
                            run_video = gr.Button("▶️ Démarrer la Surveillance Vidéo", variant="primary")

                video_report = gr.HTML(elem_id="video-analysis-report")

                gr.Markdown("#### 🖼️ Frames Extraites & Analysées")
                video_frames = gr.Gallery(
                    label="Frames échantillonnées (annotées avec les détections)",
                    columns=4,
                    height=360,
                    object_fit="contain",
                    show_label=True,
                    elem_id="video-frames-gallery",
                )

                run_video.click(
                    analyze_video,
                    inputs=[video, interval_sec, annotate_vid],
                    outputs=[video_report, video_frames],
                )

            # TAB 3: WATCHLIST
            with gr.Tab("🛡️ Liste de Surveillance"):
                gr.Markdown("### Registre des Véhicules Suspects & Signalés")
                watch_note = gr.Markdown()
                watch_table = gr.Dataframe(
                    headers=["Identifiant", "Matricule", "Sévérité", "Motif de recherche", "Statut", "Remarques"],
                    datatype=["number", "str", "str", "str", "str", "str"],
                    interactive=False,
                    label="Plaques sous surveillance active",
                )
                with gr.Row():
                    reload_watch = gr.Button("🔄 Actualiser le registre")
                    btn_presets = gr.Button("⚡ Charger un lot de test (Démonstration)", variant="secondary")

                with gr.Row():
                    plate = gr.Textbox(label="Matricule de la plaque", placeholder="Ex. 180تونس4567 ou RS123456 ou 01-12345")
                    reason = gr.Textbox(label="Motif du signalement", placeholder="Ex. Véhicule volé / Enquête judiciaire")
                with gr.Row():
                    severity = gr.Dropdown(list(SEVERITY_TO_API), value="Moyenne", label="Niveau de criticité / Sévérité")
                    notes = gr.Textbox(label="Notes complémentaires de contexte", placeholder="Ex. Signalé région Grand Tunis")

                add = gr.Button("➕ Ajouter le véhicule à la liste", variant="primary")

                with gr.Row():
                    remove_id = gr.Number(label="Identifiant du véhicule à retirer", precision=0)
                    remove = gr.Button("🗑️ Supprimer de la liste")

                reload_watch.click(load_watchlist, inputs=None, outputs=[watch_table, watch_note])
                btn_presets.click(add_preset_suspects, inputs=None, outputs=[watch_table, watch_note])
                add.click(
                    add_watch,
                    inputs=[plate, reason, severity, notes],
                    outputs=[watch_table, watch_note],
                )
                remove.click(remove_watch, inputs=[remove_id], outputs=[watch_table, watch_note])

            # TAB 4: ALERTS REVIEW
            with gr.Tab("📑 Journal des Alertes"):
                gr.Markdown("### Arbitrage & Revue Opérateur des Alertes")
                alert_note = gr.Markdown()
                alert_table = gr.Dataframe(
                    headers=[
                        "ID Alerte",
                        "Décision Opérateur",
                        "Plaque Détectée",
                        "Matricule Référence",
                        "Sévérité",
                        "Type de Match",
                        "Source",
                        "Horodatage",
                        "Motif",
                    ],
                    datatype=["number", "str", "str", "str", "str", "str", "str", "str", "str"],
                    interactive=False,
                    label="Journal des correspondances détectées",
                )
                reload_alerts = gr.Button("🔄 Actualiser le journal d'alertes")

                with gr.Row():
                    alert_id = gr.Number(label="Identifiant de l'alerte à traiter", precision=0)
                    decision = gr.Dropdown(list(STATUS_TO_API), value="Confirmer", label="Décision de l'opérateur")
                    review = gr.Button("💾 Enregistrer la décision", variant="primary")

                reload_alerts.click(load_alerts, inputs=None, outputs=[alert_table, alert_note])
                review.click(
                    review_alert,
                    inputs=[alert_id, decision],
                    outputs=[alert_table, alert_note],
                )

            # TAB 5: ARCHITECTURE DIAGNOSTIC
            with gr.Tab("🔬 Architecture & Diagnostic"):
                gr.Markdown("### Architecture Technique en Cascade à 3 Niveaux")
                gr.HTML(
                    "<div class='finding'>"
                    "<h4>Description Technique des Modules</h4>"
                    "<div class='pipeline-step-card'>"
                    "<div class='pipeline-step-title'>Étape 1 : Détection des Véhicules (YOLOv8)</div>"
                    "<p>Modèle YOLOv8 détectant les véhicules dans l'image globale après amélioration d'image (Filtre bilatéral + Gamma adaptatif + CLAHE + Unsharp Mask).</p>"
                    "</div>"
                    "<div class='pipeline-step-card'>"
                    "<div class='pipeline-step-title'>Étape 2 : Détection des Plaques (YOLOv8)</div>"
                    "<p>Recadrage de chaque véhicule depuis l'image source originale avec marge (padding 5%), puis localisation précise de la plaque d'immatriculation.</p>"
                    "</div>"
                    "<div class='pipeline-step-card'>"
                    "<div class='pipeline-step-title'>Étape 3 : Prétraitement Adaptatif Multi-Variantes</div>"
                    "<p>Mise à l'échelle cubique, débruitage bilatéral, CLAHE et <strong>inversion de polarité adaptative</strong> pour les plaques tunisiennes à fond noir.</p>"
                    "</div>"
                    "<div class='pipeline-step-card'>"
                    "<div class='pipeline-step-title'>Étape 4 : Moteur OCR Bilingue Arabe / Anglais (Tesseract)</div>"
                    "<p>Reconnaissance optique configurée en <code>ara+eng</code>. Détection du mot <strong>تونس</strong> et extraction fine des blocs numériques gauche et droite.</p>"
                    "</div>"
                    "<div class='pipeline-step-card'>"
                    "<div class='pipeline-step-title'>Étape 5 : Normalisation & Validation des 10 Formats Tunisiens</div>"
                    "<p>Validation par expressions régulières (Standard تونس, TU/TUN, RS / ن ت, Étatique, Diplomatique, IT, Motos).</p>"
                    "</div>"
                    "<div class='pipeline-step-card'>"
                    "<div class='pipeline-step-title'>Étape 6 : Comparaison Watchlist & Détection de Suspects</div>"
                    "<p>Matching exact et approximatif par Distance de Levenshtein (RapidFuzz), création d'alertes instantanées et timecodées.</p>"
                    "</div>"
                    "</div>"
                )

        demo.load(probe, inputs=None, outputs=status, show_progress="hidden")
        demo.load(load_watchlist, inputs=None, outputs=[watch_table, watch_note], show_progress="hidden")
        demo.load(load_alerts, inputs=None, outputs=[alert_table, alert_note], show_progress="hidden")
        demo.load(fn=None, inputs=appearance, outputs=None, js=THEME_JS, show_progress="hidden")

    return demo


if __name__ == "__main__":
    build().queue().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        show_error=True,
        theme=THEME,
        css=CSS,
    )
