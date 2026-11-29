"""Console opérateur ALPR : détection des véhicules signalés (plaques tunisiennes).

Interface destinée aux agents de police et de la garde nationale : analyse d'images et de vidéos,
liste de surveillance, journal des alertes et description technique du pipeline.
"""

from __future__ import annotations

import base64
import html
import os
import re
import sys
import time
from io import BytesIO
from pathlib import Path

import gradio as gr
import httpx
from dotenv import load_dotenv
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from api_client import APIClient

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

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
    "Faux positif": "false_positive",
}
STATUS_FROM_API = {
    "new": "Nouvelle",
    "acknowledged": "Acquittée",
    "confirmed": "Confirmée",
    "false_positive": "Faux positif",
}

VEHICLE_STATUS = {
    "suspect": ("Véhicule signalé", "badge-suspect"),
    "ok": ("Plaque valide", "badge-ok"),
    "low_confidence": ("Lecture incertaine", "badge-warning"),
    "unreadable": ("Plaque non conforme", "badge-warning"),
    "no_plate": ("Plaque non détectée", "badge-neutral"),
}

VEHICLE_CLASS = {
    "car": "Voiture",
    "bus": "Bus",
    "van": "Fourgon",
    "plaque_directe": "Plaque (plan rapproché)",
}

TIMING_LABELS = {
    "enhance_global": "Prétraitement",
    "vehicle_det": "Détection véhicules",
    "plate_det": "Détection plaques",
    "enhance_plate": "Prétraitement plaques",
    "ocr": "OCR",
    "total": "Total",
}

ALERT_SOURCE = {"image": "Image", "video": "Vidéo"}

MODE_WIDE = "Plan large (véhicule, puis plaque)"
MODE_CLOSE = "Plan rapproché (plaque directe)"

CSS = (Path(__file__).resolve().parent / "assets" / "gradio.css").read_text(encoding="utf-8")

# Sirène jouée automatiquement à chaque nouvelle alerte (véhicule de la liste de surveillance).
ALERT_SOUND_PATH = Path(os.getenv("ALERT_SOUND_PATH", str(ROOT / "data" / "audio" / "Police Siren Sound Effect.mp3")))
LOGO_PATH = Path(os.getenv("LOGO_PATH", str(ROOT / "data" / "name" / "name.jpg")))
_alert_sound_uri: str | None = None
_alert_sound_counter = 0

TRASH_ICON = (
    "<svg viewBox='0 0 24 24' width='18' height='18' aria-hidden='true' fill='none' stroke='currentColor' "
    "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
    "<path d='M3 6h18'/><path d='M8 6V4h8v2'/><path d='M19 6l-1 14H6L5 6'/>"
    "<path d='M10 11v6'/><path d='M14 11v6'/></svg>"
)

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.slate,
).set(
    body_background_fill="#F4F6F9",
    body_background_fill_dark="#0B1220",
    body_text_color="#0F172A",
    body_text_color_dark="#E5E7EB",
    body_text_color_subdued="#475569",
    body_text_color_subdued_dark="#9CA3AF",
    background_fill_primary="#FFFFFF",
    background_fill_primary_dark="#111A2C",
    background_fill_secondary="#EEF1F5",
    background_fill_secondary_dark="#1A2438",
    block_background_fill="#FFFFFF",
    block_background_fill_dark="#111A2C",
    block_border_color="#D9DEE5",
    block_border_color_dark="#2A3550",
    button_primary_background_fill="#0B2545",
    button_primary_background_fill_dark="#1D4E89",
    button_primary_text_color="#FFFFFF",
)

THEME_JS = """
(mode) => {
  window.__alprThemeMode = mode || "Système";
  const apply = () => {
    const systemDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    const selected = window.__alprThemeMode || "Système";
    const dark = selected === "Sombre" || (selected === "Système" && systemDark);
    [document.documentElement, document.body].forEach((element) => {
      element.classList.toggle("dark", dark);
      element.classList.toggle("light", !dark);
    });
  };
  apply();
  if (!window.__alprThemeListener) {
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", apply);
    window.__alprThemeListener = true;
  }
  return [];
}
"""

# Clic sur une corbeille de la liste de surveillance : confirmation, puis transmission de
# l'identifiant au champ caché et déclenchement du bouton caché (suppression côté serveur).
WATCHLIST_JS = """
element.addEventListener('click', (event) => {
  const button = event.target.closest('.wl-del');
  if (!button) return;
  if (!window.confirm('Retirer le véhicule ' + button.dataset.plate + ' de la liste de surveillance ?')) return;
  const holder = document.getElementById('wl-delete-id');
  const field = holder && holder.querySelector('textarea, input');
  const trigger = document.getElementById('wl-delete-btn');
  if (!field || !trigger) return;
  field.value = button.dataset.id;
  field.dispatchEvent(new Event('input', { bubbles: true }));
  setTimeout(() => trigger.click(), 60);
});
"""


_STD_PLATE = re.compile(r"^\s*(\d{1,3})\s*تونس\s*(\d{1,4})\s*$")


def display_plate(text) -> str:
    """Affiche une plaque standard comme sur la plaque physique : « 153 تونس 8783 ».

    Le texte canonique « 153تونس8783 » est réordonné par l'algorithme bidi du navigateur
    (les chiffres collés au mot arabe passent à droite). On isole donc l'ensemble en LTR
    (LRI … PDI) et le mot تونس en RTL (RLI … PDI).
    """
    value = str(text or "").strip()
    match = _STD_PLATE.match(value)
    if not match:
        return value
    return f"\u2066{match.group(1)} \u2067تونس\u2069 {match.group(2)}\u2069"


def _pct(value) -> str:
    return f"{float(value or 0):.1%}".replace(".", ",")


def _severity_badge(severity_api) -> str:
    label = SEVERITY_FROM_API.get(severity_api, severity_api or "—")
    return f"<span class='badge sev-{html.escape(str(severity_api or 'none'))}'>{html.escape(str(label))}</span>"


def _logo_html() -> str:
    """Logo de l'application : l'image fournie (texte noir sur fond blanc) est rendue transparente,
    puis intégrée en data URI ; en thème sombre, le CSS l'inverse en blanc."""
    try:
        gray = Image.open(LOGO_PATH).convert("L")
        gray.thumbnail((1200, 160))
        alpha = gray.point(lambda v: max(0, min(255, int((255 - v) * 1.25))))
        logo = Image.new("RGBA", gray.size, (0, 0, 0, 0))
        logo.putalpha(alpha)
        buffer = BytesIO()
        logo.save(buffer, format="PNG")
        uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"<img class='brand-logo' src='{uri}' alt='دق عليك حرس'/>"
    except OSError:
        return "<span class='brand-fallback'>ALPR</span>"


def alert_sound_html() -> str:
    """Élément <audio autoplay> de la sirène, intégré en data URI (aucun fichier à servir).

    Chaque appel produit un HTML différent (compteur) : Gradio remplace l'élément et la sirène
    repart du début, même si deux alertes se suivent.
    """
    global _alert_sound_uri, _alert_sound_counter
    if _alert_sound_uri is None:
        try:
            _alert_sound_uri = "data:audio/mpeg;base64," + base64.b64encode(ALERT_SOUND_PATH.read_bytes()).decode("ascii")
        except OSError:
            _alert_sound_uri = ""
    if not _alert_sound_uri:
        return ""
    _alert_sound_counter += 1
    return f"<audio autoplay data-alert='{_alert_sound_counter}' src='{_alert_sound_uri}'></audio>"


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
        return Image.open(BytesIO(client.download(path))).convert("RGB")
    except Exception:
        return None


def _data_uri(image: Image.Image | None, max_width: int | None = None, quality: int = 85) -> str:
    """Encode une image PIL en data URI JPEG, pour l'intégrer directement dans le HTML du rapport
    (fonctionne aussi sous Docker, où le navigateur ne peut pas joindre http://backend:8008)."""
    if image is None:
        return ""
    if max_width and image.width > max_width:
        image = image.resize((max_width, round(image.height * max_width / image.width)), Image.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------------------------
# État du service et architecture
# ---------------------------------------------------------------------------------------------


def _health() -> tuple[dict | None, str]:
    try:
        return _client().health(), ""
    except (httpx.HTTPError, OSError, RuntimeError) as exc:
        return None, str(exc)


def _status_html(payload: dict | None, error: str) -> str:
    checked = time.strftime("%H:%M")
    if payload is None:
        return (
            "<div class='status offline'><span class='status-dot'></span>"
            "<strong>Service indisponible</strong>"
            f"<span class='status-detail'>{html.escape(error)}</span></div>"
        )
    if payload.get("status") != "ok":
        return (
            "<div class='status offline'><span class='status-dot'></span>"
            "<strong>Service dégradé</strong>"
            f"<span class='status-detail'>{html.escape(str(payload.get('note') or ''))}</span></div>"
        )
    if payload.get("mock_models"):
        return (
            "<div class='status warn'><span class='status-dot'></span>"
            "<strong>Mode simulation</strong>"
            f"<span class='status-detail'>Lectures non issues des modèles · Vérifié à {checked}</span></div>"
        )
    return (
        "<div class='status ok'><span class='status-dot'></span>"
        "<strong>Service opérationnel</strong>"
        f"<span class='status-detail'>Vérifié à {checked}</span></div>"
    )


def _step(number: int, title: str, body: str) -> str:
    return (
        f"<div class='pipeline-step-card'><div class='pipeline-step-title'>{number}. {title}</div>"
        f"<p>{body}</p></div>"
    )


def _architecture_html(payload: dict | None) -> str:
    """Configuration chargée et description du pipeline, alignées sur ce que le backend a chargé."""
    models = (payload or {}).get("models") or {}
    vehicle = models.get("vehicle") or {}
    plate = models.get("plate") or {}
    ocr = models.get("ocr") or {}
    crnn = (payload or {}).get("ocr_backend", "crnn") == "crnn"
    standard_only = ocr.get("profiles", ["tunisie_standard"]) == ["tunisie_standard"]
    classes = ", ".join(vehicle.get("classes") or ["car", "bus", "van"])

    def row(label: str, value: str) -> str:
        return f"<tr><th>{label}</th><td>{value}</td></tr>"

    config = (
        "<table class='spec-table'><tbody>"
        + row("Détecteur de véhicules", f"YOLOv8 · <code>{html.escape(str(vehicle.get('path') or 'models/vehicle_detector.pt'))}</code>")
        + row("Classes", html.escape(classes))
        + row("Résolution d'inférence", f"{vehicle.get('imgsz', 960)} px (véhicules) · {plate.get('imgsz', 640)} px (plaques)")
        + row("Détecteur de plaques", f"YOLOv8 · <code>{html.escape(str(plate.get('path') or 'models/plate_detector.pt'))}</code>")
        + row("Moteur OCR", html.escape(str(ocr.get("label") or (payload or {}).get("ocr_backend") or "—")))
        + row("Format validé", "Standard (série + تونس + numéro)" if standard_only else "Tous les profils de config.yaml")
        + row("Détecteur morphologique de secours", "Activé" if models.get("morphological_fallback") else "Désactivé")
        + row("Calcul", html.escape(str((payload or {}).get("device") or "—")).upper())
        + "</tbody></table>"
    )

    if crnn:
        fallback = (
            " Repli Tesseract (<code>ara+eng</code>) si la lecture n'est pas au format standard."
            if "Tesseract" in str(ocr.get("label") or "")
            else ""
        )
        ocr_body = (
            "Réseau CRNN (ONNX, <code>models/ocr/crnn_plates.onnx</code>) appliqué au recadrage brut de la plaque, "
            "entraîné sur le format standard." + fallback
        )
    else:
        ocr_body = (
            f"{html.escape(str(ocr.get('label') or 'OCR'))} sur plusieurs variantes prétraitées de la plaque "
            "(mise à l'échelle, débruitage, CLAHE, inversion de polarité)."
        )
    if standard_only:
        format_body = (
            "Série de 2 à 3 chiffres, mot تونس, numéro de 1 à 4 chiffres, sans zéro en tête "
            f"(exemple : {display_plate('153تونس8783')})."
        )
    else:
        format_body = "Expressions régulières des profils définis dans <code>config.yaml</code>."

    steps = "".join(
        [
            _step(1, "Amélioration globale de l'image",
                  "Filtre bilatéral, correction gamma adaptative, CLAHE et renforcement de netteté "
                  "(<code>models/enhancement_config.json</code>)."),
            _step(2, "Détection des véhicules",
                  f"YOLOv8, classes {html.escape(classes)}, inférence en {vehicle.get('imgsz', 960)} px. "
                  "Étape omise en plan rapproché."),
            _step(3, "Détection des plaques",
                  f"YOLOv8 ({plate.get('imgsz', 640)} px) sur chaque véhicule recadré depuis l'image originale "
                  "(marges de 8 % latérales, 5 % en haut, 30 % en bas)."),
            _step(4, "Reconnaissance des caractères (OCR)", ocr_body),
            _step(5, "Validation du format", format_body),
            _step(6, "Comparaison avec la liste de surveillance",
                  "Correspondance exacte ou approchée (distance de Levenshtein, RapidFuzz), "
                  "enregistrement d'une alerte horodatée et signal sonore."),
        ]
    )
    return (
        "<div class='finding'><div class='section-title'>Configuration chargée</div>"
        f"{config}</div>"
        "<div class='finding'><div class='section-title'>Chaîne de traitement</div>"
        f"{steps}</div>"
    )


def probe() -> tuple[str, str]:
    payload, error = _health()
    return _status_html(payload, error), _architecture_html(payload)


# ---------------------------------------------------------------------------------------------
# Analyse d'image
# ---------------------------------------------------------------------------------------------


def _vehicle_card(vehicle: dict, crop_uri: str = "") -> str:
    status_raw = vehicle.get("status", "")
    status_label, badge_class = VEHICLE_STATUS.get(status_raw, (status_raw, "badge-neutral"))
    plate = vehicle.get("plate") or {}
    ocr = plate.get("ocr") or {}
    match = vehicle.get("match") or plate.get("match") or {}

    plate_text = html.escape(display_plate(ocr.get("text")))
    class_name = VEHICLE_CLASS.get(vehicle.get("class"), str(vehicle.get("class") or "Véhicule"))
    veh_id = vehicle.get("id", 0) + 1
    has_plate = bool(plate)

    plate_box_html = ""
    if plate_text:
        reading = f"<div class='plate-display'>{plate_text}</div>"
        if ocr.get("valid_format") and crop_uri:
            plate_box_html = (
                "<div class='plate-pair'>"
                f"<figure><img class='plate-crop plate-crop-lg' src='{crop_uri}' alt='Plaque extraite'/>"
                "<figcaption>Plaque extraite</figcaption></figure>"
                f"<figure>{reading}<figcaption>Lecture OCR</figcaption></figure>"
                "</div>"
            )
        else:
            plate_box_html = reading

    card = (
        "<article class='finding'>"
        "<div class='finding-header'>"
        f"<span class='finding-title'>Véhicule {veh_id} — {html.escape(class_name)}</span>"
        f"<span class='badge {badge_class}'>{html.escape(status_label)}</span>"
        "</div>"
        f"{plate_box_html}"
        "<dl>"
        f"<dt>Confiance détection véhicule</dt><dd>{_pct(vehicle.get('confidence'))}</dd>"
        f"<dt>Confiance détection plaque</dt><dd>{_pct(plate.get('confidence')) if has_plate else '—'}</dd>"
        f"<dt>Confiance lecture OCR</dt><dd>{_pct(ocr.get('confidence')) if ocr.get('text') else '—'}</dd>"
        "</dl>"
        "</article>"
    )

    if not match.get("is_suspect"):
        return card

    reference = display_plate(match.get("matched_plate"))
    approx = match.get("match_type") != "exact"
    reference_row = (
        f"<dt>Référence enregistrée</dt><dd>{html.escape(reference)} "
        f"<span class='muted'>(correspondance approchée, distance {int(match.get('distance') or 1)})</span></dd>"
        if approx
        else ""
    )
    alert_banner = (
        "<section class='alert-band' role='alert'>"
        "<div class='alert-head'><span>ALERTE — VÉHICULE SIGNALÉ</span>"
        f"{_severity_badge(match.get('severity') or 'medium')}</div>"
        "<dl>"
        f"<dt>Immatriculation</dt><dd><span class='plate-display plate-display-sm'>{plate_text or '—'}</span></dd>"
        f"<dt>Motif</dt><dd>{html.escape(str(match.get('reason') or '—'))}</dd>"
        f"{reference_row}"
        "</dl>"
        "</section>"
    )
    return alert_banner + card


def _timings_html(timings: dict) -> str:
    if not timings:
        return ""
    parts = [
        f"{html.escape(TIMING_LABELS.get(key, key))} {float(value):.0f} ms"
        for key, value in timings.items()
    ]
    return f"<p class='tech-line'>Temps de traitement : {' · '.join(parts)}</p>"


def _report(name: str, result: dict, crop_uris: dict[int, str] | None = None) -> str:
    crop_uris = crop_uris or {}
    vehicles = result.get("vehicles") or []
    suspects = sum(1 for v in vehicles if v.get("status") == "suspect" or (v.get("match") or {}).get("is_suspect"))

    cards = "".join(_vehicle_card(v, crop_uris.get(i, "")) for i, v in enumerate(vehicles)) or (
        "<p class='quiet'>Aucun véhicule détecté.</p>"
    )
    summary = (
        f"<span class='badge badge-suspect'>{suspects} véhicule(s) signalé(s)</span>"
        if suspects
        else "<span class='badge badge-ok'>Aucun véhicule signalé</span>"
    )
    return (
        "<section class='report'>"
        "<div class='report-header'>"
        f"<div><div class='report-title'>{html.escape(name)}</div>"
        f"<div class='muted'>{len(vehicles)} véhicule(s) détecté(s)</div></div>"
        f"{summary}"
        "</div>"
        f"{_timings_html(result.get('timings_ms') or {})}"
        f"{cards}"
        "</section>"
    )


def analyze_images(files, vehicle_conf: float, plate_conf: float, enhance: bool, pipeline_mode: str):
    paths = _paths(files)
    if not paths:
        raise gr.Error("Sélectionnez au moins une image.")
    client = _client()
    annotated: list[Image.Image] = []
    crops: list[Image.Image] = []
    sections: list[str] = []
    skip_vehicle = pipeline_mode == MODE_CLOSE

    suspect_found = False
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
            crop_uris: dict[int, str] = {}
            for i, vehicle in enumerate(result.get("vehicles") or []):
                plate = vehicle.get("plate") or {}
                crop = _image_from(client, plate.get("crop_url"))
                if crop is not None:
                    crops.append(crop)
                    crop_uris[i] = _data_uri(crop)
            sections.append(_report(path.name, result, crop_uris))
            suspect_found = suspect_found or any(
                v.get("status") == "suspect" or (v.get("match") or {}).get("is_suspect")
                for v in result.get("vehicles") or []
            )
    except Exception as exc:
        raise gr.Error(f"Erreur d'analyse : {exc}") from exc

    return annotated, crops, "".join(sections), (alert_sound_html() if suspect_found else "")


# ---------------------------------------------------------------------------------------------
# Analyse vidéo
# ---------------------------------------------------------------------------------------------


def _plate_row(plate: dict, crop_uri: str) -> str:
    """Une plaque lue sur une frame : recadrage, lecture OCR, confiance et, le cas échéant, le signalement."""
    suspect = bool(plate.get("suspect"))
    confidence = float(plate.get("confidence") or 0)
    badge = ""
    if suspect:
        badge = "<span class='badge badge-suspect'>Véhicule signalé</span>"
    elif confidence < 0.35:
        badge = "<span class='badge badge-warning'>Lecture incertaine</span>"
    crop_html = (
        f"<img class='plate-crop' src='{crop_uri}' alt='Plaque extraite'/>"
        if crop_uri else "<div class='plate-crop plate-crop-empty'>—</div>"
    )
    vehicle_class = VEHICLE_CLASS.get(plate.get("vehicle_class"), str(plate.get("vehicle_class") or "Véhicule"))
    suspect_html = ""
    if suspect:
        suspect_html = (
            f"<div class='plate-row-meta'>Référence {html.escape(display_plate(plate.get('matched_plate')) or '—')} "
            f"{_severity_badge(plate.get('severity'))}</div>"
        )
    return (
        f"<div class='plate-row{' plate-row-suspect' if suspect else ''}'>"
        f"{crop_html}"
        "<div class='plate-row-body'>"
        f"<div class='plate-display plate-display-sm'>{html.escape(display_plate(plate.get('text')) or '—')}</div>"
        f"<div class='plate-row-meta'>Confiance OCR {_pct(confidence)} · {html.escape(vehicle_class)}</div>"
        f"{suspect_html}"
        f"{f'<div>{badge}</div>' if badge else ''}"
        "</div>"
        "</div>"
    )


def _frames_panel(sampled_frames: list[dict], frame_uri, crop_uri) -> str:
    """Frames extraites, une carte par frame : image annotée et plaques recadrées / lues sur cette frame."""
    if not sampled_frames:
        return "<p class='quiet'>Aucune frame analysée.</p>"
    blocks = []
    for number, frame in enumerate(sampled_frames, start=1):
        plates = [pl for pl in frame.get("plates") or [] if isinstance(pl, dict) and pl.get("valid_format")]
        rows = "".join(_plate_row(pl, crop_uri(pl.get("crop_url"))) for pl in plates)
        if not rows:
            rows = "<p class='quiet'>Aucune plaque lue.</p>"
        suspect_badge = "<span class='badge badge-suspect'>Véhicule signalé</span> " if frame.get("has_suspect") else ""
        uri = frame_uri(frame.get("frame_url"))
        image_html = (
            f"<img class='frame-image' src='{uri}' alt='Frame annotée'/>"
            if uri else "<p class='quiet'>Image indisponible.</p>"
        )
        blocks.append(
            "<article class='finding frame-block'>"
            "<div class='finding-header'>"
            f"<span class='finding-title'>Frame {number} — {html.escape(str(frame.get('timecode') or ''))}</span>"
            f"<span>{suspect_badge}<span class='muted'>{int(frame.get('vehicles_count') or 0)} véhicule(s) · "
            f"{len(plates)} plaque(s)</span></span>"
            "</div>"
            "<div class='frame-grid'>"
            f"<div>{image_html}</div>"
            f"<div class='frame-plates'>{rows}</div>"
            "</div>"
            "</article>"
        )
    return "".join(blocks)


def analyze_video(video, interval_seconds: float, annotate: bool):
    paths = _paths(video)
    if not paths:
        raise gr.Error("Sélectionnez un fichier vidéo.")
    client = _client()

    try:
        created = client.post_video(
            str(paths[0]),
            annotate_video=bool(annotate),
            interval_seconds=float(interval_seconds),
        )
    except Exception as exc:
        raise gr.Error(f"Impossible de lancer l'analyse vidéo : {exc}") from exc

    job_id = created["job_id"]
    uri_cache: dict[tuple[str, int | None], str] = {}
    announced_plates: set[str] = set()
    yield "", "", ""  # coupe une éventuelle sirène précédente au lancement d'une nouvelle analyse

    def cached_uri(url: str | None, max_width: int | None = None) -> str:
        # Chaque frame / recadrage n'est téléchargé et encodé qu'une fois pendant le suivi du job.
        if not url:
            return ""
        key = (url, max_width)
        if key not in uri_cache:
            uri_cache[key] = _data_uri(_image_from(client, url), max_width=max_width, quality=80)
        return uri_cache[key]

    while True:
        try:
            state = client.get_job(job_id)
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

        progress = float(state.get("progress") or 0)
        alerts = state.get("live_alerts") or []
        summary = state.get("summary") or {}
        duration = float(summary.get("duration_seconds") or 0)
        sampled = summary.get("total_frames_sampled", 0)

        frames_html = _frames_panel(
            state.get("sampled_frames") or [],
            frame_uri=lambda url: cached_uri(url, max_width=960),
            crop_uri=lambda url: cached_uri(url),
        )

        if alerts:
            live_panel = "".join(
                "<div class='alert-row'>"
                f"<span class='alert-time'>{html.escape(str(item.get('timecode') or ''))}</span>"
                f"<span class='plate-display plate-display-sm'>{html.escape(display_plate(item.get('plate_read')) or '—')}</span>"
                f"<span class='alert-reason'>{html.escape(str(item.get('reason') or ''))}</span>"
                f"{_severity_badge(item.get('severity'))}"
                "</div>"
                for item in alerts
            )
        else:
            live_panel = "<p class='quiet'>Aucune alerte.</p>"

        annotated_link = ""
        annotated_url = state.get("annotated_video_url")
        if annotated_url:
            href = html.escape(client.file_url(annotated_url))
            annotated_link = f"<p class='tech-line'><a href='{href}' target='_blank'>Télécharger la vidéo annotée</a></p>"

        status = state.get("status")
        title = {"done": "Analyse terminée", "failed": "Analyse interrompue"}.get(status, "Analyse en cours")
        state_class = {"done": "done", "failed": "failed"}.get(status, "running")

        report = (
            f"<section class='finding video-status {state_class}'>"
            "<div class='finding-header'>"
            f"<span class='finding-title'>{title}</span>"
            f"<span class='muted'>{progress:.0%}</span>"
            "</div>"
            f"<div class='progress'><div style='width:{progress * 100:.0f}%'></div></div>"
            "<dl class='metrics'>"
            f"<dt>Durée</dt><dd>{duration:.1f} s</dd>"
            f"<dt>Intervalle</dt><dd>{float(interval_seconds):.1f} s</dd>"
            f"<dt>Frames analysées</dt><dd>{sampled}</dd>"
            f"<dt>Alertes</dt><dd>{len(alerts)}</dd>"
            "</dl>"
            f"<div class='section-title'>Alertes</div>{live_panel}"
            f"{annotated_link}"
            "</section>"
        )
        # Sirène une seule fois par plaque suspecte (une même voiture déclenche une alerte à chaque
        # frame) ; sinon on ne touche pas à l'élément audio, pour ne pas couper la sirène en cours.
        alert_plates = {str(a.get("plate_matched") or a.get("plate_read") or "") for a in alerts}
        if alert_plates - announced_plates:
            announced_plates |= alert_plates
            sound = alert_sound_html()
        else:
            sound = gr.skip()
        yield report, frames_html, sound

        if status in {"done", "failed"}:
            break
        time.sleep(1.2)


# ---------------------------------------------------------------------------------------------
# Liste de surveillance
# ---------------------------------------------------------------------------------------------


def _watchlist_html(rows: list[dict]) -> str:
    if not rows:
        return "<p class='quiet'>Aucun véhicule enregistré.</p>"
    body = []
    for row in rows:
        plate = display_plate(row.get("plate_display") or row.get("plate"))
        active = row.get("active", True)
        body.append(
            "<tr>"
            f"<td><span class='plate-display plate-display-sm'>{html.escape(plate)}</span></td>"
            f"<td>{_severity_badge(row.get('severity'))}</td>"
            f"<td>{html.escape(str(row.get('reason') or '—'))}</td>"
            f"<td class='muted'>{html.escape(str(row.get('notes') or ''))}</td>"
            f"<td>{'Actif' if active else 'Inactif'}</td>"
            "<td class='cell-action'>"
            f"<button type='button' class='wl-del' data-id='{int(row['id'])}' data-plate='{html.escape(plate)}' "
            f"title='Retirer de la liste' aria-label='Retirer {html.escape(plate)} de la liste'>{TRASH_ICON}</button>"
            "</td>"
            "</tr>"
        )
    return (
        "<table class='data-table'><thead><tr>"
        "<th>Immatriculation</th><th>Sévérité</th><th>Motif</th><th>Remarques</th><th>Statut</th><th></th>"
        "</tr></thead><tbody>" + "".join(body) + "</tbody></table>"
    )


def load_watchlist():
    try:
        rows = _client().watchlist()
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    return _watchlist_html(rows), f"{len(rows)} véhicule(s) enregistré(s)."


def add_watch(plate: str, reason: str, severity: str, notes: str):
    if not plate.strip():
        raise gr.Error("Saisissez l'immatriculation.")
    try:
        _client().add_watch(plate.strip(), reason.strip(), SEVERITY_TO_API[severity], notes.strip())
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    table, note = load_watchlist()
    return table, f"Véhicule ajouté. {note}", "", "", ""


def add_preset_suspects():
    presets = [
        ("180تونس4567", "Véhicule volé", "Critique", "Signalement police judiciaire"),
        ("245تونس1203", "Délit de fuite", "Élevée", "Grand Tunis"),
        ("97تونس356", "Défaut d'assurance", "Moyenne", "Contrôle routier"),
        ("212تونس88", "Stationnement illicite récurrent", "Faible", ""),
    ]
    client = _client()
    for plate, reason, severity, notes in presets:
        try:
            client.add_watch(plate, reason, SEVERITY_TO_API[severity], notes)
        except Exception:
            pass
    return load_watchlist()


def remove_watch(item_id: str):
    if not str(item_id or "").strip().isdigit():
        return gr.skip(), gr.skip(), ""
    try:
        _client().delete_watch(int(item_id))
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    table, note = load_watchlist()
    return table, f"Véhicule retiré. {note}", ""


# ---------------------------------------------------------------------------------------------
# Journal des alertes
# ---------------------------------------------------------------------------------------------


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
            display_plate(row.get("plate_read")),
            display_plate(row.get("plate_matched")),
            SEVERITY_FROM_API.get(row.get("severity"), row.get("severity")),
            ALERT_SOURCE.get(row.get("source"), row.get("source") or ""),
            row.get("timecode") or "",
            row.get("reason") or "",
        ]
        for row in rows
    ]
    note = f"{unread.get('count', 0)} alerte(s) non traitée(s) sur {len(table)}."
    return table, note


def review_alert(alert_id: float, decision: str):
    if alert_id is None:
        raise gr.Error("Indiquez le numéro de l'alerte.")
    try:
        _client().set_alert_status(int(alert_id), STATUS_TO_API[decision])
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    table, note = load_alerts()
    return table, f"Décision enregistrée. {note}"


# ---------------------------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------------------------


def build() -> gr.Blocks:
    with gr.Blocks(title="دق عليك حرس — Détection des véhicules signalés") as demo:
        with gr.Row(elem_classes=["top-bar"]):
            with gr.Column(scale=5):
                gr.HTML(
                    "<div class='brand'>"
                    f"{_logo_html()}"
                    "<div class='brand-text'>"
                    "<span class='brand-title'>Reconnaissance automatique des plaques d'immatriculation</span>"
                    "<span class='brand-sub'>Détection des véhicules signalés</span>"
                    "</div>"
                    "</div>"
                )
            with gr.Column(scale=1, min_width=170):
                refresh_status = gr.Button("Actualiser", size="sm", variant="secondary")
                appearance = gr.Dropdown(
                    choices=["Système", "Clair", "Sombre"],
                    value="Système",
                    label="Thème",
                    elem_id="appearance-mode",
                )

        status = gr.HTML("<div class='status'><strong>Connexion au service…</strong></div>")
        appearance.change(fn=None, inputs=appearance, outputs=None, js=THEME_JS, show_progress="hidden")

        # Lecteur invisible de la sirène d'alerte (alimenté par les analyses image / vidéo).
        alert_audio = gr.HTML(elem_id="alert-audio", elem_classes=["alert-audio"])

        with gr.Tabs(elem_classes=["main-navbar-tabs"]):

            with gr.Tab("Analyse d'image"):
                with gr.Row():
                    with gr.Column(scale=3):
                        images = gr.File(
                            label="Images (JPG, PNG, WEBP)",
                            file_count="multiple",
                            file_types=[".jpg", ".jpeg", ".png", ".webp"],
                        )
                    with gr.Column(scale=2), gr.Accordion("Paramètres", open=True):
                        pipeline_mode = gr.Radio(
                            choices=[MODE_WIDE, MODE_CLOSE],
                            value=MODE_WIDE,
                            label="Mode de détection",
                        )
                        vehicle_conf = gr.Slider(0.10, 0.90, value=0.25, step=0.05, label="Seuil de confiance véhicule")
                        plate_conf = gr.Slider(0.10, 0.90, value=0.20, step=0.05, label="Seuil de confiance plaque")
                        enhance = gr.Checkbox(value=True, label="Prétraitement de l'image")
                        run_images = gr.Button("Lancer l'analyse", variant="primary")

                with gr.Row():
                    annotated = gr.Gallery(label="Image annotée", columns=2, height=420, object_fit="contain")
                    crops = gr.Gallery(label="Plaques extraites", columns=3, height=220, object_fit="contain")

                image_report = gr.HTML(elem_id="image-analysis-report")

                run_images.click(
                    analyze_images,
                    inputs=[images, vehicle_conf, plate_conf, enhance, pipeline_mode],
                    outputs=[annotated, crops, image_report, alert_audio],
                )

            with gr.Tab("Analyse vidéo"):
                with gr.Row():
                    with gr.Column(scale=3):
                        video = gr.File(
                            label="Vidéo (MP4, AVI, MOV, MKV, WEBM — 50 Mo max.)",
                            file_types=[".mp4", ".avi", ".mov", ".mkv", ".webm"],
                        )
                    with gr.Column(scale=2), gr.Accordion("Paramètres", open=True):
                        interval_sec = gr.Slider(
                            0.5, 5.0, value=1.0, step=0.5, label="Intervalle d'échantillonnage (s)",
                        )
                        annotate_vid = gr.Checkbox(value=False, label="Générer la vidéo annotée")
                        run_video = gr.Button("Lancer l'analyse", variant="primary")

                video_report = gr.HTML(elem_id="video-analysis-report")
                gr.HTML("<div class='section-title section-title-lg'>Frames analysées</div>")
                video_frames = gr.HTML(elem_id="video-frames-report")

                run_video.click(
                    analyze_video,
                    inputs=[video, interval_sec, annotate_vid],
                    outputs=[video_report, video_frames, alert_audio],
                )

            with gr.Tab("Liste de surveillance"):
                watch_note = gr.Markdown(elem_classes=["note-line"])
                watch_table = gr.HTML(elem_id="watchlist-table", js_on_load=WATCHLIST_JS)
                # Relais de la corbeille (champ + bouton présents dans la page mais masqués).
                delete_id = gr.Textbox(visible="hidden", elem_id="wl-delete-id")
                delete_btn = gr.Button(visible="hidden", elem_id="wl-delete-btn")

                gr.HTML("<div class='section-title section-title-lg'>Nouveau signalement</div>")
                with gr.Row():
                    plate = gr.Textbox(label="Immatriculation", placeholder=display_plate("180تونس4567"))
                    reason = gr.Textbox(label="Motif", placeholder="Véhicule volé")
                with gr.Row():
                    severity = gr.Dropdown(list(SEVERITY_TO_API), value="Moyenne", label="Sévérité")
                    notes = gr.Textbox(label="Remarques")
                with gr.Row():
                    add = gr.Button("Ajouter", variant="primary")
                    btn_presets = gr.Button("Charger des données de démonstration", variant="secondary")

                btn_presets.click(add_preset_suspects, inputs=None, outputs=[watch_table, watch_note])
                add.click(
                    add_watch,
                    inputs=[plate, reason, severity, notes],
                    outputs=[watch_table, watch_note, plate, reason, notes],
                )
                delete_btn.click(remove_watch, inputs=[delete_id], outputs=[watch_table, watch_note, delete_id])

            with gr.Tab("Journal des alertes"):
                alert_note = gr.Markdown(elem_classes=["note-line"])
                alert_table = gr.Dataframe(
                    headers=["N°", "Statut", "Immatriculation", "Référence", "Sévérité", "Source", "Horodatage", "Motif"],
                    datatype=["number", "str", "str", "str", "str", "str", "str", "str"],
                    interactive=False,
                    show_label=False,
                )
                with gr.Row(equal_height=True):
                    alert_id = gr.Number(label="N° d'alerte", precision=0)
                    decision = gr.Dropdown(list(STATUS_TO_API), value="Confirmer", label="Décision")
                    review = gr.Button("Enregistrer", variant="primary")
                    reload_alerts = gr.Button("Actualiser", variant="secondary")

                reload_alerts.click(load_alerts, inputs=None, outputs=[alert_table, alert_note])
                review.click(review_alert, inputs=[alert_id, decision], outputs=[alert_table, alert_note])

            with gr.Tab("Architecture technique"):
                architecture = gr.HTML(_architecture_html(None))

        refresh_status.click(probe, inputs=None, outputs=[status, architecture], show_progress="hidden")
        demo.load(probe, inputs=None, outputs=[status, architecture], show_progress="hidden")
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
