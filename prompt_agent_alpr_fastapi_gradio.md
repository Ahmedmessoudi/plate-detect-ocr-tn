# PROMPT AGENT — Application de détection de matricules de véhicules suspects (FastAPI + gradio)

> **Mode d'emploi** : copie tout ce fichier dans ton agent de code (Claude Code, Cursor, etc.).
> Remplis d'abord la **section 2 (« Mes modèles »)** : c'est la seule partie qui dépend de toi. Le reste est prêt à l'emploi.
>
> **Avant de lancer l'agent (design)** : installe la skill UI UX Pro Max dans ton projet (voir section 11.0) :
> `npm install -g ui-ux-pro-max-cli` puis `uipro init --ai claude` (remplace `claude` par ton agent : `cursor`, `codex`, `windsurf`…). Python 3 doit être disponible.

---

## 0. RÔLE

Tu es un **ingénieur senior Python / Computer Vision / MLOps**. Tu dois concevoir, implémenter, tester et documenter une application complète, propre et exécutable, de **reconnaissance automatique de plaques d'immatriculation (ALPR)** avec **comparaison à une liste de véhicules suspects** (« watchlist »).

Tu travailles **par phases** (section 13), tu livres du code **qui tourne** à chaque phase, et tu ne laisses **aucun `TODO` bloquant** ni pseudo-code dans le résultat final.

---

## 1. OBJECTIF ET VUE D'ENSEMBLE

L'application propose **deux pages de détection distinctes** : une page **Détection par images (photos)** et une page **Détection par vidéos**. Dans les deux cas, l'utilisateur envoie son fichier et le backend exécute un pipeline à **3 modèles en cascade**, avec amélioration de la qualité d'image entre les étapes :

```
Image / frame brute
   │
   ▼
[A] Amélioration d'image globale  (même prétraitement que celui utilisé à l'entraînement du modèle 1)
   │
   ▼
[MODÈLE 1] Détection de véhicules  ──►  boîtes + classe (car | bus | van) + confiance
   │            (recadrage de chaque véhicule, avec marge, depuis l'image ORIGINALE)
   ▼
[B] Amélioration "véhicule" (optionnelle, configurable)
   │
   ▼
[MODÈLE 2] Détection de plaque  ──►  boîte de la plaque dans le recadrage du véhicule
   │            (recadrage de la plaque, avec marge, depuis le recadrage ORIGINAL du véhicule)
   ▼
[C] Amélioration "plaque" (upscale, redressement, contraste, netteté, débruitage — adaptatif)
   │
   ▼
[MODÈLE 3] OCR  ──►  texte brut + confiance (global et par caractère)
   │
   ▼
[D] Post-traitement du texte (normalisation, corrections de confusions, validation de format)
   │
   ▼
[E] Comparaison à la watchlist (exact + approximatif)  ──►  ALERTE si véhicule suspect
   │
   ▼
Résultat JSON + image annotée + historique en base + affichage gradio
   │
   ▼
[F] SI SUSPECT : création de l'alerte + NOTIFICATION à l'utilisateur
    « Véhicule suspect retrouvé » (bannière + toast + compteur global, canaux externes optionnels)
```

**Règle d'or de cohérence** : chaque modèle doit recevoir des images prétraitées **exactement comme à son entraînement**. Un prétraitement différent de celui de l'entraînement dégrade la précision. Chaque étape d'amélioration doit donc être **activable/désactivable et paramétrable par modèle** (section 5).

---

## 2. MES MODÈLES (À COMPLÉTER PAR L'UTILISATEUR AVANT DE LANCER L'AGENT)

> L'agent **ne doit pas inventer** ces informations. S'il manque une valeur, il utilise la valeur par défaut indiquée, la documente dans le README et la rend configurable dans `.env` / `config.yaml`.

| | Modèle 1 — Véhicules | Modèle 2 — Plaques | Modèle 3 — OCR |
|---|---|---|---|
| Fichier / chemin | `models/vehicle_detector.pt` | `models/plate_detector.pt` | `models/ocr/...` |
| Framework | Ultralytics YOLO (déjà entraîné) | *(à compléter : Ultralytics YOLO / ONNX / autre)* | *(à compléter : voir liste ci-dessous)* |
| Classes | `car`, `bus`, `van` | *(ex. `plate`)* | *(jeu de caractères : ex. `0-9A-Z` + éventuellement lettres arabes)* |
| Taille d'entrée | `imgsz=960` | *(ex. 640)* | *(ex. hauteur 32/48, largeur variable)* |
| Prétraitement d'entraînement | Amélioration `enhance_image` (voir 2.1) | *(ex. aucun / CLAHE / ...)* | *(ex. niveaux de gris, binarisation, normalisation ...)* |
| Seuil de confiance conseillé | *(valeur issue de l'évaluation, ex. 0.35)* | *(à compléter)* | *(à compléter)* |

**Backends OCR à supporter via un adaptateur** (l'agent choisit via `OCR_BACKEND`) :
`ultralytics_char` (YOLO détectant chaque caractère, tri gauche→droite) · `easyocr` · `paddleocr` · `onnx_crnn` (CRNN/CTC exporté en ONNX) · `torch_custom` (squelette à compléter avec mon architecture) · `mock` (pour développer sans poids).

**Format de plaque attendu** : *(à compléter : pays, motif, ex. `^\d{1,3}[A-Z]{1,3}\d{1,4}$`, ou plusieurs profils)*. Le format doit être un **profil configurable** (liste de regex + règles de normalisation), pas du code en dur.

### 2.1 Prétraitement du modèle 1 (vient de mon notebook d'entraînement)

Le modèle 1 a été entraîné sur des images passées par la fonction ci-dessous. **Tu dois la reprendre à l'identique** dans `app/enhancement/global_enhance.py`, avec les paramètres lus depuis `enhancement_config.json` (fichier fourni avec le modèle) :

```python
def enhance_image(img, cfg):
    # img : BGR uint8 -> BGR uint8
    out = img
    # 1) débruitage
    mode = cfg.get("denoise")
    if mode == "bilateral":
        out = cv2.bilateralFilter(out, 5, 40, 40)
    elif mode == "nlm":
        out = cv2.fastNlMeansDenoisingColored(out, None, 3, 3, 5, 15)
    elif mode == "gaussian":
        out = cv2.GaussianBlur(out, (3, 3), 0)
    # 2) + 3) luminance (gamma adaptatif) puis contraste (CLAHE) sur le canal L (LAB)
    L, A, B = cv2.split(cv2.cvtColor(out, cv2.COLOR_BGR2LAB))
    if cfg.get("auto_gamma"):
        m = float(np.clip(L.mean() / 255.0, 0.05, 0.95))
        gamma = float(np.clip(math.log(cfg.get("gamma_target", 0.45)) / math.log(m), 0.6, 1.6))
        if abs(gamma - 1.0) > 0.05:
            lut = (np.power(np.arange(256) / 255.0, gamma) * 255.0).astype(np.uint8)
            L = cv2.LUT(L, lut)
    if cfg.get("clahe"):
        g = int(cfg.get("clahe_grid", 8))
        L = cv2.createCLAHE(clipLimit=float(cfg.get("clahe_clip", 2.0)), tileGridSize=(g, g)).apply(L)
    out = cv2.cvtColor(cv2.merge([L, A, B]), cv2.COLOR_LAB2BGR)
    # 4) netteté (unsharp mask)
    if cfg.get("sharpen"):
        a = float(cfg.get("sharpen_amount", 0.6))
        blur = cv2.GaussianBlur(out, (0, 0), 1.2)
        out = cv2.addWeighted(out, 1.0 + a, blur, -a, 0)
    return out
```

Exemple de `enhancement_config.json` :

```json
{
  "use_enhancement": true, "imgsz": 960, "classes": ["car", "bus", "van"],
  "denoise": "bilateral", "auto_gamma": true, "gamma_target": 0.45,
  "clahe": true, "clahe_clip": 2.0, "clahe_grid": 8,
  "sharpen": true, "sharpen_amount": 0.6
}
```

**Important — comment le modèle 1 doit être utilisé** :
- L'image **améliorée** est celle qu'on donne au détecteur de véhicules (si `use_enhancement=true`).
- Les **recadrages de véhicules sont pris dans l'image ORIGINALE** (pas dans l'image améliorée ni dans l'image annotée), puis re-traités par les étapes B/C spécifiques. Cela évite de cumuler des traitements (sur-netteté, bruit amplifié) qui nuisent à l'OCR.
- Les classes sont `car`, `bus`, `van` uniquement. Les camions / autres véhicules ne sont pas une classe : le code doit tolérer qu'un véhicule hors classes soit détecté comme `van` ou `bus`.

---

## 3. STACK TECHNIQUE IMPOSÉE

- **Python 3.11+**, typage strict (`mypy`-friendly), `ruff` pour le lint.
- **Backend** : FastAPI + Uvicorn, **Pydantic v2** + `pydantic-settings`, **SQLAlchemy 2** + **SQLite** (par défaut, migrable vers PostgreSQL via `DATABASE_URL`), `python-multipart`.
- **Vision** : `ultralytics`, `opencv-python-headless`, `numpy`, `torch`, `onnxruntime` (optionnel), `easyocr`/`paddleocr` (extras optionnels), `rapidfuzz` (distance de Levenshtein / similarité).
- **Frontend** : gradio (+ `httpx` pour appeler l'API, `pandas`, `Pillow`). **Le frontend n'importe jamais torch/ultralytics** : il ne parle qu'à l'API HTTP.
- **Tests** : `pytest`, `pytest-asyncio`, `httpx.AsyncClient`.
- **Déploiement** : `Dockerfile` (backend, variante CPU et variante GPU/CUDA), `Dockerfile` frontend, `docker-compose.yml`.
- Dépendances **épinglées** dans `requirements/` (`base.txt`, `backend.txt`, `frontend.txt`, `dev.txt`).

---

## 4. ARCHITECTURE ET ARBORESCENCE

```
alpr-app/
├── README.md
├── .env.example
├── config.yaml                      # profils de plaque, seuils, enhancement par étape
├── design-system/alpr/              # généré par la skill UI UX Pro Max (MASTER.md, tokens.css, pages/*.md)
├── docs/DESIGN.md                   # choix de design justifiés (style, palette, polices)
├── docker-compose.yml
├── requirements/{base,backend,frontend,dev}.txt
├── models/                          # poids fournis par l'utilisateur (non versionnés)
│   ├── vehicle_detector.pt
│   ├── enhancement_config.json
│   ├── plate_detector.pt
│   └── ocr/
├── backend/
│   ├── Dockerfile  /  Dockerfile.gpu
│   └── app/
│       ├── main.py                  # create_app(), lifespan (chargement des modèles UNE fois)
│       ├── core/{config.py, logging.py, security.py, errors.py}
│       ├── db/{session.py, models.py, crud.py}          # watchlist, detections, alerts, jobs
│       ├── schemas/{pipeline.py, watchlist.py, alerts.py, jobs.py, common.py}
│       ├── api/v1/{health.py, analyze.py, jobs.py, watchlist.py, detections.py, alerts.py, settings.py}
│       ├── enhancement/
│       │   ├── global_enhance.py    # enhance_image() du modèle 1 (section 2.1)
│       │   ├── vehicle_enhance.py   # étape B
│       │   ├── plate_enhance.py     # étape C (upscale, deskew, contraste, variantes)
│       │   ├── quality.py           # métriques : flou, luminosité, contraste, taille
│       │   └── pipeline.py          # chaîne configurable par étape
│       ├── models_zoo/
│       │   ├── base.py              # interfaces abstraites BaseDetector, BaseOCR
│       │   ├── registry.py          # chargement / accès aux 3 modèles
│       │   ├── vehicle_detector.py  # adaptateur Ultralytics
│       │   ├── plate_detector.py    # adaptateur Ultralytics / ONNX
│       │   └── ocr/{ultralytics_char.py, easyocr_.py, paddle_.py, onnx_crnn.py, torch_custom.py, mock.py}
│       ├── pipeline/
│       │   ├── orchestrator.py      # ALPRPipeline.run_image(), run_frame()
│       │   ├── video.py             # lecture vidéo + tracking + agrégation par véhicule
│       │   ├── postprocess.py       # normalisation / validation du texte
│       │   ├── matching.py          # comparaison watchlist
│       │   └── visualize.py         # image annotée
│       ├── services/{storage.py, jobs.py, alerting.py, notifier.py}   # notifier : canaux d'alerte (in-app, webhook, e-mail, Telegram)
│       └── tests/
└── frontend/
    ├── Dockerfile
    ├── .gradio/config.toml       # thème gradio issu du design system
    ├── assets/style.css             # CSS injecté (variables issues de tokens.css)
    ├── app.py                       # point d'entrée + navigation
    ├── api_client.py                # client httpx typé
    ├── pages/
    │   ├── 1_Detection_images.py     # PAGE 1 : détection d'après des photos
    │   ├── 2_Detection_videos.py     # PAGE 2 : détection d'après des vidéos
    │   ├── 3_Watchlist.py
    │   ├── 4_Alertes_et_historique.py
    │   └── 5_Diagnostic_pipeline.py
    └── components/{result_view.py, plate_card.py, sidebar.py, alert_banner.py, notifications.py, theme.py}
```

**Principes d'architecture**
- Les modèles sont **chargés une seule fois** au démarrage (`lifespan`) et exposés via un `ModelRegistry` injecté (dépendance FastAPI). Jamais de chargement par requête.
- L'inférence est **bloquante/CPU-GPU** : l'exécuter dans un `ThreadPoolExecutor` (`run_in_threadpool`) avec un **sémaphore** limitant les inférences GPU simultanées (`MAX_CONCURRENT_INFERENCES`, défaut 1–2).
- Tout est **interface + adaptateur** : `BaseDetector.detect(image) -> list[Detection]` et `BaseOCR.read(image) -> OCRResult`. Ajouter un backend ne modifie pas l'orchestrateur.
- Mode **`MOCK_MODELS=true`** : l'application démarre et passe tous les tests **sans aucun poids** (détecteurs et OCR simulés, déterministes). Indispensable pour le développement et la CI.

---

## 5. AMÉLIORATION DE LA QUALITÉ D'IMAGE (EXIGENCE CLÉ)

Trois points d'application, **chacun configurable** dans `config.yaml` (activation, ordre, paramètres) et **chacun lié à ce que le modèle correspondant a vu à l'entraînement** :

### 5.A Étape globale (avant le modèle 1)
- Reprendre `enhance_image` à l'identique (section 2.1), paramètres depuis `enhancement_config.json`.
- Flag : `ENHANCE_BEFORE_VEHICLE_DETECTION` (défaut `true`).

### 5.B Étape « véhicule » (avant le modèle 2) — optionnelle
- Flag : `ENHANCE_BEFORE_PLATE_DETECTION` (défaut `false`, à activer **seulement** si le modèle 2 a été entraîné avec une amélioration équivalente).
- Opérations possibles : débruitage léger, CLAHE sur L, upscale si le recadrage est trop petit (largeur < `MIN_VEHICLE_CROP_WIDTH`, défaut 160 px).

### 5.C Étape « plaque » (avant le modèle 3 OCR) — la plus importante pour la lecture
Appliquer de façon **adaptative** (mesurer la qualité d'abord via `quality.py`, n'appliquer que ce qui est nécessaire — la sur-amélioration nuit à l'OCR) :

| Problème détecté | Correction |
|---|---|
| Plaque trop petite (hauteur < `PLATE_MIN_HEIGHT`, défaut 48 px) | Upscale `INTER_CUBIC` (ou `INTER_LANCZOS4`) ; option : super-résolution (ex. `cv2.dnn_superres` / Real-ESRGAN) derrière un flag `PLATE_SUPER_RES` |
| Image sombre / surexposée | Gamma adaptatif (même logique que 2.1) |
| Faible contraste | CLAHE sur canal L (LAB) ou sur niveaux de gris |
| Flou léger | Unsharp mask modéré (`amount ≤ 1.0`) ; **ne pas sur-affûter** |
| Bruit | Débruitage bilatéral ou NLM léger |
| Plaque inclinée / perspective | **Redressement** : estimation de l'angle (`cv2.minAreaRect` sur masque de contours ou transformée de Hough) puis rotation, ou correction de perspective à 4 points si détectables |
| Bords parasites | Rognage de marge interne (`PLATE_INNER_CROP_PCT`, défaut 2–4 %) |

**Stratégie multi-variantes (anti-régression)** : pour chaque plaque, produire jusqu'à N variantes (`raw`, `enhanced_light`, `enhanced_strong`, éventuellement `gray_binarized` si l'OCR l'exige), exécuter l'OCR sur chacune, puis **garder le résultat le plus fiable** : score = confiance OCR × validité de format (+ bonus si plusieurs variantes donnent le même texte). Retourner dans la réponse quelle variante a gagné (`ocr.variant`). Flag : `PLATE_MULTI_VARIANT_OCR` (défaut `true`, désactivable pour la vitesse).

**Exigences de qualité du code d'amélioration**
- Fonctions **pures** (image in → image out), sans état global, typées, testées unitairement.
- Un objet `EnhancementReport` (métriques avant/après : luminosité, contraste, netteté, opérations appliquées) renvoyé dans le mode diagnostic.
- Les crops intermédiaires (original, amélioré) sont **sauvegardables** (flag `DEBUG_SAVE_INTERMEDIATE`) pour l'écran « Diagnostic pipeline ».

---

## 6. PIPELINE DÉTAILLÉ (ORCHESTRATEUR)

`ALPRPipeline.run_image(image_bgr, options) -> PipelineResult`

1. Décoder l'image (validation : taille max, type MIME, dimensions min/max).
2. **[A]** Amélioration globale → `img_enh`.
3. **Modèle 1** sur `img_enh` (`conf=VEHICLE_CONF`, `iou=VEHICLE_IOU`, `imgsz=960`) → liste de véhicules. Option : filtrer les boîtes trop petites (`MIN_VEHICLE_AREA_PX`).
4. Pour chaque véhicule : recadrer **dans l'image originale** avec marge (`VEHICLE_CROP_PAD`, défaut 5 %), bornée à l'image.
5. **[B]** (si activé) puis **Modèle 2** sur le recadrage → 0..N plaques. Si plusieurs, garder la plus confiante située dans la moitié basse du véhicule en priorité (règle heuristique configurable) ; si aucune plaque → le véhicule est renvoyé sans plaque (`plate: null`, `status: "no_plate"`).
6. Recadrer la plaque dans le recadrage **original** du véhicule, avec marge (`PLATE_CROP_PAD`, défaut 8 %).
7. **[C]** Amélioration plaque (multi-variantes) → **Modèle 3 OCR** → texte brut + confiances.
8. **[D]** Post-traitement (section 7) → texte normalisé + validité de format.
9. **[E]** Comparaison à la watchlist (section 8).
10. Construire la réponse, l'image annotée, mesurer le temps de **chaque étape** (`timings_ms`), persister en base (si `persist=true`), déclencher les alertes.

Gestion des cas limites (aucun crash, toujours une réponse exploitable) : image vide/corrompue (422), aucun véhicule (200 + liste vide), plaque illisible (`status: "unreadable"`), OCR confiance < seuil (`status: "low_confidence"`), modèle indisponible (503 explicite avec message clair).

---

## 7. POST-TRAITEMENT DU TEXTE (OCR)

Dans `postprocess.py`, fonctions pures et testées :

1. **Normalisation** : majuscules, suppression des espaces/tirets/points parasites, unification de l'alphabet selon le profil.
2. **Corrections de confusions courantes selon la position** (guidées par le profil de plaque) : `O↔0`, `I↔1`, `B↔8`, `S↔5`, `Z↔2`, `G↔6`… n'appliquer une correction que si elle **rend la chaîne conforme** à un profil de plaque.
3. **Validation de format** via les regex du profil → `valid_format: bool` + `matched_profile`.
4. **Confiance globale** = agrégation (min, moyenne géométrique ou moyenne pondérée — configurable) des confiances caractère par caractère.
5. Sortie : `raw_text`, `text` (normalisé), `valid_format`, `confidence`, `chars: [{c, conf}]`.

Les **profils de plaque** (pays/formats) vivent dans `config.yaml` :

```yaml
plate_profiles:
  - name: "profil_principal"
    regex: "^[A-Z0-9]{5,9}$"        # à remplacer par le format réel
    alphabet: "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    confusion_map: {"O": "0", "I": "1", "B": "8", "S": "5"}
min_ocr_confidence: 0.50
```

---

## 8. WATCHLIST ET DÉTECTION DE SUSPECTS

**Table `watchlist`** : `id`, `plate` (normalisée), `plate_display`, `reason`, `severity` (`low|medium|high|critical`), `notes`, `active` (bool), `created_at`, `created_by`, `expires_at` (nullable).

**Matching** (`matching.py`) :
- **Exact** sur le texte normalisé → `match_type="exact"`, `score=1.0`.
- **Approximatif** (si activé) : distance de Levenshtein ≤ `FUZZY_MAX_DISTANCE` (défaut 1) **et** longueur identique **et** score de similarité ≥ `FUZZY_MIN_SCORE` (défaut 0.88) via `rapidfuzz`. Pour limiter les faux positifs : un match approximatif n'est retenu que si la confiance OCR globale ≥ `FUZZY_MIN_OCR_CONF`.
- Réponse : `is_suspect`, `watchlist_id`, `matched_plate`, `match_type`, `distance`, `score`, `severity`, `reason`.
- Importer/exporter la watchlist en **CSV** (colonnes : `plate,reason,severity,notes`).
- **Alertes** : à chaque match, créer une ligne `alerts` (statut `new → acknowledged → confirmed | false_positive`), avec la capture annotée et le crop de plaque. Anti-doublon : cooldown par plaque (`ALERT_COOLDOWN_SECONDS`, défaut 60).
- **Notification** : la création d'une alerte déclenche **toujours** une notification à l'utilisateur, « le véhicule suspect a été retrouvé » (détail en section 11.3). Le service `notifier.py` publie un événement `SuspectFound` consommé par des canaux interchangeables : `in_app` (toujours actif), puis `webhook`, `email` (SMTP), `telegram` (optionnels, activés via `.env`). L'échec d'un canal externe ne doit **jamais** empêcher la création de l'alerte ni bloquer le pipeline (journaliser et continuer). Le contenu de la notification : plaque lue, plaque de la watchlist, type de correspondance (exact / approximatif + distance), sévérité, motif, confiance OCR, **source** (image ou vidéo + n° de frame / timecode), horodatage, lien vers le crop et la capture.
- **Toute alerte est un indice à faire vérifier par un humain**, jamais une conclusion automatique : l'interface affiche la plaque lue, le crop et la confiance, et impose les statuts `confirmed` / `false_positive` pour boucler la vérification.

---

## 9. VIDÉO ET SUIVI (TRACKING)

`POST /api/v1/analyze/video` crée un **job asynchrone** (`BackgroundTasks` ou worker dédié), renvoie un `job_id`.

- Lire la vidéo avec OpenCV, traiter **1 frame sur N** (`VIDEO_FRAME_STEP`, défaut 2–5).
- Suivre les véhicules avec **ByteTrack** (`model.track(..., persist=True, tracker="bytetrack.yaml")`) pour obtenir un `track_id` par véhicule.
- **Agrégation par véhicule suivi** : conserver les N meilleurs recadrages de plaque (score = netteté × taille × confiance détection), exécuter l'OCR sur chacun, puis **vote pondéré** (par caractère ou par chaîne entière) pour produire une lecture finale **plus fiable qu'une lecture par frame**.
- Ne déclencher l'alerte qu'**une fois par `track_id`/plaque** (+ cooldown).
- **Alertes en direct pendant le traitement** : dès qu'un véhicule suivi est reconnu comme suspect (vote suffisamment fiable), l'alerte est créée **immédiatement** (sans attendre la fin de la vidéo) et ajoutée à `live_alerts` dans `GET /jobs/{job_id}`, avec le timecode et le `frame_index` de la détection, afin que le frontend puisse notifier l'utilisateur en cours de traitement. Une lecture améliorée ultérieure (meilleur vote) met à jour l'alerte existante au lieu d'en créer une seconde.
- Sorties : JSON de la timeline (véhicules uniques, plaque finale, confiance, frames d'apparition), alertes créées, et **vidéo annotée optionnelle** (`annotate_video=true`, encodage `mp4v`/`avc1`).
- Progression exposée via `GET /api/v1/jobs/{job_id}` (`status: queued|running|done|failed`, `progress: 0..1`, `result_url`, `live_alerts: [...]`).
- Option bonus (si le temps le permet) : flux **RTSP/webcam** en temps réel via WebSocket ou SSE.

---

## 10. API BACKEND (CONTRAT)

Préfixe `/api/v1`. Documentation OpenAPI automatique (`/docs`). Authentification simple par en-tête `X-API-Key` (clé dans `.env`), CORS configurable, **limite de taille de fichier** (`MAX_UPLOAD_MB`, défaut 20), **validation du type MIME**.

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | Statut + modèles chargés + device (CPU/GPU) + versions |
| GET | `/models/info` | Métadonnées des 3 modèles (chemin, classes, imgsz, backend OCR) |
| POST | `/analyze/image` | Upload image → résultat complet du pipeline |
| POST | `/analyze/video` | Upload vidéo → `job_id` |
| GET | `/jobs/{job_id}` | Statut/progression/résultat d'un job |
| GET | `/watchlist` · POST `/watchlist` · PUT/DELETE `/watchlist/{id}` | CRUD des suspects |
| POST | `/watchlist/import` · GET `/watchlist/export` | Import/export CSV |
| GET | `/detections` | Historique filtrable (date, plaque, classe, suspect, pagination) |
| GET | `/alerts` · PATCH `/alerts/{id}` | Liste des alertes / changement de statut |
| GET | `/alerts/unread-count` | Nombre d'alertes au statut `new` + dernière alerte (pour le badge global et les toasts) |
| GET | `/alerts/stream` | *(bonus)* flux SSE des nouvelles alertes en temps réel |
| GET | `/settings` · PUT `/settings` | Seuils modifiables à chaud (confiances, fuzzy, flags d'amélioration) |
| GET | `/files/{path}` | Images annotées et crops (fichiers statiques contrôlés) |

**Paramètres de `/analyze/image`** (form-data) : `file`, `persist` (bool), `debug` (bool : renvoie les images intermédiaires et rapports d'amélioration), `vehicle_conf`, `plate_conf`, `enhance` (override on/off).

**Exemple de réponse** :

```json
{
  "request_id": "b1c2...",
  "image": {"width": 1920, "height": 1080},
  "vehicles": [
    {
      "id": 0,
      "class": "car",
      "confidence": 0.93,
      "bbox": [412, 300, 880, 640],
      "status": "ok",
      "plate": {
        "bbox": [590, 560, 720, 610],
        "confidence": 0.89,
        "crop_url": "/api/v1/files/crops/b1c2_0_plate.jpg",
        "ocr": {
          "raw_text": "123 TUN 4567",
          "text": "123TUN4567",
          "confidence": 0.84,
          "valid_format": true,
          "matched_profile": "profil_principal",
          "variant": "enhanced_light",
          "chars": [{"c": "1", "conf": 0.97}]
        }
      },
      "match": {
        "is_suspect": true,
        "watchlist_id": 12,
        "matched_plate": "123TUN4567",
        "match_type": "exact",
        "distance": 0,
        "score": 1.0,
        "severity": "high",
        "reason": "Véhicule signalé"
      }
    }
  ],
  "timings_ms": {"decode": 12, "enhance_global": 18, "vehicle_det": 24, "plate_det": 9, "enhance_plate": 6, "ocr": 31, "postprocess": 1, "matching": 2, "total": 108},
  "annotated_image_url": "/api/v1/files/annotated/b1c2.jpg"
}
```

Erreurs : format JSON uniforme `{ "error": {"code": "...", "message": "...", "details": ...} }` avec codes HTTP corrects (400/401/413/415/422/503).

---

## 11. FRONTEND gradio

Interface claire, en **français**, avec `st.set_page_config(layout="wide")`. Aucune logique de vision côté gradio : uniquement des appels `httpx` via `api_client.py` (timeouts, gestion d'erreurs, messages lisibles, `st.cache_data` pour les lectures).

### 11.0 Design : utilisation OBLIGATOIRE de la skill « UI UX Pro Max »

Skill : https://github.com/nextlevelbuilder/ui-ux-pro-max-skill (moteur de recommandation de design : styles, palettes, typographies, graphiques, règles UX et accessibilité).

**Prérequis (à faire par l'utilisateur, pas par l'agent)** : `npm install -g ui-ux-pro-max-cli` puis, à la racine du projet, `uipro init --ai <agent>` ; Python 3 disponible. **L'agent n'installe aucun logiciel lui-même** : si la skill est absente (dossier `.claude/skills/ui-ux-pro-max/` ou équivalent selon l'agent), il s'arrête sur ce point, demande à l'utilisateur de l'installer, et n'improvise pas le design à la place.

**Procédure (avant d'écrire la moindre page gradio)** :

1. **Générer le design system** et le persister :
   ```bash
   python3 .claude/skills/ui-ux-pro-max/scripts/search.py \
     "security surveillance operations dashboard license plate recognition alerts" \
     --design-system --persist --preview --tokens css -p "ALPR"
   # surcharges par page (uniquement les écarts par rapport au MASTER)
   python3 .claude/skills/ui-ux-pro-max/scripts/search.py "image upload analysis results" --design-system --persist -p "ALPR" --page "detection-images"
   python3 .claude/skills/ui-ux-pro-max/scripts/search.py "video processing progress timeline" --design-system --persist -p "ALPR" --page "detection-videos"
   python3 .claude/skills/ui-ux-pro-max/scripts/search.py "alert notification severity list" --design-system --persist -p "ALPR" --page "alertes"
   ```
2. **Compléter par des recherches ciblées** (`--domain ux`, `--domain chart`, `--domain typography`, `--domain icons`, `--domain style`) sur : notification/toast d'alerte, badges de sévérité, tableaux de données denses, barre de progression, graphiques d'alertes. Si l'interface doit proposer l'arabe plus tard, utiliser aussi `--rtl`.
3. **Lire `design-system/alpr/MASTER.md`** et, pour chaque page, `design-system/alpr/pages/<page>.md` s'il existe (ses règles **priment** sur le MASTER).
4. **Traduire le design system en gradio** (la skill ne cible pas gradio : elle fournit des règles de design à adapter, pas du code gradio) :
   - `frontend/.gradio/config.toml` → section `[theme]` (couleurs primaire / fond / texte, police) ;
   - `frontend/assets/style.css` → variables CSS reprises de `tokens.css`, polices Google Fonts, styles des cartes, badges, bandeau d'alerte ; injecté par `components/theme.py` (`st.markdown(..., unsafe_allow_html=True)`) sur **toutes** les pages ;
   - composants réutilisables (`alert_banner.py`, `plate_card.py`) basés sur ces variables, **aucune couleur codée en dur** dans les pages.
5. **Appliquer la checklist de livraison de la skill** : pas d'emoji comme icônes (icônes Material de gradio `:material/...:` ou SVG) ; contraste du texte ≥ 4.5:1 ; focus clavier visible ; la **sévérité n'est jamais portée par la couleur seule** (couleur + icône + libellé) ; `prefers-reduced-motion` respecté ; textes et badges qui se replient sans être coupés ; rendu correct à 375 / 768 / 1024 / 1440 px ; `cursor: pointer` sur les éléments cliquables.
6. **Consigner les choix** (style retenu, palette, polices, justification, écarts assumés par rapport aux recommandations de la skill) dans `docs/DESIGN.md`.

**Direction visuelle attendue** : application sobre de type « centre de supervision », lisible et dense sans être chargée ; la couleur « danger » est **réservée** aux alertes de véhicule suspect afin qu'elles ressortent immédiatement.

### 11.1 Barre latérale (présente sur toutes les pages)

URL de l'API, clé API, état de santé du backend (pastille + texte « En ligne / Hors ligne »), seuils de confiance, interrupteurs d'amélioration d'image, interrupteur « Alerte sonore », et **badge « Alertes nouvelles : N »** (voir 11.3) renvoyant à la page Alertes.

### 11.2 Pages

**Les deux pages de détection (cœur de l'application)**

1. **Détection par images (photos)** : upload d'une ou plusieurs images (jpg/png ; traitement séquentiel si plusieurs) ou webcam (`st.camera_input`) → bouton « Analyser » → image annotée + une **carte par véhicule** (classe, confiance, crop de la plaque, texte lu, confiance OCR, statut de format) ; **bandeau d'alerte** si suspect (plaque, motif, sévérité, score) ; tableau des temps par étape. Pour un lot d'images : tableau récapitulatif avec les images contenant un suspect en tête.
2. **Détection par vidéos** : upload d'une vidéo (mp4/avi/mov) + options (`VIDEO_FRAME_STEP`, vidéo annotée) → création du job → **barre de progression** (polling de `/jobs/{id}`) avec, **pendant le traitement**, un panneau **« Alertes en direct »** (voir 11.3) → à la fin : timeline des véhicules uniques, plaques finales, alertes avec **timecode cliquable** (la lecture de la vidéo annotée saute à l'instant de la détection), export CSV/JSON.

**Pages de support**

3. **Watchlist** : tableau éditable (ajout, modification, désactivation, suppression), import/export CSV, recherche et filtres par sévérité.
4. **Alertes & historique** : filtres (date, plaque, statut, sévérité, source image/vidéo), vignettes (capture + crop), boutons **« Acquitter » / « Confirmer » / « Faux positif »**, graphiques (alertes par jour, répartition par classe de véhicule) avec `st.bar_chart`/`st.line_chart`.
5. **Diagnostic pipeline** : exécute l'analyse en mode `debug` et montre **chaque étape côte à côte** : image originale → améliorée ; recadrage véhicule ; recadrage plaque original vs amélioré (toutes variantes) ; texte OCR par variante avec confiance ; métriques de qualité avant/après. Sert à régler les paramètres d'amélioration et à justifier les choix dans un rapport.

### 11.3 Notification « véhicule suspect retrouvé » (exigence clé)

Dès que la plaque lue correspond à une plaque de la watchlist, l'utilisateur est **explicitement notifié que le véhicule suspect a été retrouvé**, sur les deux pages de détection :

- **Bandeau d'alerte** (composant `alert_banner.py`, `role="alert"`) en tête des résultats : titre « Véhicule suspect retrouvé », plaque lue, plaque de la watchlist, type de correspondance (exact / approximatif + distance), sévérité (couleur + icône + libellé), motif, confiance OCR, **source** (nom du fichier + numéro de frame / timecode pour une vidéo), crop de la plaque et capture annotée, boutons « Acquitter » / « Voir l'alerte ».
- **Toast** (`st.toast`) déclenché **une seule fois par alerte** (mémoriser les `alert_id` déjà notifiés dans `st.session_state` pour éviter les répétitions à chaque rerun).
- **Alerte sonore optionnelle**, désactivable dans la barre latérale (désactivée par défaut, `ALERT_SOUND_DEFAULT`) ; ne jamais en faire l'unique vecteur d'information (les navigateurs peuvent bloquer l'autoplay).
- **Page vidéo** : panneau « Alertes en direct » rafraîchi par polling (`st.fragment(run_every=2)` ou boucle de polling), qui affiche chaque alerte dès qu'elle apparaît dans `live_alerts`, avec son timecode, **sans attendre la fin du traitement** ; récapitulatif des alertes à la fin du job.
- **Compteur global** : sur toutes les pages, le badge de la barre latérale interroge `/alerts/unread-count` toutes les 5 à 10 secondes (`st.fragment(run_every=...)`) ; un nouveau suspect détecté ailleurs (autre session, autre onglet, traitement en arrière-plan) déclenche aussi un toast.
- **Canaux externes optionnels** (webhook, e-mail, Telegram) gérés côté backend par `notifier.py` (section 8), activables dans `.env`, avec filtre de sévérité minimale (`NOTIFY_MIN_SEVERITY`).
- **Formulation prudente** : « Correspondance probable, à vérifier par un opérateur », jamais « suspect confirmé ». Le message impose le passage par `confirmed` / `false_positive` pour boucler la vérification.
- **Accessibilité** : la notification est lisible par un lecteur d'écran (`role="alert"`), son sens ne dépend pas de la couleur seule, et elle respecte `prefers-reduced-motion` (pas de clignotement agressif).

### 11.4 Bonnes pratiques UI

`st.session_state` pour conserver les résultats, `st.spinner`, `st.toast`, messages d'erreur explicites, bandeau permanent rappelant que **toute correspondance doit être vérifiée par un opérateur**, états vides, de chargement et d'erreur soignés sur chaque page.

---

## 12. CONFIGURATION, SÉCURITÉ, PERFORMANCE

**`.env.example`** (liste non exhaustive, tout est documenté) :

```
API_KEY=change-me
DATABASE_URL=sqlite:///./data/alpr.db
MOCK_MODELS=false
DEVICE=auto                      # auto | cpu | cuda:0
VEHICLE_MODEL_PATH=models/vehicle_detector.pt
ENHANCEMENT_CONFIG_PATH=models/enhancement_config.json
PLATE_MODEL_PATH=models/plate_detector.pt
OCR_BACKEND=easyocr              # ultralytics_char | easyocr | paddleocr | onnx_crnn | torch_custom | mock
OCR_MODEL_PATH=models/ocr/
VEHICLE_CONF=0.35
PLATE_CONF=0.30
MAX_UPLOAD_MB=20
MAX_CONCURRENT_INFERENCES=1
DATA_RETENTION_DAYS=30
LOG_LEVEL=INFO
# --- Notifications d'alerte (section 8 et 11.3) ---
ALERT_COOLDOWN_SECONDS=60
ALERT_SOUND_DEFAULT=false
NOTIFY_MIN_SEVERITY=low          # low | medium | high | critical
NOTIFY_WEBHOOK_URL=              # optionnel
NOTIFY_EMAIL_ENABLED=false       # optionnel (SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, NOTIFY_EMAIL_TO)
NOTIFY_TELEGRAM_BOT_TOKEN=       # optionnel
NOTIFY_TELEGRAM_CHAT_ID=         # optionnel
```

- **Performance** : FP16 sur GPU (`half=True` quand supporté), warm-up au démarrage, mesure et log des temps par étape, `torch.inference_mode()`, recadrages en vues NumPy sans copies inutiles, option de **traitement par lots** des recadrages de plaques pour l'OCR.
- **Sécurité** : clé API, validation stricte des uploads (extension + MIME + décodage réel de l'image), noms de fichiers générés côté serveur (UUID, jamais ceux de l'utilisateur), aucun chemin utilisateur utilisé tel quel (anti path traversal), limites de débit simples sur les routes d'analyse.
- **Données personnelles** : les plaques sont des données personnelles. Prévoir une **rétention configurable** (`DATA_RETENTION_DAYS`) avec tâche de purge, un **journal d'audit** (qui a consulté/modifié la watchlist et confirmé les alertes), et la possibilité de **ne pas stocker les images** (`persist=false`).
- **Logs** structurés (JSON) avec `request_id` corrélé de bout en bout.

---

## 13. PLAN DE TRAVAIL PAR PHASES (À SUIVRE DANS L'ORDRE)

Après chaque phase : l'application démarre, les tests passent, un court résumé est donné.

1. **Squelette** : arborescence, configuration (`pydantic-settings`), logging, `/health`, modèles **mock**, Docker de base.
2. **Amélioration d'image** : `global_enhance` (fidèle à la section 2.1), `plate_enhance`, `quality`, tests unitaires (images synthétiques sombres / floues / inclinées).
3. **Adaptateurs de modèles** : `BaseDetector`, `BaseOCR`, détecteurs Ultralytics, tous les backends OCR listés, chargement via `ModelRegistry`.
4. **Pipeline image** : orchestrateur complet, post-traitement, annotation, timings, `/analyze/image` (+ mode `debug`).
5. **Base de données, watchlist et notifications** : modèles SQLAlchemy, CRUD, matching exact + approximatif, alertes, `notifier.py` (canal `in_app` + canaux optionnels), `/alerts/unread-count`, import/export CSV.
6. **Vidéo** : jobs asynchrones, tracking, agrégation/vote par véhicule, vidéo annotée, `live_alerts` pendant le traitement.
7. **Design system puis frontend gradio** :
   - 7a. vérifier la présence de la skill UI UX Pro Max, générer et lire le design system, produire `config.toml`, `style.css`, `docs/DESIGN.md` (section 11.0) ;
   - 7b. les 5 pages de la section 11.2 (dont les **deux pages de détection : images et vidéos**), connectées à l'API, avec le système de notification de la section 11.3.
8. **Tests, durcissement, Docker, README** : tests d'intégration de bout en bout en mode mock, `docker-compose up` fonctionnel, documentation complète.

---

## 14. TESTS ET CRITÈRES D'ACCEPTATION

**Tests obligatoires** (tous exécutables avec `MOCK_MODELS=true`, sans GPU ni poids) :
- Enhancement : l'image de sortie garde dtype/shape ; une image sombre voit sa luminosité moyenne augmenter ; la fonction globale reproduit exactement le comportement de la section 2.1 pour une config donnée.
- Post-traitement : corrections `O/0`, `I/1`… uniquement quand elles rendent la plaque valide ; rejet des formats invalides.
- Matching : exact, approximatif (distance 1 accepté, 2 refusé), plaques de longueurs différentes refusées, plaques désactivées/expirées ignorées.
- API : `/health`, upload valide, upload invalide (mauvais MIME, trop gros, image corrompue), aucune détection, CRUD watchlist, changement de statut d'alerte.
- Pipeline : cas « aucun véhicule », « véhicule sans plaque », « plaque illisible », « suspect trouvé ».
- Vidéo : le vote par `track_id` renvoie une plaque unique pour un même véhicule ; une alerte apparaît dans `live_alerts` **avant** la fin du job ; une seule alerte par véhicule suivi.
- Notifications : un match watchlist crée une alerte **et** émet l'événement `SuspectFound` ; le cooldown évite les doublons ; l'échec d'un canal externe (webhook simulé en erreur) n'empêche pas la création de l'alerte ; `/alerts/unread-count` reflète les alertes `new` et diminue après « Acquitter ».

**Le travail est terminé quand** :
1. `docker compose up` lance backend + frontend ; en `MOCK_MODELS=true` tout fonctionne de bout en bout.
2. En remplaçant les poids dans `models/` et en réglant `.env`, le pipeline réel fonctionne **sans modifier le code** (seulement la config / l'adaptateur OCR choisi).
3. Une image **et** une vidéo contenant un véhicule dont la plaque est dans la watchlist produisent chacune une **alerte** visible dans gradio, avec une **notification explicite « Véhicule suspect retrouvé »** (bandeau + toast + compteur global), et, pour la vidéo, l'alerte apparaît pendant le traitement avec son timecode.
4. L'écran « Diagnostic pipeline » montre chaque étape d'amélioration et l'effet sur la lecture OCR.
5. L'application expose bien **deux pages de détection distinctes** (images / vidéos) et son interface suit le design system généré par la skill UI UX Pro Max (`design-system/alpr/`, `docs/DESIGN.md`, checklist de la section 11.0 respectée).
6. Les tests passent (`pytest`), le lint passe (`ruff`), le README explique l'installation, la configuration des 3 modèles, le branchement d'un nouvel OCR et le réglage des seuils.

---

## 15. RÈGLES DE CONDUITE POUR L'AGENT

- **Ne devine pas** les caractéristiques de mes modèles : lis la section 2, sinon utilise des valeurs par défaut documentées et configurables, et signale-les dans le README (section « Hypothèses »).
- **Ne mélange pas** les images : le recadrage vient toujours de l'image **originale** ; l'image **annotée** ne sert qu'à l'affichage.
- **Ne sur-traite pas** : toute amélioration est mesurée, adaptative et désactivable ; privilégie la stratégie multi-variantes plutôt qu'un prétraitement unique agressif.
- Écris du code **lisible, typé, commenté là où c'est utile**, avec des fonctions courtes et des noms explicites ; pas de duplication entre backend et frontend (les schémas de réponse sont définis une seule fois côté backend, le frontend les consomme).
- **Design** : utilise la skill UI UX Pro Max pour toutes les décisions visuelles (section 11.0) ; ne choisis pas de couleurs ou de polices « au hasard » ; n'installe aucun logiciel toi-même, demande à l'utilisateur.
- **Notification** : une alerte créée sans notification visible pour l'utilisateur est un **bug** (section 11.3).
- Pose une question **uniquement** si une information bloque réellement l'avancement ; sinon, avance avec une hypothèse explicite.
- À la fin de chaque phase, donne : ce qui a été fait, comment le lancer, comment le tester, et les limites connues.
- Termine en fournissant une **checklist de mise en production** (poids, clés, rétention des données, supervision, évaluation sur des images réelles du site de déploiement).

---

*Fin du prompt.*
