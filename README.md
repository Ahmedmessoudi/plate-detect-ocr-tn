# ⚡ CVision ALPR — Système de Détection de Plaques Tunisiennes

> Analyse automatique en cascade d'images et de vidéos :
> **YOLOv8 Véhicules → YOLOv8 Plaques → OCR CRNN (ONNX) → Validation du format تونس → Watchlist → Alerte**

---

## 📋 Table des matières

- [Architecture](#architecture)
- [Prérequis](#prérequis)
- [Installation locale (Windows)](#installation-locale-windows)
- [Démarrage avec Docker](#démarrage-avec-docker)
- [Configuration `.env`](#configuration-env)
- [Structure du projet](#structure-du-projet)
- [Format de plaque reconnu](#format-de-plaque-reconnu)
- [Interface Gradio](#interface-gradio)
- [Tests](#tests)

---

## Architecture

```
Image / Vidéo (1 frame toutes les N secondes)
    │
    ▼
[1] Amélioration globale — bilatéral · gamma adaptatif · CLAHE · netteté
    │   (paramètres : models/enhancement_config.json)
    ▼
[2] Détection des véhicules — YOLOv8m v5 (models/vehicle_detector.pt)
    │   classes car / bus / van, inférence en 960 px
    │   └─ recadrage depuis l'image originale (marge 8 % côtés, 5 % haut, 30 % bas)
    ▼
[3] Détection des plaques — YOLOv8 (models/plate_detector.pt, 640 px)
    │   └─ seules les plaques trouvées par YOLO sont encadrées et lues
    │      (détecteur morphologique de secours désactivé : MORPHOLOGICAL_FALLBACK=false)
    ▼
[4] OCR CRNN (models/ocr/crnn_plates.onnx + charset.txt) sur le recadrage brut
    │   └─ repli Tesseract (ara+eng) si la lecture n'est pas au format standard
    ▼
[5] Validation — profil tunisie_standard uniquement (config.yaml)
    │
    ▼
[6] Matching watchlist — exact + Levenshtein (RapidFuzz) → alerte en base + sirène
```

> **Mode « vue rapprochée »** : l'étape 2 est sautée, la plaque est cherchée directement
> sur l'image complète (photos en gros plan).

Le backend FastAPI (port **8008**) expose l'API ; la console Gradio (port **7860**) l'appelle
via `ALPR_API_URL`. L'endpoint `GET /api/v1/health` renvoie les modèles réellement chargés
(fichier, classes, taille d'inférence, moteur OCR), affichés dans la barre d'état de la console.

---

## Prérequis

| Outil | Version | Notes |
|-------|---------|-------|
| Python | 3.12 | Environnements `.venv` (backend) et `.venv-frontend` (Gradio) |
| Tesseract OCR | 5.x | Optionnel, repli du CRNN — packs `ara` et `eng` |
| Docker + Compose | 25.x / 2.x | Optionnel, pour le déploiement |
| CUDA (optionnel) | 12.4 | Nécessite `backend/Dockerfile.gpu` |

---

## Installation locale (Windows)

### 1 — Environnement Python

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements/dev.txt      # backend + frontend + outils de test
```

Ou séparément :

```powershell
python -m pip install -r requirements/backend.txt   # FastAPI, YOLOv8, onnxruntime (CRNN), OpenCV…
python -m pip install -r requirements/frontend.txt  # Gradio, httpx…
```

### 2 — (Optionnel) Tesseract pour le repli OCR

Installeur : **[UB Mannheim Tesseract builds](https://github.com/UB-Mannheim/tesseract/wiki)**, cocher les packs **Arabic** (`ara`) et **English** (`eng`).
Si `tesseract.exe` n'est pas dans le `PATH`, renseigner `TESSERACT_CMD` dans `.env`.

### 3 — Configurer l'environnement

```powershell
copy .env.example .env
```

Paramètres essentiels :

```ini
MOCK_MODELS=false
OCR_BACKEND=crnn
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
VEHICLE_CONF=0.25
PLATE_CONF=0.20
```

### 4 — Lancer l'application

**Option A — Script tout-en-un**

```powershell
python start_app.py
```

**Option B — Lancement séparé**

```powershell
# Terminal 1 — Backend API
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8008 --reload

# Terminal 2 — Interface Gradio
.venv-frontend\Scripts\python.exe frontend/gradio_app.py
```

> Les modèles sont chargés au démarrage du backend : après un changement de poids, de `.env`
> ou de `enhancement_config.json`, redémarrer le backend (`--reload` ne surveille que les `.py`).
> Après une modification de `frontend/gradio_app.py`, relancer Gradio (F5 ne suffit pas).

**URLs :**
- 🖥️ Interface Gradio : http://127.0.0.1:7860
- 📖 Documentation API (Swagger) : http://127.0.0.1:8008/docs
- ❤️ Health check : http://127.0.0.1:8008/api/v1/health

---

## Démarrage avec Docker

```bash
cp .env.example .env
docker compose up --build
```

Le frontend attend que le backend soit **healthy** (modèles chargés) avant de démarrer.
Pour le GPU, remplacer dans `docker-compose.yml` : `dockerfile: backend/Dockerfile.gpu`.

| Service | URL |
|---------|-----|
| Interface Gradio | http://localhost:7860 |
| API FastAPI | http://localhost:8008 |
| Swagger UI | http://localhost:8008/docs |

> Dans le réseau Docker, le frontend contacte le backend via `http://backend:8008`.
> Les images (frames, recadrages) et la sirène sont intégrées en data URI dans la page,
> donc le navigateur n'a pas besoin d'accéder directement au backend.

| Volume | Contenu |
|--------|---------|
| `./data/` | Base SQLite, images annotées, recadrages, frames et vidéos (backend) |
| `./models/` | Poids YOLOv8 et CRNN (lecture seule) |
| `./data/audio/` | Sirène d'alerte (frontend, lecture seule) |

---

## Configuration `.env`

| Variable | Défaut | Description |
|----------|--------|-------------|
| `MOCK_MODELS` | `false` | `true` = détecteurs et OCR simulés (démo sans poids) |
| `OCR_BACKEND` | `crnn` | `crnn` (format standard, repli Tesseract) · `tesseract` · `mock` |
| `CRNN_ONNX_PATH` | `models/ocr/crnn_plates.onnx` | Modèle CRNN exporté en ONNX |
| `CRNN_CHARSET_PATH` | `models/ocr/charset.txt` | Jeu de caractères du CRNN |
| `MORPHOLOGICAL_FALLBACK` | `false` | Détecteur de plaque Sobel + Otsu en secours de YOLO |
| `TESSERACT_CMD` | *(vide)* | Chemin de `tesseract.exe` si absent du PATH |
| `TESSERACT_LANGUAGES` | `ara+eng` | Langues du repli Tesseract |
| `VEHICLE_CONF` / `PLATE_CONF` | `0.25` / `0.20` | Seuils de confiance YOLO |
| `MAX_UPLOAD_MB` | `50` | Taille max d'une image (vidéo : max(valeur, 50) Mo) |
| `ALERT_COOLDOWN_SECONDS` | `60` | Anti-doublon des alertes watchlist |
| `ALPR_API_URL` | `http://127.0.0.1:8008` | URL du backend pour Gradio |
| `ALERT_SOUND_PATH` | `data/audio/Police Siren Sound Effect.mp3` | Son joué à chaque alerte |
| `API_KEY` | `change-me` | Clé API |
| `DATABASE_URL` | `sqlite:///./data/alpr.db` | Base SQLite |

---

## Structure du projet

```
plate-detect-ocr-tn/
├── backend/
│   ├── app/
│   │   ├── api/v1/          # analyze (image, vidéo, jobs, fichiers), watchlist, alerts, detections, health
│   │   ├── core/            # config (pydantic-settings), erreurs
│   │   ├── db/              # modèles SQLAlchemy & session
│   │   ├── enhancement/     # amélioration globale, variantes de plaque, qualité
│   │   ├── models_zoo/      # registre YOLO + OCR (CRNN ONNX, Tesseract, mock)
│   │   ├── pipeline/        # orchestrateur en cascade, postprocess, matching watchlist
│   │   └── tests/           # pytest (conftest force le mode simulé)
│   ├── Dockerfile            # CPU (python:3.11-slim + Tesseract)
│   └── Dockerfile.gpu        # GPU (CUDA 12.4 + Tesseract)
├── frontend/
│   ├── gradio_app.py         # Console Gradio (5 onglets)
│   ├── api_client.py         # Client HTTP vers le backend
│   ├── assets/gradio.css     # Thème & styles
│   └── Dockerfile
├── models/
│   ├── vehicle_detector.pt   # YOLOv8m v5 — véhicules (car, bus, van)
│   ├── plate_detector.pt     # YOLOv8 — plaques
│   ├── enhancement_config.json
│   └── ocr/
│       ├── crnn_plates.onnx  # OCR CRNN
│       └── charset.txt
├── data/
│   ├── audio/                # Sirène d'alerte
│   ├── annotated/ crops/ frames/ videos/   # générés à l'exécution (ignorés par git)
│   └── alpr.db               # base SQLite (ignorée par git)
├── docs/DESIGN.md            # Choix de design de la console
├── requirements/             # base, backend, frontend, dev, system-debian
├── config.yaml               # Profils de plaques (regex, confusions OCR)
├── docker-compose.yml
├── start_app.py              # Lanceur local tout-en-un (backend + Gradio)
└── .env.example
```

---

## Format de plaque reconnu

Le CRNN est entraîné uniquement sur le format **standard** ; avec `OCR_BACKEND=crnn`, seul le
profil `tunisie_standard` est validé :

| Profil | Règle | Exemple affiché |
|--------|-------|-----------------|
| Standard | série 2–3 chiffres + **تونس** + numéro 1–4 chiffres, sans zéro en tête | `153 تونس 8783` |

Les autres profils de `config.yaml` (TU/TUN, RS / ن ت, Étatique, Diplomatique, IT, Motos,
international) ne sont utilisés qu'avec `OCR_BACKEND=tesseract`.

---

## Interface Gradio

| Onglet | Contenu |
|--------|---------|
| 📸 Analyse par Image | Images annotées, carte par véhicule (plaque extraite → lecture OCR), bandeau d'alerte |
| 🎥 Analyse Vidéo | Statut + signalements en direct, puis frames extraites avec leurs plaques recadrées et lues |
| 🛡️ Liste de Surveillance | Ajout / suppression de plaques suspectes, lot de démonstration |
| 📑 Journal des Alertes | Revue opérateur (acquitter, confirmer, faux positif) |
| 🔬 Architecture & Diagnostic | Pipeline généré à partir des modèles réellement chargés |

Une alerte déclenche une **sirène** (une seule fois par plaque suspecte en vidéo).

---

## Tests

```powershell
.venv\Scripts\python.exe -m pytest backend/app/tests -q
.venv\Scripts\python.exe -m ruff check backend frontend
```
