# ⚡ CVision ALPR — Système de Détection de Plaques Tunisiennes

> Plateforme académique et professionnelle d'analyse automatique en cascade :
> **YOLOv8 Véhicules → YOLOv8 Plaques → Tesseract OCR (ara + eng) → Validation → Watchlist**

---

## 📋 Table des matières

- [Architecture](#architecture)
- [Prérequis](#prérequis)
- [Installation locale (Windows)](#installation-locale-windows)
- [Démarrage avec Docker](#démarrage-avec-docker)
- [Configuration `.env`](#configuration-env)
- [Structure du projet](#structure-du-projet)
- [Formats de plaques supportés](#formats-de-plaques-supportés)
- [Tests](#tests)

---

## Architecture

```
Image / Vidéo
    │
    ▼
[1] Amélioration globale (Filtre bilatéral · Gamma adaptatif · CLAHE · Unsharp Mask)
    │
    ▼
[2] Détection des véhicules — YOLOv8  (models/vehicle_detector.pt)
    │   └─ bbox de chaque véhicule → crop + padding 30 % bas
    ▼
[3] Détection des plaques — YOLOv8  (models/plate_detector.pt)
    │   └─ fallback morphologique (Sobel + Otsu) si YOLO rate la plaque
    ▼
[4] Prétraitement multi-variantes (5 variantes : raw, CLAHE, Otsu, adaptatif, inversé)
    │
    ▼
[5] OCR Tesseract (ara + eng)  → texte brut
    │
    ▼
[6] Validation & normalisation — 11 profils de plaques tunisiennes
    │
    ▼
[7] Matching Watchlist — exact + Levenshtein (RapidFuzz)  →  Alerte si suspect
```

> **Mode rapproché** : étapes 2–3 remplacées par la détection de plaque directement
> sur l'image complète (utile pour les photos en gros plan).

---

## Prérequis

| Outil | Version minimale | Notes |
|-------|-----------------|-------|
| Python | 3.11 ou 3.14 | 3.14 recommandé sur Windows |
| Tesseract OCR | 5.x | Avec les packs `ara` et `eng` |
| Docker + Compose | 25.x / 2.x | Optionnel, pour le déploiement |
| CUDA (optionnel) | 12.4 | Nécessite `backend/Dockerfile.gpu` |

---

## Installation locale (Windows)

### 1 — Installer Tesseract OCR

Télécharger l'installeur depuis **[UB Mannheim Tesseract builds](https://github.com/UB-Mannheim/tesseract/wiki)** et cocher les packs de langues **Arabic** (`ara`) et **English** (`eng`) lors de l'installation.

Vérifier après installation :

```powershell
tesseract --list-langs
# Doit afficher : ara, eng (et osd)
```

Si Tesseract n'est pas dans le `PATH`, noter le chemin complet (ex. `C:\Program Files\Tesseract-OCR\tesseract.exe`) — il sera configuré dans `.env`.

---

### 2 — Cloner le dépôt et préparer l'environnement

```powershell
git clone <url-du-repo>
cd CVision

# Créer et activer un environnement virtuel
python -m venv .venv
.venv\Scripts\Activate.ps1
```

---

### 3 — Installer les dépendances Python

```powershell
# Installation complète (backend + frontend + dev)
python -m pip install -r requirements/dev.txt

# OU installation séparée backend / frontend
python -m pip install -r requirements/backend.txt   # FastAPI, YOLOv8, Tesseract, OpenCV…
python -m pip install -r requirements/frontend.txt  # Gradio, httpx…
```

> **Note Python 3.14** : les versions épinglées dans `requirements/backend.txt`
> (PyTorch 2.15, Ultralytics 8.4) sont les seules qui fournissent des wheels
> pour Python 3.14. Ne pas changer ces versions.

---

### 4 — Configurer l'environnement

```powershell
copy .env.example .env
```

Éditer `.env` — paramètres essentiels :

```ini
MOCK_MODELS=false                                        # true = démo sans poids YOLO
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe  # vide si tesseract est dans PATH
VEHICLE_CONF=0.25
PLATE_CONF=0.20
```

---

### 5 — Lancer l'application

**Option A — Script tout-en-un (recommandé)**

```powershell
python start_app.py
```

Lance automatiquement le backend FastAPI sur le port **8008** et l'interface Gradio sur **7860**.

**Option B — Lancement séparé**

```powershell
# Terminal 1 — Backend API
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8008 --reload

# Terminal 2 — Interface Gradio
python frontend/gradio_app.py
```

**URLs :**
- 🖥️ Interface Gradio : http://127.0.0.1:7860
- 📖 Documentation API (Swagger) : http://127.0.0.1:8008/docs
- ❤️ Health check : http://127.0.0.1:8008/api/v1/health

---

## Démarrage avec Docker

### CPU (par défaut)

```bash
# Copier et adapter l'environnement
cp .env.example .env

# Construire et démarrer les deux services
docker compose up --build
```

Le frontend attend que le backend soit **healthy** (modèles chargés) avant de démarrer.
Le premier démarrage peut prendre ~60 s le temps du chargement des modèles YOLOv8.

### GPU (CUDA 12.4)

```bash
docker compose -f docker-compose.yml up --build \
  --build-arg DOCKERFILE=backend/Dockerfile.gpu
```

Ou modifier directement `docker-compose.yml` → `dockerfile: backend/Dockerfile.gpu`.

### URLs Docker

| Service | URL |
|---------|-----|
| Interface Gradio | http://localhost:7860 |
| API FastAPI | http://localhost:8008 |
| Swagger UI | http://localhost:8008/docs |

> **Important** : à l'intérieur du réseau Docker, le frontend contacte le backend
> via `http://backend:8008` (nom de service Docker), **pas** `127.0.0.1`.
> Ce mapping est géré automatiquement par `docker-compose.yml`.

### Volumes Docker persistants

| Volume local | Contenu |
|-------------|---------|
| `./data/` | Base SQLite, images annotées, recadrages de plaques, frames vidéo |
| `./models/` | Poids des modèles YOLOv8 (monté en lecture seule) |

---

## Configuration `.env`

| Variable | Défaut | Description |
|----------|--------|-------------|
| `MOCK_MODELS` | `false` | `true` = bypass YOLO (démo sans GPU) |
| `TESSERACT_CMD` | *(vide)* | Chemin complet vers `tesseract.exe` si pas dans PATH |
| `TESSERACT_LANGUAGES` | `ara+eng` | Langues OCR Tesseract |
| `VEHICLE_CONF` | `0.25` | Seuil de confiance détection véhicule |
| `PLATE_CONF` | `0.20` | Seuil de confiance détection plaque |
| `MAX_UPLOAD_MB` | `50` | Taille max upload image/vidéo |
| `ALERT_COOLDOWN_SECONDS` | `60` | Anti-doublon alertes watchlist |
| `ALPR_API_URL` | `http://127.0.0.1:8008` | URL backend (local) — Docker override via compose |
| `API_KEY` | `change-me` | Clé API (optionnelle) |
| `DATABASE_URL` | `sqlite:///./data/alpr.db` | Chemin SQLite |

---

## Structure du projet

```
CVision/
├── backend/
│   ├── app/
│   │   ├── api/v1/          # Endpoints FastAPI (analyze, watchlist, alerts…)
│   │   ├── core/            # Config, errors
│   │   ├── db/              # SQLAlchemy models & session
│   │   ├── enhancement/     # Prétraitement image (global + plaque multi-variantes)
│   │   ├── models_zoo/      # Registre YOLO + Tesseract OCR
│   │   ├── pipeline/        # Orchestrateur cascade, postprocess, matching watchlist
│   │   └── tests/
│   ├── Dockerfile            # CPU (python:3.11-slim + Tesseract)
│   └── Dockerfile.gpu        # GPU (pytorch/pytorch CUDA 12.4 + Tesseract)
├── frontend/
│   ├── gradio_app.py         # Interface Gradio (navbar + 5 onglets)
│   ├── api_client.py         # Client HTTP vers le backend
│   └── assets/gradio.css     # Thème & styles
├── models/
│   ├── vehicle_detector.pt   # Poids YOLOv8 détection véhicules
│   ├── plate_detector.pt     # Poids YOLOv8 détection plaques tunisiennes
│   └── enhancement_config.json
├── requirements/
│   ├── base.txt              # numpy, opencv, Pillow, pydantic…
│   ├── backend.txt           # FastAPI, uvicorn, torch, ultralytics, pytesseract…
│   ├── frontend.txt          # gradio, httpx, python-dotenv…
│   ├── dev.txt               # base + backend + frontend + pytest + ruff
│   └── system-debian.txt     # Paquets apt (libgl1, tesseract-ocr-ara…)
├── data/                     # Généré à l'exécution (ignoré par git)
│   ├── annotated/            # Images annotées
│   ├── crops/                # Recadrages plaques
│   ├── frames/               # Frames vidéo extraites
│   └── alpr.db               # Base SQLite
├── config.yaml               # Profils de plaques + seuils OCR
├── docker-compose.yml
├── start_app.py              # Lanceur local tout-en-un
└── .env.example              # Template de configuration
```

---

## Formats de plaques supportés

| Profil | Exemple | Description |
|--------|---------|-------------|
| Standard (arabe) | `180تونس4567` | Format national principal |
| Standard TU | `180 TU 4567` | Variante latine moderne |
| Standard TUN | `180 TUN 4567` | Variante latine ancienne |
| Régime suspensif RS | `RS 123456` | Régime douanier |
| Régime suspensif (arabe) | `ن.ت 123456` | Variante arabe RS |
| Étatique | `01-12345` | Véhicules de l'État |
| Corps diplomatique | `12 CD 3456` | CD / CMD / MD / PAT |
| Temporaire IT | `IT 123456` | Importation temporaire |
| Temporaire (arabe) | `خ.ت 123456` | Variante arabe IT |
| Moto | `123 T 456` | Plaque moto tunisienne |
| International | `AB123CD` | Fallback plaques étrangères |

---

## Tests

```powershell
# Tests unitaires (postprocess, matching, pipeline mock)
python -m pytest backend/app/tests -q

# Linter (backend + frontend)
python -m ruff check backend frontend

# Vérification syntaxe rapide
python -c "import ast; [ast.parse(open(f).read()) for f in ['backend/app/pipeline/orchestrator.py','frontend/gradio_app.py']]; print('OK')"
```

---

## Notes académiques

- Les modèles YOLOv8 ont été entraînés sur des datasets de plaques tunisiennes.
  Ils peuvent avoir des difficultés avec des plaques étrangères (faible confiance) —
  le **fallback morphologique** (Sobel + fermeture morphologique) prend le relais.
- L'OCR Tesseract est un baseline solide pour des plaques nettes et bien éclairées.
  Pour des conditions dégradées (flou, reflets, nuit), un modèle OCR dédié
  (CRNN, TrOCR) donnera de meilleures performances.
- L'amélioration d'image (filtre bilatéral, gamma adaptatif, CLAHE, unsharp mask)
  est appliquée avant chaque inférence et est configurable via `models/enhancement_config.json`.
