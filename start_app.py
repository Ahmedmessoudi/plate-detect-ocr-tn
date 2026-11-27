import os
import sys
import threading
import time
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "frontend") not in sys.path:
    sys.path.insert(0, str(ROOT / "frontend"))

os.environ["ALPR_API_URL"] = "http://127.0.0.1:8008"

import uvicorn


def run_backend():
    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8008, log_level="warning")


def main():
    print("[1/2] Démarrage du serveur Backend FastAPI sur http://127.0.0.1:8008 ...")
    backend_thread = threading.Thread(target=run_backend, daemon=True)
    backend_thread.start()

    time.sleep(3.0)

    print("[2/2] Démarrage de l'interface Gradio Professionnelle sur http://127.0.0.1:7860 ...")
    from frontend.gradio_app import CSS, THEME, build

    demo = build()
    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True,
        theme=THEME,
        css=CSS,
    )


if __name__ == "__main__":
    main()
