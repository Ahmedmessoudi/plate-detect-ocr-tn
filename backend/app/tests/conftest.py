"""Les tests tournent en mode simulé, quel que soit le contenu de .env.

Les variables d'environnement priment sur le fichier .env dans pydantic-settings ; elles doivent
être posées avant le premier import de ``backend.app.core.config`` (d'où ce conftest).
"""
import os

os.environ["MOCK_MODELS"] = "true"
os.environ["MOCK_OCR"] = "true"
os.environ["OCR_BACKEND"] = "mock"
