from importlib.metadata import version
from pathlib import Path

packages = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "joblib",
    "fastapi",
    "uvicorn",
    "pydantic",
    "streamlit",
    "plotly",
    "requests",
    "threadpoolctl"
]

requirements = [
    f"{package}=={version(package)}"
    for package in packages
]

Path("requirements-runtime.txt").write_text(
    "\n".join(requirements) + "\n",
    encoding="utf-8"
)

print("Runtime requirements exported successfully")
