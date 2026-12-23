"""Assemble the site and the API as one small Vercel project: ``python -m deploy.build_vercel``.

The function only reads the ledger and solves small dispatch problems. Training, plotting and data libraries
(LightGBM, scikit-learn, SciPy, CVXPY, pandas, matplotlib) stay out, and so do the files only the daily jobs
need. Everything that goes in is listed here.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "build" / "vercel"
RUNTIME = ("fastapi", "highspy", "numpy", "psycopg", "sqlalchemy", "tzdata")
MODULES = ("app/__init__.py", "src/__init__.py", "src/config.py", "src/optimization/__init__.py",
           "src/optimization/settlement.py")
DATA = ("app/data/backtest.json", "app/data/backtest.npz")


def manifest() -> str:
    """Runtime dependencies, pinned to the versions the tests ran with."""
    names = {"psycopg": "psycopg[binary]"}
    pins = "\n".join(f'    "{names.get(name, name)}=={version(name)}",' for name in RUNTIME)
    return ('[project]\nname = "epf-france-desk"\nversion = "2.0.0"\nrequires-python = "~=3.13.0"\n'
            f'dependencies = [\n{pins}\n]\n\n[tool.vercel]\nentrypoint = "main:app"\n')


def assemble(output: Path) -> None:
    """Everything except the web site."""
    ignored = shutil.ignore_patterns("__pycache__")
    shutil.copytree(ROOT / "deploy" / "vercel", output, ignore=ignored)
    shutil.copytree(ROOT / "app" / "api", output / "app" / "api", ignore=ignored)
    for name in (*MODULES, *DATA):
        (output / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, output / name)
    (output / "pyproject.toml").write_text(manifest(), "utf-8")


def build_site(target: Path) -> None:
    npm = shutil.which("npm")
    if not npm:
        raise SystemExit("npm was not found on PATH")
    web = ROOT / "app" / "web"
    if not (web / "node_modules").exists():
        subprocess.run([npm, "ci"], cwd=web, check=True)
    subprocess.run([npm, "run", "build", "--", "--outDir", str(target), "--emptyOutDir"], cwd=web,
                   env=dict(os.environ), check=True)


def main() -> None:
    link = OUTPUT / ".vercel"          # keep the link to the Vercel project between builds
    saved = {p.name: p.read_bytes() for p in link.glob("*.json")} if link.is_dir() else {}
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    assemble(OUTPUT)
    build_site(OUTPUT / "public")
    shutil.move(OUTPUT / "public" / "index.html", OUTPUT / "home.html")
    for name, content in saved.items():
        link.mkdir(exist_ok=True)
        (link / name).write_bytes(content)
    size = sum(f.stat().st_size for f in OUTPUT.rglob("*") if f.is_file())
    print(f"Ready to deploy: {OUTPUT} ({size / 1e6:.1f} MB before dependencies)")


if __name__ == "__main__":
    main()
