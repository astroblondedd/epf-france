"""The Vercel bundle must run without the training stack, and the schedule must be in Paris time."""
import re
import subprocess
import sys

from deploy.build_vercel import ROOT, assemble

HEAVY = ("lightgbm", "sklearn", "scipy", "cvxpy", "pandas", "pyarrow", "matplotlib", "joblib", "holidays")
PROBE = f"""
import sys
sys.path.insert(0, ".")
for name in {HEAVY!r}:
    sys.modules[name] = None          # importing it now fails
from fastapi.testclient import TestClient
from main import app
c = TestClient(app)
assert c.get("/").text == "home"
assert c.get("/health").json()["status"] == "ok"
assert c.get("/api/desk").json()["day"]["status"] == "backtest"
r = c.post("/api/dispatch/what-if", json={{"delivery_date": "2026-05-01", "power_mw": 20}})
assert r.status_code == 200 and r.json()["plans"]["cvar"]["pnl"] > 0
"""


def test_bundle_runs_without_heavy_libraries(tmp_path):
    bundle = tmp_path / "vercel"
    assemble(bundle)
    (bundle / "home.html").write_text("home")
    env = {"APP_DATABASE": str(tmp_path / "x.sqlite3"), "PATH": ""}
    done = subprocess.run([sys.executable, "-c", PROBE], cwd=bundle, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    names = {p.name for p in bundle.rglob("*")}
    assert not names & {"history.parquet", "lgbm_history.parquet", "live.py", "jobs.py"}
    manifest = (bundle / "pyproject.toml").read_text()
    assert not any(name in manifest for name in (*HEAVY, "scikit-learn"))
    assert sum(p.stat().st_size for p in bundle.rglob("*") if p.is_file()) < 10e6


def test_schedule_is_paris_time():
    text = (ROOT / ".github" / "workflows" / "daily_auction_cron.yml").read_text()
    found = re.findall(r'- cron: "([^"]+)".*\n\s+timezone: "([^"]+)"', text)
    assert found == [(c, "Europe/Paris") for c in (
        "30 1 * * *", "30 4 * * *", "30 7 * * *", "30 10 * * *", "15 11 * * *", "30 14 * * *", "0 18 * * *")]
    # every schedule that is not listed as a grade run locks
    assert text.count("""contains(fromJSON('["30 14 * * *", "0 18 * * *"]'), github.event.schedule) && 'grade') || 'lock'""") == 2
