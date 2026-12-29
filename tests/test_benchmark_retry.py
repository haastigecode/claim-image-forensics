"""scripts/run_benchmark_retry.sh with a stand-in for evaluation.benchmark (no models, no network)."""
import os
import stat
import subprocess

from conftest import REPO

SCRIPT = REPO / "scripts" / "run_benchmark_retry.sh"

# Stand-in "python": records its arguments, fails as told by FAKE_PLAN (one exit code per attempt).
FAKE = r"""#!/usr/bin/env bash
n=$(( $(cat "$FAKE_STATE" 2>/dev/null || echo 0) + 1 )); echo $n > "$FAKE_STATE"
echo "$@" >> "$FAKE_ARGS"
out=""; prev=""
for a in "$@"; do [ "$prev" = "--out" ] || [ "$prev" = "--resume" ] && out="$a"; prev="$a"; done
mkdir -p "$out"; echo '{"parameters": {}}' > "$out/run.json"
code=$(echo "$FAKE_PLAN" | cut -d, -f$n)
[ "$code" = "config" ] && { echo "error: cannot resume with different parameters"; exit 1; }
echo "attempt $n"; exit ${code:-0}
"""


def _run(tmp_path, plan, *args):
    fake = tmp_path / "fakepython"
    fake.write_text(FAKE)
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "PYTHON": str(fake), "FAKE_PLAN": plan, "FAKE_STATE": str(tmp_path / "state"),
           "FAKE_ARGS": str(tmp_path / "args"), "RETRY_WAIT": "0", "MAX_TRIES": "3"}
    out = tmp_path / "run"
    result = subprocess.run(["bash", str(SCRIPT), str(out), *args], env=env, capture_output=True, text=True)
    calls = (tmp_path / "args").read_text().splitlines() if (tmp_path / "args").exists() else []
    return result, calls, out


def test_killed_run_is_resumed_with_the_same_arguments(tmp_path):
    result, calls, out = _run(tmp_path, "137,0", "--core", "--limit", "10")
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls[0].startswith(f"-m evaluation.benchmark --out {out} --core --limit 10")
    assert calls[1].startswith(f"-m evaluation.benchmark --resume {out} --core --limit 10")
    log = (out / "retry.log").read_text()
    assert "killed (SIGKILL; usually out of memory)" in log and "finished (attempt 2)" in log


def test_configuration_error_is_not_retried(tmp_path):
    result, calls, out = _run(tmp_path, "config", "--core")
    assert result.returncode == 1 and len(calls) == 1
    assert "configuration error, not retrying" in (out / "retry.log").read_text()


def test_gives_up_after_max_tries(tmp_path):
    result, calls, out = _run(tmp_path, "139,139,139", "--core")
    assert result.returncode == 1 and len(calls) == 3
    assert "giving up after 3 attempts" in (out / "retry.log").read_text()


def test_out_and_resume_arguments_are_refused(tmp_path):
    result, calls, _ = _run(tmp_path, "0", "--resume", "x")
    assert result.returncode == 2 and not calls
