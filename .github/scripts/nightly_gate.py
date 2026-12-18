"""Decide whether this CI run tests anything new; print the outputs for $GITHUB_OUTPUT.

Every run that tests something has a job named "Tested: <key>". The key is this
commit plus the revision of every upstream package of the stack (UPSTREAM, in
dependency order) that the run builds against:

- a push, dispatch or release run builds against what this package declares (a
  pinned git revision between releases, else a version range, keyed by the
  lowest release it allows);
- a scheduled run builds against the upstream packages' current main, so a
  commit to pylmcf reruns the whole stack the next night (upstream_main.py
  rewrites the requirements in each job).

A scheduled run whose key some recent run of this workflow on the branch
already tested (and that finished, success or failure) is skipped. Any error
reading the API runs the tests anyway.

Outputs: run (true/false), key, upstream ("name=sha ..." on a scheduled run,
else empty).
"""
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

API = "https://api.github.com"
SCRIPTS = Path(__file__).resolve().parent


def get(path):
    req = urllib.request.Request(API + path, headers={
        "Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
        "Accept": "application/vnd.github+json",
    })
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def declared_ref(name):
    return subprocess.check_output(
        [sys.executable, str(SCRIPTS / "pinned_requirement.py"), name, "--ref"], text=True
    ).strip()


def already_tested(key):
    repo, run_id = os.environ["GITHUB_REPOSITORY"], int(os.environ["GITHUB_RUN_ID"])
    wf = get(f"/repos/{repo}/actions/runs/{run_id}")["workflow_id"]
    branch = os.environ["GITHUB_REF_NAME"]
    runs = get(f"/repos/{repo}/actions/workflows/{wf}/runs"
               f"?branch={branch}&status=completed&per_page=30")["workflow_runs"]
    for r in runs:
        if r["id"] == run_id or r["event"] not in ("push", "schedule"):
            continue
        if r["conclusion"] not in ("success", "failure"):
            continue
        jobs = get(f"/repos/{repo}/actions/runs/{r['id']}/jobs?per_page=100")["jobs"]
        if any(j["name"] == "Tested: " + key for j in jobs):
            print(f"Run {r['id']} ({r['event']}, {r['conclusion']}) already tested {key}",
                  file=sys.stderr)
            return True
    return False


def main():
    event = os.environ["GITHUB_EVENT_NAME"]
    sha = os.environ["GITHUB_SHA"]
    owner = os.environ["GITHUB_REPOSITORY_OWNER"]
    names = os.environ.get("UPSTREAM", "").split()
    nightly = event == "schedule"
    run, upstream = True, ""
    try:
        if nightly:
            refs = {n: get(f"/repos/{owner}/{n}/commits/main")["sha"] for n in names}
            upstream = " ".join(f"{n}={s}" for n, s in refs.items())
        else:
            refs = {n: declared_ref(n) for n in names}
        key = " ".join([sha[:12]] + [f"{n}={r[:12]}" for n, r in refs.items()])
        print(f"Testing {key}" + (" (upstream main)" if nightly and names else ""),
              file=sys.stderr)
        if nightly and already_tested(key):
            run = False
    except Exception as exc:  # noqa: BLE001 -- fail open: test rather than skip
        print(f"::warning::Change check failed ({exc}); running the tests.", file=sys.stderr)
        key = sha[:12] + (" upstream=unknown" if names else "")
    print(f"run={'true' if run else 'false'}")
    print(f"key={key}")
    print(f"upstream={upstream}")


if __name__ == "__main__":
    main()
