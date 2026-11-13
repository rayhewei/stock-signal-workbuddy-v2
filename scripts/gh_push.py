"""Push local commits to GitHub via the REST Git Data API.

The local proxy blocks CONNECT to github.com, so `git push` cannot work.
api.github.com is reachable, so we replicate the missing objects by hand:

    local git commit(s)  ->  blobs (base64)  ->  tree (base_tree=remote HEAD)
                          ->  commit          ->  PATCH refs/heads/main

Usage:
    python scripts/gh_push.py                # push everything not on origin/main
    python scripts/gh_push.py --path A --path B   # push specific paths only

The PAT is read from .gh_pat.tmp (gitignored) or $GH_TOKEN/$GITHUB_TOKEN.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
REPO = "rayhewei/stock-signal-workbuddy-v2"
BRANCH = "main"
API = f"https://api.github.com/repos/{REPO}"


def _pat() -> str:
    pat = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not pat:
        tmp = ROOT / ".gh_pat.tmp"
        if tmp.exists():
            pat = tmp.read_text(encoding="utf-8").strip()
    if not pat:
        sys.exit("no PAT: set GH_TOKEN or create .gh_pat.tmp")
    return pat


def _req(method: str, url: str, payload: dict | None = None, expect: tuple = (200, 201)) -> dict:
    hdrs = {
        "Authorization": f"Bearer {_pat()}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "stocklab-push",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    last = None
    for attempt in range(4):
        try:
            if payload is not None:
                r = requests.request(method, url, headers=hdrs, json=payload, timeout=60)
            else:
                r = requests.request(method, url, headers=hdrs, timeout=60)
            if r.status_code in (200, 201):
                return r.json() if r.text.strip() else {}
            if r.status_code in (403, 409) and "rate limit" not in r.text.lower():
                # transient secondary-rate / lock: back off and retry
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                time.sleep(2 ** attempt)
                continue
            sys.exit(f"HTTP {r.status_code} {method} {url}: {r.text[:300]}")
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(2 ** attempt)
    sys.exit(f"failed after retries {method} {url}: {last}")


def _remote_head() -> tuple[str, str]:
    """Return (commit_sha, tree_sha) for the branch head.

    The trees API requires a TREE sha in `base_tree`. Passing the commit sha
    there is accepted but silently drops the base, which produces a commit that
    contains only the pushed files and deletes everything else. That is exactly
    how a previous push wiped half the repo - so resolve both explicitly.
    """
    ref = _req("GET", f"{API}/git/ref/heads/{BRANCH}")
    commit_sha = ref["object"]["sha"]
    commit = _req("GET", f"{API}/git/commits/{commit_sha}")
    return commit_sha, commit["tree"]["sha"]


def _local_changed(base: str) -> list[tuple[str, str]]:
    """(path, status) for committed changes between a local base and HEAD.

    status is 'A'/'M' (blob to upload) or 'D' (file to delete remotely).
    """
    out = subprocess.run(
        ["git", "diff", "--name-status", base, "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    files = []
    for line in out.stdout.splitlines():
        if not line.strip():
            continue
        # Format: STATUS<tab>path  (or STATUS<tab>old->new for renames)
        status, _, rest = line.partition("\t")
        status = status[0]  # 'A', 'M', 'D' (rename 'R100' -> 'R')
        path = rest.split("\t")[-1].replace("\\", "/")
        if path:
            files.append((path, status))
    if not files:
        # fall back to worktree diff vs HEAD (uncommitted changes)
        out = subprocess.run(["git", "diff", "--name-status", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        for line in out.stdout.splitlines():
            if not line.strip():
                continue
            status, _, rest = line.partition("\t")
            path = rest.split("\t")[-1].replace("\\", "/")
            if path:
                files.append((path, status[0]))
        out2 = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True)
        files += [(l.replace("\\", "/"), "A") for l in out2.stdout.splitlines()
                  if l.strip() and not l.startswith(".workbuddy") and not l.startswith(".gh_pat")]
    return files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="base", default="HEAD~1", help="local base commit to diff against (default HEAD~1)")
    ap.add_argument("--message", default=None, help="commit message")
    ap.add_argument("--all", action="store_true", help="push every tracked file (repo repair)")
    args = ap.parse_args()

    remote_sha, remote_tree = _remote_head()
    if args.all:
        files = [(p.replace("\\", "/"), "A") for p in subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.splitlines() if p.strip()]
    else:
        files = _local_changed(args.base)
    if not files:
        print("nothing to push (local matches base)")
        return

    deletions = [f for f, s in files if s == "D"]
    uploads = [f for f, s in files if s != "D"]
    print(f"pushing {len(uploads)} files + {len(deletions)} deletions on top of remote {remote_sha[:10]} (base_tree {remote_tree[:10]})")
    # 1. blobs (deletions need no blob; a null sha in the tree entry removes the path)
    entries = []
    for f in uploads:
        content = (ROOT / f).read_bytes()
        b64 = base64.b64encode(content).decode()
        blob = _req("POST", f"{API}/git/blobs", {"content": b64, "encoding": "base64"})
        entries.append({"path": f, "mode": "100644", "type": "blob", "sha": blob["sha"]})
        print(f"  blob {f} ({len(content)} B)")
    for f in deletions:
        entries.append({"path": f, "mode": "100644", "type": "blob", "sha": None})
        print(f"  delete {f}")

    # 2. tree on top of the remote base TREE (not the commit)
    tree = _req("POST", f"{API}/git/trees", {"base_tree": remote_tree, "tree": entries})

    # 2b. Safety net: a tree that silently lost files is a deleted repo. Verify
    # that every file tracked locally exists in the new tree BEFORE moving the
    # ref, because a push that drops half the code base still returns 200.
    check = _req("GET", f"{API}/git/trees/{tree['sha']}?recursive=1")
    present = {t["path"] for t in check.get("tree", []) if t["type"] == "blob"}
    expected = {
        p.replace("\\", "/")
        for p in subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
        if p.strip()
    }
    lost = sorted(expected - present)
    if lost:
        sys.exit(f"ABORTED: new tree is missing {len(lost)} tracked files, ref not moved: {lost[:10]}")
    print(f"  tree verified: {len(present)} blobs, all {len(expected)} tracked files present")

    # 3. commit
    msg = args.message or subprocess.run(
        ["git", "log", "-1", "--pretty=%B"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    commit = _req(
        "POST",
        f"{API}/git/commits",
        {"message": msg, "tree": tree["sha"], "parents": [remote_sha]},
    )

    # 4. move the branch ref
    _req("PATCH", f"{API}/git/refs/heads/{BRANCH}", {"sha": commit["sha"], "force": False})
    print(f"pushed: {commit['sha'][:10]} -> {BRANCH} ({len(files)} files)")


if __name__ == "__main__":
    main()
