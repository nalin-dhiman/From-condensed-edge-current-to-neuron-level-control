#!/usr/bin/env python3
"""Verify and build the explorer; optionally publish it to the gh-pages branch.

No account tokens are read by this script. Git uses the maintainer's ordinary
authentication and commit identity. Remote history is never force-pushed.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd=ROOT, **kwargs):
    return subprocess.run(args, cwd=cwd, check=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--push", action="store_true", help="Commit the generated site and push to origin/gh-pages")
    parser.add_argument("--browser-check", action="store_true", help="Also run the optional Playwright browser checks")
    args = parser.parse_args()
    if args.push:
        status = run("git", "status", "--porcelain", capture_output=True, text=True).stdout
        if status.strip():
            raise SystemExit("Commit the source changes before publishing.")
    destination = ROOT / "_site"
    run(sys.executable, "scripts/build_explorer.py", "--check", "--site-dir", str(destination))
    run(sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_explorer_export.py", "-v")
    run("node", "--test", "tests/test_route_toy.cjs")
    run("node", "--test", "tests/test_graph_engine.cjs")
    if args.browser_check:
        run(sys.executable, "tests/explorer_browser_smoke.py", "--site-dir", str(destination))
        run(sys.executable, "tests/graph_lab_browser.py", "--site-dir", str(destination))
        run(sys.executable, "tests/historical_browser.py", "--site-dir", str(destination))
    if not args.push:
        print("Verified site prepared in _site/. Use --push to publish it.")
        return
    run("git", "fetch", "origin", "gh-pages:refs/remotes/origin/gh-pages")
    with tempfile.TemporaryDirectory(prefix="connectome-pages-") as temporary:
        checkout = Path(temporary) / "checkout"
        run("git", "worktree", "add", "--detach", str(checkout), "origin/gh-pages")
        try:
            # Overlay the generated files. Existing domain configuration and
            # other published files are retained.
            shutil.copytree(destination, checkout, dirs_exist_ok=True)
            run("git", "add", ".", cwd=checkout)
            changed = run("git", "diff", "--cached", "--name-only", cwd=checkout, capture_output=True, text=True).stdout
            if not changed.strip():
                print("The published branch already contains this build.")
                return
            source_commit = run("git", "rev-parse", "--short", "HEAD", capture_output=True, text=True).stdout.strip()
            run("git", "commit", "-m", f"Publish connectome explorer from {source_commit}", cwd=checkout)
            run("git", "push", "origin", "HEAD:gh-pages", cwd=checkout)
            print("Explorer pushed to gh-pages. GitHub Pages will publish the branch.")
        finally:
            run("git", "worktree", "remove", str(checkout))


if __name__ == "__main__":
    main()
