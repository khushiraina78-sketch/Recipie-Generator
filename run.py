#!/usr/bin/env python3
"""
run.py  –  Convenience launcher for the Recipe RAG Agent.
Starts Flask (backend) and Streamlit (frontend) in separate processes.

Usage:
  python run.py                 # start both
  python run.py --flask-only    # Flask only
  python run.py --streamlit-only # Streamlit only
"""
from __future__ import annotations

import sys
import time
import signal
import argparse
import subprocess
from pathlib import Path

BASE = Path(__file__).parent


def start_flask():
    print("🚀  Starting Flask backend on http://127.0.0.1:5000 …")
    return subprocess.Popen(
        [sys.executable, str(BASE / "app.py")],
        cwd=str(BASE),
    )


def start_streamlit():
    print("🌐  Starting Streamlit UI on http://127.0.0.1:8501 …")
    return subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run",
            str(BASE / "streamlit_app.py"),
            "--server.port", "8501",
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
        ],
        cwd=str(BASE),
    )


def main():
    parser = argparse.ArgumentParser(description="Recipe RAG Agent launcher")
    parser.add_argument("--flask-only",     action="store_true")
    parser.add_argument("--streamlit-only", action="store_true")
    args = parser.parse_args()

    procs = []

    if not args.streamlit_only:
        procs.append(start_flask())
        time.sleep(2)   # give Flask a moment to boot before Streamlit tries to connect

    if not args.flask_only:
        procs.append(start_streamlit())

    if not procs:
        print("Nothing to start.")
        return

    print("\n" + "─" * 60)
    print("  🍽️  Recipe RAG Agent is running!")
    if not args.streamlit_only:
        print("  Flask  API : http://127.0.0.1:5000")
        print("  Web    UI  : http://127.0.0.1:5000  (Flask HTML)")
    if not args.flask_only:
        print("  Streamlit  : http://127.0.0.1:8501")
    print("  Press Ctrl+C to stop all services.")
    print("─" * 60 + "\n")

    def handle_exit(sig, frame):
        print("\n🛑  Shutting down…")
        for p in procs:
            p.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT,  handle_exit)
    signal.signal(signal.SIGTERM, handle_exit)

    for p in procs:
        p.wait()


if __name__ == "__main__":
    main()
