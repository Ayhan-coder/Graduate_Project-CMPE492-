#!/usr/bin/env python3
"""EduTerm AI — Unified Reviewer & Jury Launcher Hub (CMPE 492).

Single entry point for reviewers, advisors, and jury members to launch every
EduTerm AI application, open final deliverables, and run environment/verification
checks from one clean desktop interface. Uses only Python standard library
(tkinter + subprocess) with an automatic CLI fallback.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DELIVERABLES = [
    ("Final Report (PDF)", ROOT / "FINAL_TESLIM_22ARALIK" / "Gunder_AliAyhan_FinalReport.pdf"),
    ("A0 Poster (PDF)", ROOT / "FINAL_TESLIM_22ARALIK" / "Gunder_AliAyhan_Poster_A0.pdf"),
    ("Demo Video (YouTube)", "https://youtu.be/sgkebTDrK0I"),
    ("GitHub Wiki", "https://github.com/Ayhan-coder/Graduate_Project-CMPE492-/wiki"),
]

APPS = [
    {
        "key": "studio",
        "title": "EduTerm AI Studio",
        "subtitle": "Main bilingual lecture scaffolding, ASR, DAG, Socratic Tutor & Manimator (port 7860)",
        "cmd": [sys.executable, str(ROOT / "experiments" / "run_gui.py")],
        "cwd": ROOT / "experiments",
        "badge": "MAIN APP",
        "accent": "#4f46e5",
    },
    {
        "key": "asr_gold",
        "title": "Dual-Model ASR Gold Studio",
        "subtitle": "Side-by-side human-in-the-loop ASR transcription audit tool",
        "cmd": [sys.executable, str(ROOT / "experiments" / "gui" / "asr_gold_annotator.py")],
        "cwd": ROOT / "experiments",
        "badge": "ASR AUDIT",
        "accent": "#0284c7",
    },
    {
        "key": "annotator",
        "title": "Terminology Gold Annotator",
        "subtitle": "Gold-standard domain terminology labeling & review studio",
        "cmd": [sys.executable, str(ROOT / "experiments" / "gui" / "annotator.py")],
        "cwd": ROOT / "experiments",
        "badge": "LABELING",
        "accent": "#059669",
    },
]

CHECKS = [
    {
        "key": "check_env",
        "title": "Check Environment & GPU",
        "cmd": [sys.executable, str(ROOT / "experiments" / "check_env.py")],
        "cwd": ROOT,
    },
    {
        "key": "install_req",
        "title": "Install Requirements",
        "cmd": [sys.executable, "-m", "pip", "install", "-r", str(ROOT / "experiments" / "requirements.txt")],
        "cwd": ROOT,
    },
    {
        "key": "open_folder",
        "title": "Open Project Folder",
        "cmd": None,
        "cwd": ROOT,
    },
]


def open_target(target: Path | str) -> str:
    if isinstance(target, str) and target.startswith(("http://", "https://")):
        webbrowser.open(target)
        return f"Opened URL: {target}"
    p = Path(target)
    if not p.exists():
        return f"Not found: {p}"
    if sys.platform == "win32":
        os.startfile(str(p))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p)])
    return f"Opened: {p.name}"


def run_cli() -> None:
    print("=" * 64)
    print("  EduTerm AI — Reviewer & Jury Launcher Hub (CLI Mode)")
    print("  Bogazici University CMPE 492 | Ali Ayhan Gunder")
    print("=" * 64)
    items: list[tuple[str, object]] = []
    for a in APPS:
        items.append((f"[APP] {a['title']} — {a['subtitle']}", ("app", a)))
    for label, target in DELIVERABLES:
        items.append((f"[DOC] {label}", ("doc", target)))
    for c in CHECKS:
        if c["cmd"]:
            items.append((f"[CMD] {c['title']}", ("cmd", c)))
    for i, (desc, _) in enumerate(items, 1):
        print(f"  {i}. {desc}")
    print("  0. Exit")
    while True:
        try:
            choice = input("\nSelect option (0-{}): ".format(len(items))).strip()
        except (EOFError, KeyboardInterrupt):
            break
        if choice == "0" or not choice:
            break
        if not choice.isdigit() or not (1 <= int(choice) <= len(items)):
            print("Invalid choice.")
            continue
        kind, payload = items[int(choice) - 1][1]
        if kind == "doc":
            print(open_target(payload))  # type: ignore[arg-type]
        else:
            d = payload  # type: ignore[assignment]
            print(f"Running: {d['title']} (Ctrl+C to stop)...")
            try:
                subprocess.run(d["cmd"], cwd=str(d["cwd"]), check=False)
            except KeyboardInterrupt:
                print("\nStopped.")


def run_gui() -> None:
    import tkinter as tk
    from tkinter import scrolledtext

    BG = "#0b1120"
    CARD = "#131c31"
    CARD_BORDER = "#24324f"
    FG = "#f1f5f9"
    MUTED = "#94a3b8"
    ACCENT = "#6366f1"
    DANGER = "#dc2626"

    root = tk.Tk()
    root.title("EduTerm AI — Reviewer & Jury Hub (CMPE 492)")
    root.geometry("820x700")
    root.minsize(720, 620)
    root.configure(bg=BG)

    icon_path = ROOT / "desktop-app" / "assets" / "icon.ico"
    if sys.platform == "win32" and icon_path.exists():
        try:
            root.iconbitmap(str(icon_path))
        except Exception:
            pass

    procs: dict[str, subprocess.Popen] = {}
    app_buttons: dict[str, tk.Button] = {}
    log_q: queue.Queue[str] = queue.Queue()

    def log(msg: str) -> None:
        log_q.put(msg.rstrip() + "\n")

    def flush_logs() -> None:
        while True:
            try:
                line = log_q.get_nowait()
            except queue.Empty:
                break
            console.configure(state="normal")
            console.insert("end", line)
            console.see("end")
            console.configure(state="disabled")
        # Refresh running button labels
        for app in APPS:
            key = app["key"]
            p = procs.get(key)
            btn = app_buttons.get(key)
            if not btn:
                continue
            if p is not None and p.poll() is None:
                btn.configure(text="Stop", bg=DANGER, activebackground="#b91c1c")
            else:
                if p is not None:
                    procs.pop(key, None)
                btn.configure(text="Launch", bg=app["accent"], activebackground=app["accent"])
        root.after(250, flush_logs)

    def stream_output(key: str, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            log(f"[{key}] {line}")
        rc = proc.wait()
        log(f"[{key}] Process exited (code {rc}).")

    def stop_proc(key: str) -> None:
        p = procs.pop(key, None)
        if p is None or p.poll() is not None:
            return
        log(f"[{key}] Stopping process (PID {p.pid})...")
        try:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
            else:
                p.terminate()
        except Exception as exc:
            log(f"[{key}] Stop warning: {exc}")

    def toggle_app(app: dict) -> None:
        key = app["key"]
        p = procs.get(key)
        if p is not None and p.poll() is None:
            stop_proc(key)
            return
        log(f"[{key}] Starting {app['title']}...")
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            proc = subprocess.Popen(
                app["cmd"],
                cwd=str(app["cwd"]),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                creationflags=creationflags,
            )
            procs[key] = proc
            threading.Thread(target=stream_output, args=(key, proc), daemon=True).start()
        except Exception as exc:
            log(f"[{key}] Launch error: {exc}")

    def run_check(item: dict) -> None:
        if item["cmd"] is None:
            log(open_target(item["cwd"]))
            return
        key = item["key"]
        log(f"[{key}] Running {item['title']}...")
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            proc = subprocess.Popen(
                item["cmd"],
                cwd=str(item["cwd"]),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                creationflags=creationflags,
            )
            threading.Thread(target=stream_output, args=(key, proc), daemon=True).start()
        except Exception as exc:
            log(f"[{key}] Error: {exc}")

    def stop_all() -> None:
        for k in list(procs.keys()):
            stop_proc(k)

    def on_close() -> None:
        stop_all()
        root.destroy()

    # Header
    header = tk.Frame(root, bg=BG, padx=22, pady=16)
    header.pack(fill="x")
    tk.Label(
        header, text="EduTerm AI — Reviewer & Jury Hub",
        font=("Segoe UI", 18, "bold"), fg=FG, bg=BG, anchor="w"
    ).pack(fill="x")
    tk.Label(
        header,
        text="Boğaziçi University CMPE 492 • Single-click launcher for Studio, Audit Tools, Deliverables & Checks",
        font=("Segoe UI", 9.5), fg=MUTED, bg=BG, anchor="w"
    ).pack(fill="x", pady=(2, 0))

    # Section 1: Interactive Applications
    sec1 = tk.Frame(root, bg=BG, padx=22)
    sec1.pack(fill="x", pady=(4, 8))
    tk.Label(sec1, text="INTERACTIVE APPLICATIONS", font=("Segoe UI", 8.5, "bold"), fg="#818cf8", bg=BG).pack(anchor="w", pady=(0, 6))

    for app in APPS:
        card = tk.Frame(sec1, bg=CARD, highlightbackground=CARD_BORDER, highlightthickness=1, padx=14, pady=10)
        card.pack(fill="x", pady=4)
        left = tk.Frame(card, bg=CARD)
        left.pack(side="left", fill="both", expand=True)
        title_row = tk.Frame(left, bg=CARD)
        title_row.pack(anchor="w")
        tk.Label(title_row, text=app["title"], font=("Segoe UI", 11, "bold"), fg=FG, bg=CARD).pack(side="left")
        tk.Label(
            title_row, text=f"  {app['badge']}  ", font=("Consolas", 8, "bold"),
            fg="#e0e7ff", bg=app["accent"]
        ).pack(side="left", padx=(8, 0))
        tk.Label(left, text=app["subtitle"], font=("Segoe UI", 9), fg=MUTED, bg=CARD, anchor="w").pack(anchor="w", pady=(2, 0))
        btn = tk.Button(
            card, text="Launch", width=11, font=("Segoe UI", 9.5, "bold"),
            fg="#ffffff", bg=app["accent"], activebackground=app["accent"], activeforeground="#ffffff",
            relief="flat", cursor="hand2", pady=6,
            command=lambda a=app: toggle_app(a),
        )
        btn.pack(side="right", padx=(10, 0))
        app_buttons[app["key"]] = btn

    # Section 2: Final Deliverables
    sec2 = tk.Frame(root, bg=BG, padx=22)
    sec2.pack(fill="x", pady=(6, 8))
    tk.Label(sec2, text="FINAL DELIVERABLES & DOCS", font=("Segoe UI", 8.5, "bold"), fg="#38bdf8", bg=BG).pack(anchor="w", pady=(0, 6))
    doc_row = tk.Frame(sec2, bg=BG)
    doc_row.pack(fill="x")
    for label, target in DELIVERABLES:
        tk.Button(
            doc_row, text=label, font=("Segoe UI", 9, "bold"),
            fg=FG, bg=CARD, activebackground="#1e293b", activeforeground=FG,
            highlightbackground=CARD_BORDER, highlightthickness=1, relief="flat", cursor="hand2",
            padx=12, pady=8,
            command=lambda t=target: log(open_target(t)),
        ).pack(side="left", expand=True, fill="x", padx=3)

    # Section 3: Environment & Utilities
    sec3 = tk.Frame(root, bg=BG, padx=22)
    sec3.pack(fill="x", pady=(4, 8))
    tk.Label(sec3, text="ENVIRONMENT & UTILITIES", font=("Segoe UI", 8.5, "bold"), fg="#34d399", bg=BG).pack(anchor="w", pady=(0, 6))
    chk_row = tk.Frame(sec3, bg=BG)
    chk_row.pack(fill="x")
    for item in CHECKS:
        tk.Button(
            chk_row, text=item["title"], font=("Segoe UI", 9),
            fg=FG, bg=CARD, activebackground="#1e293b", activeforeground=FG,
            relief="flat", cursor="hand2", padx=10, pady=7,
            command=lambda it=item: run_check(it),
        ).pack(side="left", expand=True, fill="x", padx=3)
    tk.Button(
        chk_row, text="Stop All", font=("Segoe UI", 9, "bold"),
        fg="#fecaca", bg="#450a0a", activebackground="#7f1d1d", activeforeground="#ffffff",
        relief="flat", cursor="hand2", padx=12, pady=7, command=stop_all,
    ).pack(side="left", padx=(6, 0))

    # Live Console
    sec4 = tk.Frame(root, bg=BG, padx=22, pady=(4, 16))
    sec4.pack(fill="both", expand=True)
    tk.Label(sec4, text="LIVE OUTPUT", font=("Segoe UI", 8.5, "bold"), fg=MUTED, bg=BG).pack(anchor="w", pady=(0, 4))
    console = scrolledtext.ScrolledText(
        sec4, height=10, bg="#060a14", fg="#cbd5e1", insertbackground=FG,
        font=("Consolas", 9), relief="flat", state="disabled", wrap="word"
    )
    console.pack(fill="both", expand=True)

    log(f"Workspace: {ROOT}")
    log("Ready. Click 'Launch' on any tool above — closing this window stops all spawned servers.")

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.after(200, flush_logs)
    root.mainloop()


if __name__ == "__main__":
    if "--cli" in sys.argv:
        run_cli()
    else:
        try:
            run_gui()
        except Exception as exc:
            print(f"[Launcher] GUI unavailable ({exc}), switching to CLI mode...")
            run_cli()
