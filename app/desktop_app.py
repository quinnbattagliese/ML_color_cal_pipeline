#!/usr/bin/env python3
"""Tkinter desktop interface for the SampleTest color workflow."""

from __future__ import annotations

from datetime import datetime
import math
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import webbrowser
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText


ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine"
WORKSPACE = ROOT / "workspace"
EXAMPLES = ROOT / "examples" / "current_results"


def run_name(prefix: str) -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


class WorkflowApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("SampleTest · Color Calibration Workflow")
        self.root.geometry("1180x880")
        self.root.minsize(920, 680)
        WORKSPACE.mkdir(parents=True, exist_ok=True)

        self.messages: queue.Queue[tuple[str, object]] = queue.Queue()
        self.process: subprocess.Popen[str] | None = None
        self.running = False
        self.widgets_to_lock: list[tk.Widget] = []

        shell = ttk.Frame(root, padding=10)
        shell.pack(fill="both", expand=True)
        shell.rowconfigure(1, weight=1)
        shell.rowconfigure(3, weight=1)
        shell.columnconfigure(0, weight=1)

        ttk.Label(
            shell,
            text="Choose a stage. Each button calls the included original scripts; the workflow wrapper only organizes files and preserves IDs.",
            wraplength=1120,
        ).grid(row=0, column=0, sticky="ew", pady=(0, 8))

        self.tabs = ttk.Notebook(shell)
        self.tabs.grid(row=1, column=0, sticky="nsew")
        self.measure_tab = ttk.Frame(self.tabs, padding=12)
        self.train_tab = ttk.Frame(self.tabs, padding=12)
        self.targets_tab = ttk.Frame(self.tabs, padding=12)
        self.analysis_tab = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(self.measure_tab, text="1 · Measure Spectra")
        self.tabs.add(self.train_tab, text="2 · Train Models")
        self.tabs.add(self.targets_tab, text="3 · Get Targets")
        self.tabs.add(self.analysis_tab, text="4 · Analyze & Plot")

        self._build_measure_tab()
        self._build_train_tab()
        self._build_targets_tab()
        self._build_analysis_tab()

        ttk.Separator(shell).grid(row=2, column=0, sticky="ew", pady=(10, 6))
        log_header = ttk.Frame(shell)
        log_header.grid(row=3, column=0, sticky="nsew")
        log_header.rowconfigure(1, weight=1)
        log_header.columnconfigure(0, weight=1)
        toolbar = ttk.Frame(log_header)
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        ttk.Label(toolbar, text="Run log").pack(side="left")
        self.status = ttk.Label(toolbar, text="Ready")
        self.status.pack(side="left", padx=12)
        self.stop_button = ttk.Button(toolbar, text="Stop current step", command=self.stop_process, state="disabled")
        self.stop_button.pack(side="right")
        self.log = ScrolledText(log_header, height=12, wrap="word", state="disabled")
        self.log.grid(row=1, column=0, sticky="nsew")

        self.root.after(100, self._poll_messages)
        self._log(f"Package folder: {ROOT}\nWorkspace: {WORKSPACE}\n")

    def _section_label(self, parent: ttk.Frame, text: str, row: int) -> None:
        ttk.Label(parent, text=text, font=("TkDefaultFont", 12, "bold")).grid(
            row=row, column=0, columnspan=3, sticky="w", pady=(4, 10)
        )

    def _add_path_row(self, parent: ttk.Frame, label: str, variable: tk.StringVar,
                      row: int, *, mode: str = "file", filetypes=None,
                      default: Path | None = None) -> ttk.Entry:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
        entry = ttk.Entry(parent, textvariable=variable, width=90)
        entry.grid(row=row, column=1, sticky="ew", pady=4)
        parent.columnconfigure(1, weight=1)
        if default is not None and not variable.get():
            variable.set(str(default))

        def current_dir() -> str:
            current = Path(variable.get()).expanduser() if variable.get() else ROOT
            return str(current if current.is_dir() else current.parent)

        def browse(kind: str) -> None:
            if kind == "folder":
                selected = filedialog.askdirectory(initialdir=current_dir())
            else:
                selected = filedialog.askopenfilename(
                    initialdir=current_dir(),
                    filetypes=filetypes or [("CSV and TSV", "*.csv *.tsv *.tab"), ("All files", "*.*")],
                )
            if selected:
                variable.set(selected)

        if mode == "file_or_folder":
            file_button = ttk.Button(parent, text="File…", command=lambda: browse("file"))
            folder_button = ttk.Button(parent, text="Folder…", command=lambda: browse("folder"))
            file_button.grid(row=row, column=2, sticky="e", padx=(8, 2), pady=4)
            folder_button.grid(row=row, column=3, sticky="e", padx=(2, 0), pady=4)
            self.widgets_to_lock.extend([entry, file_button, folder_button])
        else:
            button = ttk.Button(parent, text="Browse…", command=lambda: browse(mode))
            button.grid(row=row, column=2, sticky="e", padx=(8, 0), pady=4)
            self.widgets_to_lock.extend([entry, button])
        return entry

    def _add_labeled_entry(self, parent: ttk.Frame, label: str, variable: tk.StringVar,
                           row: int, column: int = 0, width: int = 18) -> ttk.Entry:
        ttk.Label(parent, text=label).grid(row=row, column=column, sticky="w", padx=(0, 6), pady=4)
        entry = ttk.Entry(parent, textvariable=variable, width=width)
        entry.grid(row=row, column=column + 1, sticky="w", padx=(0, 14), pady=4)
        self.widgets_to_lock.append(entry)
        return entry

    def _build_measure_tab(self) -> None:
        tab = self.measure_tab
        self._section_label(tab, "Measure an RGB table with the PhotoResearch instrument", 0)
        ttk.Label(
            tab,
            text="Select an ID,R,G,B TSV (the target mapper exports this format). Measurements are saved as long-format spectra: rep,id,r,g,b,nm,power.",
            wraplength=1040,
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 8))
        self.rgb_tsv = tk.StringVar()
        self.spectra_out = tk.StringVar()
        self._add_path_row(tab, "Input RGB TSV", self.rgb_tsv, 2, filetypes=[("TSV", "*.tsv"), ("All files", "*.*")])
        self._add_path_row(tab, "Output spectra CSV", self.spectra_out, 3, filetypes=[("CSV", "*.csv")])

        settings = ttk.Frame(tab)
        settings.grid(row=4, column=0, columnspan=3, sticky="w", pady=6)
        self.photometer = tk.StringVar(value="PR655")
        self.port = tk.StringVar(value="/dev/cu.usbmodem1101")
        self.reps = tk.StringVar(value="1")
        self.waittime = tk.StringVar(value="3.0")
        self.time_between = tk.StringVar(value="1.0")
        self.screen_w = tk.StringVar(value="2560")
        self.screen_h = tk.StringVar(value="1600")
        self.on_timer = tk.BooleanVar(value=False)
        ttk.Label(settings, text="Photometer").grid(row=0, column=0, sticky="w")
        self.photometer_box = ttk.Combobox(settings, textvariable=self.photometer, values=("PR655", "PR670"), width=10, state="readonly")
        self.photometer_box.grid(row=0, column=1, sticky="w", padx=(4, 14))
        self._add_labeled_entry(settings, "Serial port", self.port, 0, 2, 26)
        self._add_labeled_entry(settings, "Repetitions", self.reps, 1, 0, 8)
        self._add_labeled_entry(settings, "Wait (s)", self.waittime, 1, 2, 8)
        self._add_labeled_entry(settings, "Screen width", self.screen_w, 2, 0, 8)
        self._add_labeled_entry(settings, "Screen height", self.screen_h, 2, 2, 8)
        self._add_labeled_entry(settings, "Time between (s)", self.time_between, 3, 0, 8)
        timer = ttk.Checkbutton(settings, text="Use fixed timer", variable=self.on_timer)
        timer.grid(row=3, column=2, sticky="w", pady=4)
        self.widgets_to_lock.extend([self.photometer_box, timer])

        actions = ttk.Frame(tab)
        actions.grid(row=5, column=0, columnspan=3, sticky="w", pady=(12, 0))
        button = ttk.Button(actions, text="Start measurement", command=self.start_measurement)
        button.pack(side="left")
        open_button = ttk.Button(actions, text="Open measurement folder", command=lambda: self.open_path(WORKSPACE / "01_spectra"))
        open_button.pack(side="left", padx=8)
        self.widgets_to_lock.extend([button, open_button])
        ttk.Label(
            tab,
            text="Requires the PR655/PR670 hardware, a configured display, PsychoPy, and the PhotoResearch driver package in this Python environment. Press q in the presentation window to quit.",
            wraplength=1040,
        ).grid(row=6, column=0, columnspan=3, sticky="w", pady=(14, 0))

    def _build_train_tab(self) -> None:
        tab = self.train_tab
        self._section_label(tab, "Fit the existing XYZ ↔ RGB MLP models", 0)
        ttk.Label(
            tab,
            text="The original trainer accepts raw spectra or precomputed XYZ CSVs. It keeps repetitions and performs the existing ID-disjoint split. Choose all files that belong to this one model.",
            wraplength=1040,
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 8))
        self.train_files = tk.StringVar()
        files_row = ttk.Frame(tab)
        files_row.grid(row=2, column=0, columnspan=3, sticky="ew", pady=4)
        files_row.columnconfigure(1, weight=1)
        ttk.Label(files_row, text="Training inputs").grid(row=0, column=0, sticky="w", padx=(0, 8))
        ttk.Entry(files_row, textvariable=self.train_files, width=90).grid(row=0, column=1, sticky="ew")

        def choose_training_files() -> None:
            selected = filedialog.askopenfilenames(
                initialdir=str(ROOT / "examples" / "training_inputs"),
                filetypes=[("CSV or TSV", "*.csv *.tsv"), ("All files", "*.*")],
            )
            if selected:
                self.train_files.set(" | ".join(selected))

        choose_button = ttk.Button(files_row, text="Choose files…", command=choose_training_files)
        choose_button.grid(row=0, column=2, padx=(8, 0))
        self.widgets_to_lock.extend([files_row.winfo_children()[1], choose_button])

        self.model_name = tk.StringVar(value="hex_lattice_52")
        self.train_cmf = tk.StringVar(value="1931")
        self.model_out = tk.StringVar(value=str(WORKSPACE / "02_models" / "hex_lattice_52"))
        settings = ttk.Frame(tab)
        settings.grid(row=3, column=0, columnspan=3, sticky="w", pady=6)
        self._add_labeled_entry(settings, "Model folder name", self.model_name, 0, 0, 26)
        ttk.Label(settings, text="Training CMF").grid(row=0, column=2, sticky="w")
        cmf_box = ttk.Combobox(settings, textvariable=self.train_cmf, values=("1931", "cie_judd"), width=14, state="readonly")
        cmf_box.grid(row=0, column=3, sticky="w", padx=(4, 14))
        self.widgets_to_lock.append(cmf_box)
        self._add_path_row(tab, "Output model folder", self.model_out, 4, mode="folder")
        actions = ttk.Frame(tab)
        actions.grid(row=5, column=0, columnspan=3, sticky="w", pady=(12, 0))
        train_button = ttk.Button(actions, text="Train model", command=self.start_training)
        train_button.pack(side="left")
        browse_button = ttk.Button(actions, text="Open models folder", command=lambda: self.open_path(WORKSPACE / "02_models"))
        browse_button.pack(side="left", padx=8)
        self.widgets_to_lock.extend([train_button, browse_button])
        ttk.Separator(tab).grid(row=6, column=0, columnspan=3, sticky="ew", pady=16)
        ttk.Label(tab, text="Training-set optimization", font=("TkDefaultFont", 11, "bold")).grid(row=7, column=0, sticky="w")
        ttk.Label(tab, text="Reserved for a later stage. No resampling or optimizer is run by this package yet.", wraplength=1000).grid(row=8, column=0, columnspan=3, sticky="w", pady=(5, 0))

    def _build_targets_tab(self) -> None:
        tab = self.targets_tab
        self._section_label(tab, "Map CIELUV targets through the existing trained models", 0)
        ttk.Label(
            tab,
            text="This calls the existing batch direct mapper. For each model, it saves accepted RGB targets and a detailed gamut report. A companion target-LUV file is then created by joining accepted RGBs to the mapper's target coordinates by ID.",
            wraplength=1040,
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 8))
        self.targets_csv = tk.StringVar(value=str(ENGINE / "calibration" / "targets" / "CIELUV_HCP_500_with_endpoints_points.csv"))
        self.models_root = tk.StringVar(value=str(ROOT / "models" / "pretrained"))
        self.map_out = tk.StringVar(value=str(WORKSPACE / "03_targets" / run_name("map")))
        self._add_path_row(tab, "Target LUV CSV", self.targets_csv, 2, filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
        self._add_path_row(tab, "Model root folder", self.models_root, 3, mode="folder")
        self._add_path_row(tab, "Output run folder", self.map_out, 4, mode="folder")

        white_frame = ttk.LabelFrame(tab, text="Reference white", padding=10)
        white_frame.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(12, 4))
        self.white_mode = tk.StringVar(value="fixed")
        ttk.Radiobutton(white_frame, text="Use a fixed XYZ white point (recommended when preserving the target's original reference)", variable=self.white_mode, value="fixed", command=self._update_white_mode).grid(row=0, column=0, columnspan=6, sticky="w", pady=3)
        self.map_white_x = tk.StringVar()
        self.map_white_y = tk.StringVar()
        self.map_white_z = tk.StringVar()
        self.map_white_x_entry = self._add_labeled_entry(white_frame, "Xn", self.map_white_x, 1, 0, 12)
        self.map_white_y_entry = self._add_labeled_entry(white_frame, "Yn", self.map_white_y, 1, 2, 12)
        self.map_white_z_entry = self._add_labeled_entry(white_frame, "Zn", self.map_white_z, 1, 4, 12)
        ttk.Radiobutton(white_frame, text="Use a shared measured XYZ file's white patch", variable=self.white_mode, value="measured", command=self._update_white_mode).grid(row=2, column=0, columnspan=6, sticky="w", pady=(8, 3))
        self.map_white_file = tk.StringVar()
        self.map_white_id = tk.StringVar(value="1")
        self._add_labeled_entry(white_frame, "White patch ID", self.map_white_id, 4, 0, 12)
        self.white_file_entry = ttk.Entry(white_frame, textvariable=self.map_white_file, width=78)
        self.white_file_entry.grid(row=3, column=0, columnspan=5, sticky="ew", pady=4)

        def choose_white_file() -> None:
            selected = filedialog.askopenfilename(filetypes=[("XYZ CSV", "*.csv"), ("All files", "*.*")])
            if selected:
                self.map_white_file.set(selected)

        self.white_file_button = ttk.Button(white_frame, text="Browse…", command=choose_white_file)
        self.white_file_button.grid(row=3, column=5, padx=(8, 0), pady=4)
        actions = ttk.Frame(tab)
        actions.grid(row=6, column=0, columnspan=3, sticky="w", pady=(12, 0))
        map_button = ttk.Button(actions, text="Map targets", command=self.start_target_mapping)
        map_button.pack(side="left")
        open_button = ttk.Button(actions, text="Open target runs", command=lambda: self.open_path(WORKSPACE / "03_targets"))
        open_button.pack(side="left", padx=8)
        self.widgets_to_lock.extend([self.white_file_entry, self.white_file_button, map_button, open_button])
        self._update_white_mode()

    def _build_analysis_tab(self) -> None:
        tab = self.analysis_tab
        self._section_label(tab, "Process measured data, compare by ID, and create plots", 0)
        ttk.Label(
            tab,
            text="Choose spectra/XYZ input and mapped target LUV files. The pipeline converts to XYZ, averages repeats with the original function, converts to LUV using the original function, restores IDs, runs the existing error analysis, and saves per-file PNG + interactive HTML plots.",
            wraplength=1040,
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 8))
        ttk.Label(
            tab,
            text="Raw spectra use the included converter's CIE Judd CMF. For a model trained from precomputed XYZ, use measured XYZ from the same CMF/conversion source when available.",
            wraplength=1040,
        ).grid(row=2, column=0, columnspan=3, sticky="w", pady=(0, 6))
        self.analysis_input = tk.StringVar()
        self.analysis_target = tk.StringVar()
        self.analysis_out = tk.StringVar(value=str(WORKSPACE / "04_analysis" / run_name("analysis")))
        self._add_path_row(tab, "Measured spectra/XYZ file or folder", self.analysis_input, 3, mode="file_or_folder")
        ttk.Label(tab, text="Choose one measurement file or a folder containing only the measurement CSVs for this run.", wraplength=1030).grid(row=4, column=1, columnspan=2, sticky="w", pady=(0, 4))
        self._add_path_row(tab, "Target LUV file or folder", self.analysis_target, 5, mode="file_or_folder")
        self._add_path_row(tab, "Output analysis run folder", self.analysis_out, 6, mode="folder")
        self.last_analysis_output: Path | None = None

        settings = ttk.Frame(tab)
        settings.grid(row=7, column=0, columnspan=3, sticky="w", pady=6)
        self.analysis_kind = tk.StringVar(value="auto")
        ttk.Label(settings, text="Input data type").grid(row=0, column=0, sticky="w")
        kind_box = ttk.Combobox(settings, textvariable=self.analysis_kind, values=("auto", "spectra", "xyz"), width=12, state="readonly")
        kind_box.grid(row=0, column=1, sticky="w", padx=(4, 18))
        self.analysis_label = tk.StringVar()
        self._add_labeled_entry(settings, "Single-file output label (optional)", self.analysis_label, 0, 2, 25)
        self.a_white_x = tk.StringVar()
        self.a_white_y = tk.StringVar()
        self.a_white_z = tk.StringVar()
        self._add_labeled_entry(settings, "White Xn", self.a_white_x, 1, 0, 11)
        self._add_labeled_entry(settings, "Yn", self.a_white_y, 1, 2, 11)
        self._add_labeled_entry(settings, "Zn", self.a_white_z, 1, 4, 11)
        self.widgets_to_lock.append(kind_box)

        actions = ttk.Frame(tab)
        actions.grid(row=8, column=0, columnspan=3, sticky="w", pady=(8, 6))
        analyze_button = ttk.Button(actions, text="Process, calculate errors, and plot", command=self.start_analysis)
        analyze_button.pack(side="left")
        open_analysis = ttk.Button(actions, text="Open analysis folder", command=self.open_analysis_folder)
        open_analysis.pack(side="left", padx=8)
        open_plots = ttk.Button(actions, text="Open interactive plot(s)", command=self.open_analysis_html)
        open_plots.pack(side="left")
        self.widgets_to_lock.extend([analyze_button, open_analysis, open_plots])

        ttk.Separator(tab).grid(row=9, column=0, columnspan=3, sticky="ew", pady=12)
        ttk.Label(tab, text="Compare several error-results folders", font=("TkDefaultFont", 11, "bold")).grid(row=10, column=0, columnspan=3, sticky="w")
        self.compare_input = tk.StringVar(value=str(EXAMPLES / "error_results"))
        self.standard_file = tk.StringVar(value=str(EXAMPLES / "error_results" / "standard" / "wrapping_something_LUV_with_target_IDs_error_results.csv"))
        self.compare_out = tk.StringVar(value=str(WORKSPACE / "05_comparisons" / run_name("comparison")))
        self._add_path_row(tab, "Error-results folder", self.compare_input, 11, mode="folder")
        self._add_path_row(tab, "Standard reference CSV", self.standard_file, 12, filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
        self._add_path_row(tab, "Output comparison folder", self.compare_out, 13, mode="folder")
        compare_actions = ttk.Frame(tab)
        compare_actions.grid(row=14, column=0, columnspan=3, sticky="w", pady=(8, 0))
        compare_button = ttk.Button(compare_actions, text="Create comparison summary and plots", command=self.start_comparison)
        compare_button.pack(side="left")
        example_button = ttk.Button(compare_actions, text="Open included current results", command=lambda: self.open_path(EXAMPLES / "comparison"))
        example_button.pack(side="left", padx=8)
        self.widgets_to_lock.extend([compare_button, example_button])

    def _update_white_mode(self) -> None:
        fixed = self.white_mode.get() == "fixed"
        state = "normal" if fixed else "disabled"
        for entry in (getattr(self, "map_white_x_entry", None), getattr(self, "map_white_y_entry", None), getattr(self, "map_white_z_entry", None)):
            if entry is not None:
                entry.configure(state=state)
        file_state = "disabled" if fixed else "normal"
        if hasattr(self, "white_file_entry"):
            self.white_file_entry.configure(state=file_state)
            self.white_file_button.configure(state=file_state)

    def _log(self, message: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", message + ("" if message.endswith("\n") else "\n"))
        self.log.see("end")
        self.log.configure(state="disabled")

    def _path(self, text: str, label: str, *, exists: bool = True) -> Path:
        value = text.strip()
        if not value:
            raise ValueError(f"Choose {label}.")
        path = Path(value).expanduser().resolve()
        if exists and not path.exists():
            raise ValueError(f"{label} does not exist: {path}")
        return path

    def _start_sequence(self, title: str, commands: list[tuple[str, list[str]]], on_success=None) -> None:
        if self.running:
            return
        self.running = True
        self.status.configure(text=title)
        self.stop_button.configure(state="normal")
        for widget in self.widgets_to_lock:
            try:
                widget.configure(state="disabled")
            except tk.TclError:
                pass
        self._log(f"\n=== {title} ===")

        def worker() -> None:
            outcome = 0
            for step_title, command in commands:
                self.messages.put(("line", f"\n[{step_title}]\n$ {' '.join(command)}"))
                try:
                    proc = subprocess.Popen(
                        command,
                        cwd=ROOT,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                    )
                except Exception as exc:
                    outcome = 127
                    self.messages.put(("line", f"Could not start process: {exc}"))
                    break
                self.process = proc
                assert proc.stdout is not None
                for line in proc.stdout:
                    self.messages.put(("line", line.rstrip("\n")))
                code = proc.wait()
                self.process = None
                if code != 0:
                    outcome = code
                    self.messages.put(("line", f"Step exited with code {code}; later steps were not run."))
                    break
            self.messages.put(("done", (outcome, on_success)))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_messages(self) -> None:
        try:
            while True:
                kind, value = self.messages.get_nowait()
                if kind == "line":
                    self._log(str(value))
                else:
                    code, on_success = value  # type: ignore[misc]
                    self.running = False
                    self.stop_button.configure(state="disabled")
                    for widget in self.widgets_to_lock:
                        try:
                            widget.configure(state="normal")
                        except tk.TclError:
                            pass
                    self._update_white_mode()
                    if code == 0:
                        self.status.configure(text="Complete")
                        if callable(on_success):
                            on_success()
                    else:
                        self.status.configure(text=f"Stopped (exit {code})")
                        messagebox.showerror("Workflow step failed", f"A step exited with code {code}. See the run log for details.")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_messages)

    def stop_process(self) -> None:
        if self.process is not None:
            self.process.terminate()
            self.status.configure(text="Stopping…")

    def open_path(self, path: Path) -> None:
        path = path.expanduser().resolve()
        if not path.exists():
            messagebox.showinfo("Not created yet", f"This path does not exist yet:\n{path}")
            return
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            elif os.name == "nt":
                os.startfile(str(path))  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:
            messagebox.showerror("Cannot open path", str(exc))

    def _float_values(self, values: list[tk.StringVar], label: str) -> list[str]:
        texts = [item.get().strip() for item in values]
        try:
            numbers = [float(text) for text in texts]
        except ValueError:
            raise ValueError(f"Enter numeric XYZ values for {label}.") from None
        if (not all(math.isfinite(number) and number >= 0 for number in numbers)
                or numbers[1] <= 0):
            raise ValueError(f"{label} must be finite, nonnegative, and have Y > 0.")
        return texts

    def start_measurement(self) -> None:
        try:
            rgb = self._path(self.rgb_tsv.get(), "an RGB TSV")
            output_text = self.spectra_out.get().strip()
            if not output_text:
                output = WORKSPACE / "01_spectra" / f"{rgb.stem}_measured_spectra.csv"
                self.spectra_out.set(str(output))
            else:
                output = Path(output_text).expanduser().resolve()
            if output.exists():
                raise ValueError(f"Output file already exists. Choose a new filename to preserve the previous measurement:\n{output}")
            output.parent.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable, str(ENGINE / "bin" / "pr_measure.py"),
                "--in_rgb", str(rgb), "--out_csv", str(output),
                "--photometer", self.photometer.get(), "--port", self.port.get().strip(),
                "--waittime", self.waittime.get().strip(), "--reps", self.reps.get().strip(),
                "--screenpixw", self.screen_w.get().strip(), "--screenpixh", self.screen_h.get().strip(),
                "--on_timer", "true" if self.on_timer.get() else "false",
                "--time_between", self.time_between.get().strip(),
            ]
            self._start_sequence("Measuring spectra", [("Measure Spectra", command)])
        except Exception as exc:
            messagebox.showerror("Measurement setup", str(exc))

    def start_training(self) -> None:
        try:
            input_text = self.train_files.get().strip()
            paths = [Path(p).expanduser().resolve() for p in input_text.split(" | ") if p.strip()]
            if not paths:
                raise ValueError("Choose at least one raw-spectra or XYZ training file.")
            missing = [str(path) for path in paths if not path.is_file()]
            if missing:
                raise ValueError("Training input file(s) not found:\n" + "\n".join(missing))
            name = self.model_name.get().strip()
            if not re.fullmatch(r"(?:hex_lattice|sobol)_\d+", name):
                raise ValueError("Use a model folder name like hex_lattice_52 or sobol_102 so the target mapper can find it.")
            output = Path(self.model_out.get().strip()).expanduser().resolve()
            if output.parent == (WORKSPACE / "02_models").resolve() and output.name != name:
                output = output.parent / name
                self.model_out.set(str(output))
            if output.name != name:
                raise ValueError(f"The output folder must end in the model name {name!r} so the mapper can discover it.")
            if output.exists() and any(output.iterdir()):
                raise ValueError(f"That model folder already contains files. Choose an unused output folder to avoid replacing saved model files:\n{output}")
            output.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable, str(ENGINE / "calibration" / "fit_new_screen_xyz_to_rgb_model.py"),
                "--input-files", *map(str, paths), "--cmf", self.train_cmf.get(),
                "--output-root", str(output),
            ]
            self._start_sequence(
                "Training model", [("Fit MLP", command)],
                on_success=lambda: self.models_root.set(str(output.parent)),
            )
        except Exception as exc:
            messagebox.showerror("Training setup", str(exc))

    def start_target_mapping(self) -> None:
        try:
            target = self._path(self.targets_csv.get(), "a target LUV CSV")
            models = self._path(self.models_root.get(), "a model root folder")
            if not models.is_dir():
                raise ValueError(f"Model root is not a folder: {models}")
            output_text = self.map_out.get().strip()
            output = Path(output_text).expanduser().resolve() if output_text else WORKSPACE / "03_targets" / run_name("map")
            if output.exists():
                raise ValueError(f"Choose a new output folder; it already exists: {output}")
            output.parent.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable, str(ENGINE / "calibration" / "batch_map_direct_cieluv_targets.py"),
                "--targets-luv-path", str(target), "--models-root", str(models),
                "--output-root", str(output), "--white-id", self.map_white_id.get().strip(),
            ]
            if self.white_mode.get() == "fixed":
                white = self._float_values([self.map_white_x, self.map_white_y, self.map_white_z], "reference white")
                command += ["--reference-white-xyz", *white]
            else:
                measurement = self._path(self.map_white_file.get(), "a shared measured XYZ CSV")
                command += ["--measured-xyz-path", str(measurement), "--use-measured-white"]
            prepare = [
                sys.executable, str(ROOT / "workflow" / "prepare_mapped_targets.py"),
                "--map-run", str(output),
            ]
            self._start_sequence(
                "Mapping CIELUV targets",
                [("Map targets", command), ("Prepare ID-aligned target LUV files", prepare)],
                on_success=lambda: self._target_mapping_complete(output),
            )
        except Exception as exc:
            messagebox.showerror("Target mapping setup", str(exc))

    def start_analysis(self) -> None:
        try:
            source = self._path(self.analysis_input.get(), "measured spectra/XYZ file or folder")
            target = self._path(self.analysis_target.get(), "a target LUV file or folder")
            output_text = self.analysis_out.get().strip()
            output = Path(output_text).expanduser().resolve() if output_text else WORKSPACE / "04_analysis" / run_name("analysis")
            if output.exists() and any(output.iterdir()):
                raise ValueError(f"Choose a new, empty analysis output folder:\n{output}")
            output.mkdir(parents=True, exist_ok=True)
            white = self._float_values([self.a_white_x, self.a_white_y, self.a_white_z], "measurement reference white")
            processor = [
                sys.executable, str(ROOT / "workflow" / "process_measured.py"),
                "--input", str(source), "--output-root", str(output),
                "--white-point", *white,
                "--cmf-file", str(ENGINE / "color_matching_functions" / "ciexyzj.txt"),
                "--input-kind", self.analysis_kind.get(),
            ]
            label = self.analysis_label.get().strip()
            if label:
                processor += ["--label", label]
            error_cmd = [
                sys.executable, str(ENGINE / "bin" / "error_functions.py"),
                "--target-folder", str(target),
                "--measured-folder", str(output / "04_luv_measured"),
                "--output-folder", str(output / "05_error_results"),
            ]
            plot_cmd = [
                sys.executable, str(ENGINE / "bin" / "plot_luv_error_results.py"),
                "--input-folder", str(output / "05_error_results"),
                "--output-folder", str(output / "06_plots"),
            ]
            self._start_sequence(
                "Processing measured data and plotting",
                [("Convert, average, and retain IDs", processor),
                 ("Calculate target-vs-measured errors by ID", error_cmd),
                 ("Create per-file plots", plot_cmd)],
                on_success=lambda: self._analysis_complete(output),
            )
        except Exception as exc:
            messagebox.showerror("Analysis setup", str(exc))

    def start_comparison(self) -> None:
        try:
            input_folder = self._path(self.compare_input.get(), "an error-results folder")
            if not input_folder.is_dir():
                raise ValueError(f"Error-results input is not a folder: {input_folder}")
            output_text = self.compare_out.get().strip()
            output = Path(output_text).expanduser().resolve() if output_text else WORKSPACE / "05_comparisons" / run_name("comparison")
            if output.exists() and any(output.iterdir()):
                raise ValueError(f"Choose a new, empty comparison output folder:\n{output}")
            output.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable, str(ENGINE / "bin" / "plot_error_comparison.py"),
                "--input-folder", str(input_folder), "--output-folder", str(output),
                "--gamut-plotter", str(ENGINE / "bin" / "plot_luv_error_results.py"),
            ]
            standard_text = self.standard_file.get().strip()
            if standard_text:
                standard = self._path(standard_text, "a standard reference error-results CSV")
                command += ["--standard-file", str(standard)]
            self._start_sequence(
                "Comparing error results", [("Build summary and method plots", command)],
                on_success=lambda: self.compare_out.set(str(WORKSPACE / "05_comparisons" / run_name("comparison"))),
            )
        except Exception as exc:
            messagebox.showerror("Comparison setup", str(exc))

    def open_analysis_html(self) -> None:
        folder = self.last_analysis_output or Path(self.analysis_out.get().strip()).expanduser()
        if not folder.exists():
            messagebox.showinfo("No plots yet", "Run an analysis first, then open its interactive plots.")
            return
        plots = sorted((folder / "06_plots").rglob("*.html"))
        if not plots:
            messagebox.showinfo("No interactive plots found", f"No HTML plots were found in {folder / '06_plots'}")
            return
        if len(plots) == 1:
            webbrowser.open(plots[0].resolve().as_uri())
            return
        chooser = tk.Toplevel(self.root)
        chooser.title("Select an interactive plot")
        chooser.geometry("700x380")
        ttk.Label(chooser, text="Double-click a plot to open it in your browser.").pack(anchor="w", padx=10, pady=8)
        listing = tk.Listbox(chooser, width=100, height=16)
        listing.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        for plot in plots:
            listing.insert("end", str(plot.relative_to(folder)))

        def open_selected(_event=None) -> None:
            selected = listing.curselection()
            if selected:
                webbrowser.open(plots[selected[0]].resolve().as_uri())

        listing.bind("<Double-Button-1>", open_selected)

    def open_analysis_folder(self) -> None:
        self.open_path(self.last_analysis_output or Path(self.analysis_out.get().strip()))

    def _target_mapping_complete(self, output: Path) -> None:
        self.analysis_target.set(str(output / "target_luv"))
        self.map_out.set(str(WORKSPACE / "03_targets" / run_name("map")))

    def _analysis_complete(self, output: Path) -> None:
        self.last_analysis_output = output
        self.analysis_out.set(str(WORKSPACE / "04_analysis" / run_name("analysis")))


def main() -> None:
    root = tk.Tk()
    try:
        ttk.Style(root).theme_use("clam")
    except tk.TclError:
        pass
    WorkflowApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
