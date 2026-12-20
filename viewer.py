# coding: UTF-8
"""Local log viewer for NCHM stage-2 ablation experiments.

Scans a root directory (e.g. ``out/`` or ``ecl/``) for files matching
``fold-<N>__<timestamp>.txt`` produced by ``train_stage2.py``, extracts the
run configuration and per-epoch dev/test metrics, and presents three views:

* Config table — every parsed hyperparameter for the selected run(s)
* Curves      — Train/Dev/Test F1 vs epoch for the selected runs (multi-line)
* Compare     — best dev/test/intra/cross F1 across the selected runs

Run with::

    python viewer.py            # opens GUI, defaults to ``out`` if it exists
    python viewer.py --root ecl # start with a specific root
"""

import argparse
import os
import re
import tkinter as tk
from dataclasses import dataclass, field
from tkinter import filedialog, ttk
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg,
    NavigationToolbar2Tk,
)


FILENAME_RE = re.compile(r"^fold-(\d+)__(.+)\.txt$")

# Header lines
RE_MODE1 = re.compile(r"\[MODE 1\] HSL operation : hsl_mode=(\S+)")
RE_MODE1_SUB = re.compile(
    r"use_hsl=(\S+?), use_hyperedge_sampling=(\S+?), "
    r"use_incident_sampling=(\S+?), use_delta_h=(\S+)"
)
RE_LEDF = re.compile(
    r"LEDF=(\S+?), hops=(\d+), layers=(\d+), DTPS=(\S+?), sim=(\S+?), csc_gamma=([\d.]+)"
)
RE_MODE2 = re.compile(r"\[MODE 2\] Branch\s+: branch_mode=(\S+)")
RE_MODE3A = re.compile(
    r"\[MODE 3a\] Pair fusion\s+: pair_fusion_method=(\S+?),"
)
RE_MODE3B = re.compile(
    r"\[MODE 3b\] Event fusion : event_fusion_mode=(\S+?),"
)
RE_SEED_FOLD = re.compile(r"Seed: (\d+)\s+Dataset: (\S+)\s+Fold: (\d+)")

# Per-epoch lines
RE_EPOCH = re.compile(r":\s*Epoch:\s*(\d+)$")
RE_TRAIN_F1 = re.compile(r":\s*pairwise: P=([\d.]+), R=([\d.]+), F1=([\d.]+)$")
RE_DEV_F1 = re.compile(r":\s*DEV pairwise: P=([\d.]+), R=([\d.]+), F1=([\d.]+)$")
RE_TEST_F1 = re.compile(r":\s*TEST pairwise: P=([\d.]+), R=([\d.]+), F1=([\d.]+)$")
RE_INTRA = re.compile(r":\s*INTRA-SENTENCE:")
RE_CROSS = re.compile(r":\s*CROSS-SENTENCE:")
RE_BOTH = re.compile(r":\s*INTRA \+ CROSS:")
RE_F1_SCORE = re.compile(r":\s*f1 score: ([\d.]+)$")
RE_BEST_DEV = re.compile(r"Best dev pairwise: \{[^}]*'epoch': (\d+),[^}]*'f1': ([\d.]+)")
RE_BEST_TEST = re.compile(r"Best test pairwise: \{[^}]*'epoch': (\d+),[^}]*'f1': ([\d.]+)")
RE_EVAL_INTRA = re.compile(r"Eval intra: \{[^}]*'epoch': (\d+),[^}]*'f1': ([\d.]+)")
RE_EVAL_CROSS = re.compile(r"Eval cross: \{[^}]*'epoch': (\d+),[^}]*'f1': ([\d.]+)")


@dataclass
class EpochMetric:
    epoch: int
    train_f1: Optional[float] = None
    dev_f1: Optional[float] = None
    test_f1: Optional[float] = None
    test_intra_f1: Optional[float] = None
    test_cross_f1: Optional[float] = None
    test_both_f1: Optional[float] = None


@dataclass
class RunRecord:
    path: str
    mode_tag: str            # parent dir name, e.g. hsl-full__branch-main_only__pf-concat__ef-off
    timestamp: str           # filename minus prefix
    fold: int
    seed: int = -1
    dataset: str = ""
    hsl_mode: str = ""
    use_hsl: str = ""
    use_hyperedge_sampling: str = ""
    use_incident_sampling: str = ""
    use_delta_h: str = ""
    ledf: str = ""
    ledf_hops: str = ""
    ledf_layers: str = ""
    dtps: str = ""
    sim: str = ""
    csc_gamma: str = ""
    branch_mode: str = ""
    pair_fusion_method: str = ""
    event_fusion_mode: str = ""
    epochs: List[EpochMetric] = field(default_factory=list)
    best_dev: Optional[Tuple[int, float]] = None
    best_test: Optional[Tuple[int, float]] = None
    best_intra: Optional[Tuple[int, float]] = None
    best_cross: Optional[Tuple[int, float]] = None

    def label(self) -> str:
        return "{}  fold-{}  {}".format(self.mode_tag, self.fold, self.timestamp)


def parse_log(path: str) -> Optional[RunRecord]:
    """Parse a single fold-N__<ts>.txt file into a RunRecord."""
    base = os.path.basename(path)
    match = FILENAME_RE.match(base)
    if not match:
        return None
    fold = int(match.group(1))
    timestamp = match.group(2)
    mode_tag = os.path.basename(os.path.dirname(path))
    rec = RunRecord(path=path, mode_tag=mode_tag, timestamp=timestamp, fold=fold)

    cur: Optional[EpochMetric] = None
    test_section_lines = 0  # 0 not in TEST sub-section, 1=intra, 2=cross, 3=both
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            for raw_line in handle:
                line = raw_line.rstrip("\n")

                # ---- Header ----
                m = RE_MODE1.search(line)
                if m:
                    rec.hsl_mode = m.group(1)
                    continue
                m = RE_MODE1_SUB.search(line)
                if m:
                    rec.use_hsl, rec.use_hyperedge_sampling = m.group(1), m.group(2)
                    rec.use_incident_sampling, rec.use_delta_h = m.group(3), m.group(4)
                    continue
                m = RE_LEDF.search(line)
                if m:
                    rec.ledf, rec.ledf_hops, rec.ledf_layers = m.group(1), m.group(2), m.group(3)
                    rec.dtps, rec.sim, rec.csc_gamma = m.group(4), m.group(5), m.group(6)
                    continue
                m = RE_MODE2.search(line)
                if m:
                    rec.branch_mode = m.group(1)
                    continue
                m = RE_MODE3A.search(line)
                if m:
                    rec.pair_fusion_method = m.group(1)
                    continue
                m = RE_MODE3B.search(line)
                if m:
                    rec.event_fusion_mode = m.group(1)
                    continue
                m = RE_SEED_FOLD.search(line)
                if m:
                    rec.seed = int(m.group(1))
                    rec.dataset = m.group(2)
                    continue

                # ---- Epoch boundary ----
                m = RE_EPOCH.search(line)
                if m:
                    cur = EpochMetric(epoch=int(m.group(1)))
                    rec.epochs.append(cur)
                    test_section_lines = 0
                    continue

                if cur is None:
                    continue

                # TRAIN / DEV / TEST pairwise headlines
                m = RE_TRAIN_F1.search(line)
                if m:
                    cur.train_f1 = float(m.group(3))
                    test_section_lines = 0
                    continue
                m = RE_DEV_F1.search(line)
                if m:
                    cur.dev_f1 = float(m.group(3))
                    test_section_lines = 0
                    continue
                m = RE_TEST_F1.search(line)
                if m:
                    cur.test_f1 = float(m.group(3))
                    test_section_lines = 0
                    continue

                # TEST INTRA / CROSS / BOTH sub-sections
                if RE_INTRA.search(line):
                    test_section_lines = 1
                    continue
                if RE_CROSS.search(line):
                    test_section_lines = 2
                    continue
                if RE_BOTH.search(line):
                    test_section_lines = 3
                    continue
                m = RE_F1_SCORE.search(line)
                if m and cur.test_f1 is not None:
                    # We're in the TEST block (since test_f1 is already set).
                    f1 = float(m.group(1))
                    if test_section_lines == 1 and cur.test_intra_f1 is None:
                        cur.test_intra_f1 = f1
                    elif test_section_lines == 2 and cur.test_cross_f1 is None:
                        cur.test_cross_f1 = f1
                    elif test_section_lines == 3 and cur.test_both_f1 is None:
                        cur.test_both_f1 = f1
                    continue

                # ---- Final-best summary (kept as the LAST occurrence) ----
                m = RE_BEST_DEV.search(line)
                if m:
                    rec.best_dev = (int(m.group(1)), float(m.group(2)))
                    continue
                m = RE_BEST_TEST.search(line)
                if m:
                    rec.best_test = (int(m.group(1)), float(m.group(2)))
                    continue
                m = RE_EVAL_INTRA.search(line)
                if m:
                    rec.best_intra = (int(m.group(1)), float(m.group(2)))
                    continue
                m = RE_EVAL_CROSS.search(line)
                if m:
                    rec.best_cross = (int(m.group(1)), float(m.group(2)))
                    continue
    except OSError:
        return None

    return rec


def scan_root(root: str) -> List[RunRecord]:
    """Walk a directory and parse every fold-N__<ts>.txt log."""
    records: List[RunRecord] = []
    for dir_path, _dir_names, file_names in os.walk(root):
        for name in file_names:
            if not FILENAME_RE.match(name):
                continue
            rec = parse_log(os.path.join(dir_path, name))
            if rec is not None and rec.epochs:
                records.append(rec)
    records.sort(key=lambda r: (r.mode_tag, r.fold, r.timestamp))
    return records


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------


class ViewerApp:
    """Tkinter front-end for browsing parsed run records."""

    CONFIG_COLUMNS = [
        ("label", "Run"),
        ("seed", "seed"),
        ("fold", "fold"),
        ("hsl_mode", "hsl_mode"),
        ("branch_mode", "branch_mode"),
        ("pair_fusion_method", "pair_fusion"),
        ("event_fusion_mode", "event_fusion"),
        ("ledf", "LEDF"),
        ("ledf_hops", "hops"),
        ("ledf_layers", "layers"),
        ("dtps", "DTPS"),
        ("sim", "sim"),
        ("best_dev_f1", "best_dev_F1"),
        ("best_test_f1", "best_test_F1"),
        ("best_intra_f1", "best_intra_F1"),
        ("best_cross_f1", "best_cross_F1"),
        ("epochs_run", "epochs"),
    ]

    def __init__(self, root_dir: Optional[str]):
        self.records: List[RunRecord] = []
        self.tree_iid_to_record: Dict[str, RunRecord] = {}

        self.window = tk.Tk()
        self.window.title("NCHM ablation log viewer")
        self.window.geometry("1480x900")

        self._build_top_bar(root_dir)
        self._build_paned()

        if root_dir and os.path.isdir(root_dir):
            self.reload_root(root_dir)

    # ---- UI scaffolding ----

    def _build_top_bar(self, root_dir: Optional[str]):
        bar = ttk.Frame(self.window)
        bar.pack(side=tk.TOP, fill=tk.X, padx=8, pady=6)

        ttk.Label(bar, text="Log root:").pack(side=tk.LEFT)
        self.root_var = tk.StringVar(value=root_dir or "")
        self.root_entry = ttk.Entry(bar, textvariable=self.root_var, width=80)
        self.root_entry.pack(side=tk.LEFT, padx=4)

        ttk.Button(bar, text="Browse...", command=self._on_browse).pack(side=tk.LEFT)
        ttk.Button(bar, text="Reload", command=self._on_reload).pack(side=tk.LEFT, padx=4)

        ttk.Label(bar, text="    Filter — seed:").pack(side=tk.LEFT)
        self.seed_var = tk.StringVar()
        ttk.Entry(bar, textvariable=self.seed_var, width=6).pack(side=tk.LEFT)
        ttk.Label(bar, text="  fold:").pack(side=tk.LEFT)
        self.fold_var = tk.StringVar()
        ttk.Entry(bar, textvariable=self.fold_var, width=4).pack(side=tk.LEFT)
        ttk.Label(bar, text="  contains:").pack(side=tk.LEFT)
        self.contains_var = tk.StringVar()
        ttk.Entry(bar, textvariable=self.contains_var, width=20).pack(side=tk.LEFT)
        ttk.Button(bar, text="Apply", command=self._refresh_tree).pack(side=tk.LEFT, padx=4)

        self.status = ttk.Label(bar, text="(no runs loaded)")
        self.status.pack(side=tk.LEFT, padx=12)

    def _build_paned(self):
        paned = ttk.PanedWindow(self.window, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        # Left: tree of runs (mode_tag → fold → timestamp)
        left = ttk.Frame(paned)
        paned.add(left, weight=1)
        ttk.Label(left, text="Runs (ctrl/shift-click to multi-select):").pack(anchor=tk.W)
        self.tree = ttk.Treeview(left, selectmode="extended")
        self.tree.pack(fill=tk.BOTH, expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        # Right: tabs
        right = ttk.Frame(paned)
        paned.add(right, weight=4)
        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill=tk.BOTH, expand=True)

        # Config tab
        self.config_tab = ttk.Frame(self.tabs)
        self.tabs.add(self.config_tab, text="Config")
        self._build_config_tab()

        # Curves tab
        self.curves_tab = ttk.Frame(self.tabs)
        self.tabs.add(self.curves_tab, text="Curves (dev/test per epoch)")
        self._build_curves_tab()

        # Compare tab
        self.compare_tab = ttk.Frame(self.tabs)
        self.tabs.add(self.compare_tab, text="Compare best F1")
        self._build_compare_tab()

    def _build_config_tab(self):
        columns = [key for key, _ in self.CONFIG_COLUMNS]
        self.config_tree = ttk.Treeview(self.config_tab, columns=columns, show="headings")
        for key, header in self.CONFIG_COLUMNS:
            self.config_tree.heading(key, text=header)
            width = 80
            if key == "label":
                width = 360
            elif key in {"hsl_mode", "branch_mode", "pair_fusion_method", "event_fusion_mode"}:
                width = 130
            self.config_tree.column(key, width=width, anchor=tk.W)

        vsb = ttk.Scrollbar(self.config_tab, orient="vertical", command=self.config_tree.yview)
        hsb = ttk.Scrollbar(self.config_tab, orient="horizontal", command=self.config_tree.xview)
        self.config_tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.config_tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        self.config_tab.rowconfigure(0, weight=1)
        self.config_tab.columnconfigure(0, weight=1)

    def _build_curves_tab(self):
        controls = ttk.Frame(self.curves_tab)
        controls.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(controls, text="Show:").pack(side=tk.LEFT)
        self.show_train = tk.BooleanVar(value=False)
        self.show_dev = tk.BooleanVar(value=True)
        self.show_test = tk.BooleanVar(value=True)
        ttk.Checkbutton(controls, text="train", variable=self.show_train, command=self._draw_curves).pack(side=tk.LEFT)
        ttk.Checkbutton(controls, text="dev",   variable=self.show_dev,   command=self._draw_curves).pack(side=tk.LEFT)
        ttk.Checkbutton(controls, text="test",  variable=self.show_test,  command=self._draw_curves).pack(side=tk.LEFT)

        self.curves_fig = plt.Figure(figsize=(9, 5), dpi=100)
        self.curves_canvas = FigureCanvasTkAgg(self.curves_fig, master=self.curves_tab)
        self.curves_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.curves_canvas, self.curves_tab)

    def _build_compare_tab(self):
        controls = ttk.Frame(self.compare_tab)
        controls.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(controls, text="Metric:").pack(side=tk.LEFT)
        self.compare_metric = tk.StringVar(value="best_test_f1")
        for key in ("best_dev_f1", "best_test_f1", "best_intra_f1", "best_cross_f1"):
            ttk.Radiobutton(controls, text=key, variable=self.compare_metric, value=key,
                            command=self._draw_compare).pack(side=tk.LEFT)
        ttk.Label(controls, text="    Right plot: test F1 across epochs.").pack(side=tk.LEFT)

        self.compare_fig = plt.Figure(figsize=(11, 5), dpi=100)
        self.compare_canvas = FigureCanvasTkAgg(self.compare_fig, master=self.compare_tab)
        self.compare_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.compare_canvas, self.compare_tab)

    # ---- Data plumbing ----

    def _on_browse(self):
        chosen = filedialog.askdirectory(initialdir=self.root_var.get() or os.getcwd())
        if chosen:
            self.root_var.set(chosen)
            self.reload_root(chosen)

    def _on_reload(self):
        if self.root_var.get():
            self.reload_root(self.root_var.get())

    def reload_root(self, root_dir: str):
        self.records = scan_root(root_dir)
        self.status.config(text="Found {} runs under {}".format(len(self.records), root_dir))
        self._refresh_tree()

    def _filtered_records(self) -> List[RunRecord]:
        seed_filter = self.seed_var.get().strip()
        fold_filter = self.fold_var.get().strip()
        contains = self.contains_var.get().strip().lower()

        out = []
        for rec in self.records:
            if seed_filter and str(rec.seed) != seed_filter:
                continue
            if fold_filter and str(rec.fold) != fold_filter:
                continue
            if contains:
                hay = (rec.mode_tag + " " + rec.timestamp + " " + rec.hsl_mode + " " + rec.branch_mode).lower()
                if contains not in hay:
                    continue
            out.append(rec)
        return out

    def _refresh_tree(self):
        # Wipe and rebuild
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        self.tree_iid_to_record.clear()

        records = self._filtered_records()
        # Group by mode_tag -> fold -> timestamp
        for rec in records:
            mode_iid = "mode::" + rec.mode_tag
            if not self.tree.exists(mode_iid):
                self.tree.insert("", "end", iid=mode_iid, text=rec.mode_tag, open=True)
            fold_iid = "{}::fold-{}".format(mode_iid, rec.fold)
            if not self.tree.exists(fold_iid):
                self.tree.insert(mode_iid, "end", iid=fold_iid,
                                 text="fold-{} (seed={})".format(rec.fold, rec.seed), open=True)
            leaf_iid = rec.path
            self.tree.insert(
                fold_iid, "end", iid=leaf_iid,
                text="{}  [ep {} | best test F1 {}]".format(
                    rec.timestamp,
                    len(rec.epochs),
                    "{:.4f}".format(rec.best_test[1]) if rec.best_test else "-",
                ),
            )
            self.tree_iid_to_record[leaf_iid] = rec

    def _selected_records(self) -> List[RunRecord]:
        out = []
        for iid in self.tree.selection():
            if iid in self.tree_iid_to_record:
                out.append(self.tree_iid_to_record[iid])
            else:
                # Group node: include all leaves under it
                for child in self.tree.get_children(iid):
                    if child in self.tree_iid_to_record:
                        out.append(self.tree_iid_to_record[child])
                    else:
                        for grand in self.tree.get_children(child):
                            if grand in self.tree_iid_to_record:
                                out.append(self.tree_iid_to_record[grand])
        return out

    def _on_select(self, _event=None):
        self._refresh_config()
        self._draw_curves()
        self._draw_compare()

    # ---- Tab rendering ----

    def _refresh_config(self):
        for iid in self.config_tree.get_children():
            self.config_tree.delete(iid)
        for rec in self._selected_records():
            row = []
            for key, _ in self.CONFIG_COLUMNS:
                if key == "label":
                    row.append(rec.label())
                elif key == "epochs_run":
                    row.append(str(len(rec.epochs)))
                elif key == "best_dev_f1":
                    row.append("{:.4f}".format(rec.best_dev[1]) if rec.best_dev else "-")
                elif key == "best_test_f1":
                    row.append("{:.4f}".format(rec.best_test[1]) if rec.best_test else "-")
                elif key == "best_intra_f1":
                    row.append("{:.4f}".format(rec.best_intra[1]) if rec.best_intra else "-")
                elif key == "best_cross_f1":
                    row.append("{:.4f}".format(rec.best_cross[1]) if rec.best_cross else "-")
                else:
                    row.append(str(getattr(rec, key, "")))
            self.config_tree.insert("", "end", values=row)

    def _draw_curves(self):
        self.curves_fig.clear()
        ax = self.curves_fig.add_subplot(111)
        selected = self._selected_records()
        if not selected:
            ax.text(0.5, 0.5, "Select runs on the left.", ha="center", va="center", transform=ax.transAxes)
            self.curves_canvas.draw()
            return

        any_plotted = False
        for rec in selected:
            xs = [ep.epoch for ep in rec.epochs]
            label_base = "{}  fold-{}".format(rec.mode_tag, rec.fold)
            if self.show_train.get():
                ys = [ep.train_f1 for ep in rec.epochs]
                if any(y is not None for y in ys):
                    ax.plot(xs, [y if y is not None else float("nan") for y in ys],
                            linestyle=":", marker=".", label=label_base + " · train")
                    any_plotted = True
            if self.show_dev.get():
                ys = [ep.dev_f1 for ep in rec.epochs]
                if any(y is not None for y in ys):
                    ax.plot(xs, [y if y is not None else float("nan") for y in ys],
                            linestyle="--", marker="o", label=label_base + " · dev")
                    any_plotted = True
            if self.show_test.get():
                ys = [ep.test_f1 for ep in rec.epochs]
                if any(y is not None for y in ys):
                    ax.plot(xs, [y if y is not None else float("nan") for y in ys],
                            linestyle="-", marker="s", label=label_base + " · test")
                    any_plotted = True

        ax.set_xlabel("epoch")
        ax.set_ylabel("F1")
        ax.grid(True, alpha=0.3)
        if any_plotted:
            ax.legend(loc="best", fontsize=8)
            ax.set_title("Pairwise F1 per epoch")
        else:
            ax.text(0.5, 0.5, "No metrics for the chosen toggles.",
                    ha="center", va="center", transform=ax.transAxes)
        self.curves_fig.tight_layout()
        self.curves_canvas.draw()

    def _draw_compare(self):
        self.compare_fig.clear()
        selected = self._selected_records()
        if not selected:
            ax = self.compare_fig.add_subplot(111)
            ax.text(0.5, 0.5, "Select runs on the left.",
                    ha="center", va="center", transform=ax.transAxes)
            self.compare_canvas.draw()
            return

        metric = self.compare_metric.get()

        ax_bar = self.compare_fig.add_subplot(121)
        labels = []
        values = []
        for rec in selected:
            attr = {
                "best_dev_f1": rec.best_dev,
                "best_test_f1": rec.best_test,
                "best_intra_f1": rec.best_intra,
                "best_cross_f1": rec.best_cross,
            }[metric]
            if attr is None:
                continue
            labels.append("{}  f{}".format(rec.mode_tag, rec.fold))
            values.append(attr[1])
        if values:
            ypos = range(len(values))
            ax_bar.barh(list(ypos), values)
            ax_bar.set_yticks(list(ypos))
            ax_bar.set_yticklabels(labels, fontsize=8)
            ax_bar.invert_yaxis()
            ax_bar.set_xlabel(metric)
            ax_bar.grid(True, axis="x", alpha=0.3)
            for i, v in enumerate(values):
                ax_bar.text(v, i, " {:.4f}".format(v), va="center", fontsize=8)
            ax_bar.set_title(metric + " across selected runs")
        else:
            ax_bar.text(0.5, 0.5, "No values for {}.".format(metric),
                        ha="center", va="center", transform=ax_bar.transAxes)

        ax_lines = self.compare_fig.add_subplot(122)
        any_plotted = False
        for rec in selected:
            xs = [ep.epoch for ep in rec.epochs]
            ys = [ep.test_f1 for ep in rec.epochs]
            if any(y is not None for y in ys):
                ax_lines.plot(xs, [y if y is not None else float("nan") for y in ys],
                              marker="o", label="{}  f{}".format(rec.mode_tag, rec.fold))
                any_plotted = True
        ax_lines.set_xlabel("epoch")
        ax_lines.set_ylabel("test F1")
        ax_lines.grid(True, alpha=0.3)
        if any_plotted:
            ax_lines.legend(loc="best", fontsize=7)
            ax_lines.set_title("test F1 per epoch (selected runs)")
        else:
            ax_lines.text(0.5, 0.5, "No test F1 to plot.",
                          ha="center", va="center", transform=ax_lines.transAxes)

        self.compare_fig.tight_layout()
        self.compare_canvas.draw()

    def run(self):
        self.window.mainloop()


def _default_root() -> Optional[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in ("out", "ecl"):
        path = os.path.join(here, candidate)
        if os.path.isdir(path):
            return path
    return None


def main():
    parser = argparse.ArgumentParser(description="NCHM ablation log viewer")
    parser.add_argument("--root", default=None,
                        help="Directory to scan recursively for fold-N__<ts>.txt logs. "
                             "Defaults to ./out or ./ecl if either exists.")
    args = parser.parse_args()
    root_dir = args.root or _default_root()
    app = ViewerApp(root_dir)
    app.run()


if __name__ == "__main__":
    main()
