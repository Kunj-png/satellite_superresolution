"""
gui_app.py - Modern, Responsive & Beautiful Windows GUI for Satellite Super-Resolution
(Sentinel-2 10m to VENuS 5m).

Preserves exact model architecture, weights, validation split, preprocessing,
and evaluation metrics from finalsatelite.ipynb.
Optimized for all Windows display resolutions and DPI scaling (1080p, 864p, 768p).
"""

import sys
import os
from pathlib import Path
import threading
import time
import traceback
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

# Enable Windows High-DPI Awareness so text and fonts render sharp without blur or truncation
try:
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Import project SR backend
import sr_core


class ModernSatelliteSRApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Satellite Super-Resolution Inspector — Sen2Venus (Sentinel-2 ➔ VENµS)")

        # Screen-aware default dimensions (fits comfortably on all 1080p, 864p, and 768p displays)
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        default_w = min(1200, screen_w - 30)
        default_h = min(690, screen_h - 60)

        self.root.geometry(f"{default_w}x{default_h}+15+15")
        self.root.minsize(980, 580)

        self.project_dir = Path(__file__).resolve().parent
        self.checkpoint_path = self.project_dir / sr_core.DEFAULT_CHECKPOINT

        # State
        self.model = None
        self.device = None
        self.val_df = None
        self.filtered_df = None
        self.current_pair_data = None
        self.is_busy = False

        self._init_theme_and_styles()
        self._build_layout()

        # Asynchronous model & dataset loading
        self.root.after(100, self._start_initialization)

    def _init_theme_and_styles(self):
        """Define clean, modern color palette and ttk styles."""
        self.style = ttk.Style()
        try:
            self.style.theme_use("clam")
        except Exception:
            pass

        # Color palette
        self.C_BG = "#f8fafc"           # Slate 50 (Main window background)
        self.C_CARD = "#ffffff"         # Pure white cards
        self.C_BORDER = "#cbd5e1"       # Slate 300 (Clean, crisp border)
        self.C_HEADER = "#0f172a"       # Slate 900 (Dark header)
        self.C_PRIMARY = "#2563eb"      # Blue 600
        self.C_PRIMARY_HOV = "#1d4ed8"  # Blue 700
        self.C_SUCCESS = "#15803d"      # Green 700
        self.C_SUCCESS_BG = "#dcfce7"   # Green 100
        self.C_DANGER = "#b91c1c"       # Red 700
        self.C_DANGER_BG = "#fee2e2"    # Red 100
        self.C_TEXT_DARK = "#0f172a"    # Slate 900
        self.C_TEXT_MUTED = "#475569"   # Slate 600

        self.root.configure(bg=self.C_BG)

        # Global styles
        self.style.configure(".", background=self.C_BG, font=("Segoe UI", 9))
        self.style.configure("TFrame", background=self.C_BG)

        # Buttons
        self.style.configure(
            "Primary.TButton",
            background=self.C_PRIMARY,
            foreground="#ffffff",
            font=("Segoe UI", 9, "bold"),
            padding=(10, 4),
            borderwidth=0
        )
        self.style.map("Primary.TButton", background=[("active", self.C_PRIMARY_HOV)])

        self.style.configure(
            "Action.TButton",
            background="#ffffff",
            foreground="#1e293b",
            font=("Segoe UI", 8, "bold"),
            padding=(8, 4),
            borderwidth=1,
            relief="solid"
        )
        self.style.map("Action.TButton", background=[("active", "#f1f5f9")])

        self.style.configure(
            "Nav.TButton",
            background="#ffffff",
            foreground="#1e293b",
            font=("Segoe UI", 9, "bold"),
            padding=(6, 3),
            borderwidth=1,
            relief="solid"
        )
        self.style.map("Nav.TButton", background=[("active", "#f1f5f9")])

        self.style.configure("TCombobox", padding=3)

    def _build_layout(self):
        """Constructs a responsive layout guaranteed to fit all screen sizes."""
        # 1. Header Bar (Compact: 42px)
        self._build_header()

        # 2. Controls & Toolbar Card (Compact: 44px)
        self._build_controls()

        # 3. Main Center Area (Uses grid so the bottom dashboard is NEVER cut off)
        main_container = tk.Frame(self.root, bg=self.C_BG, padx=14, pady=4)
        main_container.pack(fill="both", expand=True)

        main_container.columnconfigure(0, weight=1)
        main_container.rowconfigure(0, weight=1)  # Image showcase takes flexible space
        main_container.rowconfigure(1, weight=0)  # Metrics dashboard stays fixed & 100% visible

        # Top: Image Showcase Card
        self._build_image_showcase(main_container)

        # Bottom: Evaluation Metrics & Details Dashboard
        self._build_bottom_dashboard(main_container)

        # 4. Status Bar (24px)
        self._build_status_bar()

    def _build_header(self):
        header = tk.Frame(self.root, bg=self.C_HEADER, height=42)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        left_frame = tk.Frame(header, bg=self.C_HEADER)
        left_frame.pack(side="left", padx=16)

        lbl_app = tk.Label(
            left_frame,
            text="SATELLITE SUPER-RESOLUTION INSPECTOR",
            font=("Segoe UI", 10, "bold"),
            fg="#ffffff",
            bg=self.C_HEADER
        )
        lbl_app.pack(side="left")

        lbl_sep = tk.Label(left_frame, text=" | ", font=("Segoe UI", 10), fg="#64748b", bg=self.C_HEADER)
        lbl_sep.pack(side="left")

        lbl_desc = tk.Label(
            left_frame,
            text="Sentinel-2 (10 m) ➔ VENµS (5 m) • 4 Bands (B2, B3, B4, B8)",
            font=("Segoe UI", 8),
            fg="#94a3b8",
            bg=self.C_HEADER
        )
        lbl_desc.pack(side="left")

        # Right Device Badge
        self.device_pill = tk.Label(
            header,
            text="● Detecting...",
            font=("Segoe UI", 8, "bold"),
            fg="#38bdf8",
            bg="#1e293b",
            padx=10,
            pady=2,
            relief="flat"
        )
        self.device_pill.pack(side="right", padx=16, pady=8)

    def _build_controls(self):
        """Constructs the toolbar with date filter, sample selector, band mode, and export."""
        toolbar_outer = tk.Frame(self.root, bg=self.C_BG, padx=14, pady=4)
        toolbar_outer.pack(fill="x", side="top")

        toolbar_card = tk.Frame(
            toolbar_outer,
            bg=self.C_CARD,
            highlightbackground=self.C_BORDER,
            highlightthickness=1,
            padx=12,
            pady=6
        )
        toolbar_card.pack(fill="x")

        # Left controls
        left_ctrl = tk.Frame(toolbar_card, bg=self.C_CARD)
        left_ctrl.pack(side="left", fill="y")

        tk.Label(left_ctrl, text="Date:", font=("Segoe UI", 8, "bold"), fg=self.C_TEXT_MUTED, bg=self.C_CARD).pack(side="left", padx=(0, 4))
        self.date_var = tk.StringVar(value="All Dates")
        self.date_cb = ttk.Combobox(left_ctrl, textvariable=self.date_var, state="readonly", width=13)
        self.date_cb.pack(side="left", padx=(0, 14))
        self.date_cb.bind("<<ComboboxSelected>>", self._on_date_filter_changed)

        tk.Label(left_ctrl, text="Validation Sample:", font=("Segoe UI", 8, "bold"), fg=self.C_TEXT_MUTED, bg=self.C_CARD).pack(side="left", padx=(0, 4))

        self.btn_prev = ttk.Button(left_ctrl, text="◀ Prev", style="Nav.TButton", command=self._prev_pair, width=7)
        self.btn_prev.pack(side="left", padx=(0, 3))

        self.pair_var = tk.StringVar()
        self.pair_cb = ttk.Combobox(left_ctrl, textvariable=self.pair_var, state="readonly", width=34)
        self.pair_cb.pack(side="left", padx=(0, 3))
        self.pair_cb.bind("<<ComboboxSelected>>", self._on_pair_selected)

        self.btn_next = ttk.Button(left_ctrl, text="Next ▶", style="Nav.TButton", command=self._next_pair, width=7)
        self.btn_next.pack(side="left", padx=(0, 14))

        tk.Label(left_ctrl, text="Band Mode:", font=("Segoe UI", 8, "bold"), fg=self.C_TEXT_MUTED, bg=self.C_CARD).pack(side="left", padx=(0, 4))
        self.color_mode_var = tk.StringVar(value="Natural Color (RGB)")
        self.color_cb = ttk.Combobox(
            left_ctrl,
            textvariable=self.color_mode_var,
            state="readonly",
            values=["Natural Color (RGB)", "False Color (NIR-R-G)"],
            width=19
        )
        self.color_cb.pack(side="left", padx=(0, 10))
        self.color_cb.bind("<<ComboboxSelected>>", self._on_color_mode_changed)

        # Right action: Save Menubutton
        right_ctrl = tk.Frame(toolbar_card, bg=self.C_CARD)
        right_ctrl.pack(side="right")

        self.save_btn = ttk.Menubutton(right_ctrl, text="Export Prediction ▾", style="Primary.TButton")
        self.save_menu = tk.Menu(self.save_btn, tearoff=0, font=("Segoe UI", 9))
        self.save_menu.add_command(label="Save SR as 4-Band GeoTIFF (.tif)", command=self._save_sr_geotiff)
        self.save_menu.add_command(label="Save SR as Display Image (.png)", command=self._save_sr_png)
        self.save_menu.add_command(label="Save 3-Panel Comparison Figure (.png)", command=self._save_comparison_figure)
        self.save_btn["menu"] = self.save_menu
        self.save_btn.pack(side="right")

    def _build_image_showcase(self, parent):
        """Constructs the showcase card with native Tkinter panel headers and edge-to-edge canvas."""
        card = tk.Frame(
            parent,
            bg=self.C_CARD,
            highlightbackground=self.C_BORDER,
            highlightthickness=1,
            padx=10,
            pady=8
        )
        card.grid(row=0, column=0, sticky="nsew", pady=(0, 6))

        # Native Tkinter 3-Column Header for the images (Never clipped by Matplotlib!)
        header_grid = tk.Frame(card, bg=self.C_CARD)
        header_grid.pack(fill="x", side="top", pady=(0, 4))
        for c in range(3):
            header_grid.columnconfigure(c, weight=1)

        self.panel_headers = []
        panel_configs = [
            ("1. ORIGINAL LR (10 m)", "Sentinel-2 • 128 × 128 px", "#0284c7"),
            ("2. MODEL SUPER-RESOLUTION (5 m)", "ResidualSR • 256 × 256 px", "#15803d"),
            ("3. REFERENCE HR (5 m)", "VENµS Ground Truth • 256 × 256 px", "#334155")
        ]

        for i, (title, sub, color) in enumerate(panel_configs):
            frame = tk.Frame(header_grid, bg="#f8fafc", highlightbackground=self.C_BORDER, highlightthickness=1, padx=6, pady=3)
            frame.grid(row=0, column=i, sticky="ew", padx=3)

            lbl_t = tk.Label(frame, text=title, font=("Segoe UI", 8, "bold"), fg=color, bg="#f8fafc")
            lbl_t.pack(anchor="w")

            lbl_s = tk.Label(frame, text=sub, font=("Segoe UI", 7), fg=self.C_TEXT_MUTED, bg="#f8fafc")
            lbl_s.pack(anchor="w")

            self.panel_headers.append((lbl_t, lbl_s))

        # Matplotlib Figure Canvas
        # Compact figsize with edge-to-edge margins so images are large and clear
        self.fig = Figure(figsize=(10.5, 3.2), dpi=100, facecolor="#ffffff")
        self.fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.08)
        self.axes = self.fig.subplots(1, 3)
        self._setup_empty_axes()

        self.canvas = FigureCanvasTkAgg(self.fig, master=card)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.configure(bg="#ffffff", highlightthickness=0)
        self.canvas_widget.pack(fill="both", expand=True)

    def _build_bottom_dashboard(self, parent):
        """Constructs the evaluation metrics and metadata dashboard with guaranteed auto-fit visibility."""
        dashboard_frame = tk.Frame(parent, bg=self.C_BG)
        dashboard_frame.grid(row=1, column=0, sticky="ew")

        # LEFT CARD: Quantitative Evaluation Table
        left_card = tk.Frame(
            dashboard_frame,
            bg=self.C_CARD,
            highlightbackground=self.C_BORDER,
            highlightthickness=1,
            padx=14,
            pady=10
        )
        left_card.pack(side="left", fill="both", expand=True, padx=(0, 6))

        # Metrics Title Bar with Hero Gain Badge
        metrics_hdr = tk.Frame(left_card, bg=self.C_CARD)
        metrics_hdr.pack(fill="x", pady=(0, 6))

        tk.Label(
            metrics_hdr,
            text="QUANTITATIVE EVALUATION METRICS",
            font=("Segoe UI", 9, "bold"),
            fg=self.C_TEXT_DARK,
            bg=self.C_CARD
        ).pack(side="left")

        self.hero_gain_badge = tk.Label(
            metrics_hdr,
            text="PSNR GAIN: -- dB",
            font=("Segoe UI", 9, "bold"),
            fg=self.C_SUCCESS,
            bg=self.C_SUCCESS_BG,
            padx=10,
            pady=2
        )
        self.hero_gain_badge.pack(side="right")

        # 4-Column Structured Comparison Table
        table_frame = tk.Frame(left_card, bg=self.C_CARD)
        table_frame.pack(fill="both", expand=True)

        headers = ["Metric & Unit", "Model SR Prediction", "Bicubic Baseline", "Improvement (Delta)"]
        col_weights = [3, 2, 2, 3]

        for col, (h, w) in enumerate(zip(headers, col_weights)):
            lbl = tk.Label(
                table_frame,
                text=h,
                font=("Segoe UI", 8, "bold"),
                fg=self.C_TEXT_MUTED,
                bg="#f1f5f9",
                anchor="w",
                padx=8,
                pady=3
            )
            lbl.grid(row=0, column=col, sticky="ew", padx=1, pady=(0, 2))
            table_frame.columnconfigure(col, weight=w)

        self.tbl_cells = {}
        row_defs = [
            ("psnr", "PSNR (dB)", "Peak SNR • Higher is better"),
            ("rmse", "RMSE", "Error [0-1] • Lower is better"),
            ("ssim", "SSIM", "Similarity [-1,1] • Higher is better")
        ]

        for r, (key, label, hint) in enumerate(row_defs, start=1):
            bg_color = "#ffffff" if r % 2 != 0 else "#f8fafc"

            # Col 0: Metric Name + hint
            cell_name_f = tk.Frame(table_frame, bg=bg_color, padx=8, pady=2)
            cell_name_f.grid(row=r, column=0, sticky="ew", padx=1, pady=1)
            tk.Label(cell_name_f, text=label, font=("Segoe UI", 8, "bold"), fg=self.C_TEXT_DARK, bg=bg_color).pack(anchor="w")
            tk.Label(cell_name_f, text=hint, font=("Segoe UI", 7), fg=self.C_TEXT_MUTED, bg=bg_color).pack(anchor="w")

            # Col 1: Model SR
            lbl_sr = tk.Label(
                table_frame, text="--", font=("Segoe UI", 9, "bold"),
                fg=self.C_PRIMARY, bg=bg_color, anchor="w", padx=8, pady=3
            )
            lbl_sr.grid(row=r, column=1, sticky="ew", padx=1, pady=1)

            # Col 2: Bicubic Baseline
            lbl_bic = tk.Label(
                table_frame, text="--", font=("Segoe UI", 9),
                fg=self.C_TEXT_MUTED, bg=bg_color, anchor="w", padx=8, pady=3
            )
            lbl_bic.grid(row=r, column=2, sticky="ew", padx=1, pady=1)

            # Col 3: Gain / Diff
            lbl_gain = tk.Label(
                table_frame, text="--", font=("Segoe UI", 9, "bold"),
                fg=self.C_TEXT_DARK, bg=bg_color, anchor="w", padx=8, pady=3
            )
            lbl_gain.grid(row=r, column=3, sticky="ew", padx=1, pady=1)

            self.tbl_cells[key] = (lbl_sr, lbl_bic, lbl_gain)

        # RIGHT CARD: Metadata & Quick Save
        right_card = tk.Frame(
            dashboard_frame,
            bg=self.C_CARD,
            highlightbackground=self.C_BORDER,
            highlightthickness=1,
            padx=14,
            pady=10,
            width=340
        )
        right_card.pack(side="right", fill="y", padx=(6, 0))

        tk.Label(
            right_card,
            text="SAMPLE METADATA & EXPORT",
            font=("Segoe UI", 9, "bold"),
            fg=self.C_TEXT_DARK,
            bg=self.C_CARD
        ).pack(anchor="w", pady=(0, 4))

        self.lbl_meta_patch = tk.Label(right_card, text="• Patch ID: --", font=("Segoe UI", 8), fg=self.C_TEXT_DARK, bg=self.C_CARD, anchor="w")
        self.lbl_meta_patch.pack(anchor="w", pady=0)

        self.lbl_meta_date = tk.Label(right_card, text="• Acquisition: --", font=("Segoe UI", 8), fg=self.C_TEXT_DARK, bg=self.C_CARD, anchor="w")
        self.lbl_meta_date.pack(anchor="w", pady=0)

        self.lbl_meta_shapes = tk.Label(right_card, text="• Resolution: 10m (128²) ➔ 5m (256²)", font=("Segoe UI", 8), fg=self.C_TEXT_DARK, bg=self.C_CARD, anchor="w")
        self.lbl_meta_shapes.pack(anchor="w", pady=0)

        self.lbl_meta_time = tk.Label(right_card, text="• Latency: -- ms", font=("Segoe UI", 8), fg=self.C_TEXT_MUTED, bg=self.C_CARD, anchor="w")
        self.lbl_meta_time.pack(anchor="w", pady=0)

        # Export Buttons
        btn_bar = tk.Frame(right_card, bg=self.C_CARD)
        btn_bar.pack(fill="x", side="bottom", pady=(6, 0))

        ttk.Button(btn_bar, text="💾 GeoTIFF", style="Action.TButton", command=self._save_sr_geotiff).pack(side="left", expand=True, fill="x", padx=(0, 3))
        ttk.Button(btn_bar, text="🖼️ PNG Image", style="Action.TButton", command=self._save_sr_png).pack(side="left", expand=True, fill="x", padx=(0, 3))
        ttk.Button(btn_bar, text="📊 Figure", style="Action.TButton", command=self._save_comparison_figure).pack(side="left", expand=True, fill="x")

    def _build_status_bar(self):
        """Constructs a compact status bar."""
        status_bar = tk.Frame(self.root, bg="#ffffff", highlightbackground=self.C_BORDER, highlightthickness=1, height=24)
        status_bar.pack(fill="x", side="bottom")
        status_bar.pack_propagate(False)

        self.lbl_status = tk.Label(
            status_bar,
            text="● Initializing application...",
            font=("Segoe UI", 8),
            fg=self.C_TEXT_MUTED,
            bg="#ffffff"
        )
        self.lbl_status.pack(side="left", padx=12, pady=2)

        self.progress_bar = ttk.Progressbar(status_bar, mode="indeterminate", length=110)

    def _setup_empty_axes(self):
        """Initial empty placeholder for the canvas."""
        for ax in self.axes:
            ax.clear()
            ax.set_facecolor("#f8fafc")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#cbd5e1")
                spine.set_linewidth(1)
            ax.text(
                0.5, 0.5, "Select a validation sample",
                ha="center", va="center", color="#94a3b8",
                fontsize=9, transform=ax.transAxes
            )

    def _set_status(self, text, is_busy=False, is_error=False):
        """Updates status text and progress bar indicator."""
        fg = self.C_DANGER if is_error else (self.C_PRIMARY if is_busy else self.C_TEXT_MUTED)
        self.lbl_status.config(text=f"● {text}", fg=fg)

        if is_busy and not self.is_busy:
            self.progress_bar.pack(side="right", padx=12, pady=2)
            self.progress_bar.start(12)
            self.is_busy = True
        elif not is_busy and self.is_busy:
            self.progress_bar.stop()
            self.progress_bar.pack_forget()
            self.is_busy = False

        self.root.update_idletasks()

    def _start_initialization(self):
        """Loads model and dataset split in background thread."""
        self._set_status("Loading trained model checkpoint and validation split...", is_busy=True)
        threading.Thread(target=self._init_worker, daemon=True).start()

    def _init_worker(self):
        try:
            model, device = sr_core.load_model(self.checkpoint_path)
            self.model = model
            self.device = device

            val_df = sr_core.load_validation_dataset(self.project_dir)
            self.val_df = val_df

            self.root.after(0, self._on_init_success)
        except Exception as e:
            trace = traceback.format_exc()
            self.root.after(0, lambda: self._on_init_failure(str(e), trace))

    def _on_init_success(self):
        device_label = f"● Device: {self.device.type.upper()}"
        if self.device.type == "cuda":
            gpu_name = sr_core.torch.cuda.get_device_name(0)
            device_label = f"● GPU: {gpu_name}"
        self.device_pill.config(text=device_label, fg="#38bdf8", bg="#1e293b")

        unique_dates = ["All Dates"] + sorted(self.val_df["lr_date"].dropna().unique().tolist())
        self.date_cb["values"] = unique_dates
        self.date_var.set("All Dates")

        self._populate_pair_list()

        total = len(self.val_df)
        self._set_status(f"Ready: Model loaded from {self.checkpoint_path.name} | {total} validation pairs available.")

        if total > 0:
            self.pair_cb.current(0)
            self._on_pair_selected(None)

    def _on_init_failure(self, err_msg, trace):
        self._set_status(f"Initialization Failed: {err_msg}", is_error=True)
        messagebox.showerror(
            "Initialization Error",
            f"Failed to load model or dataset split:\n\n{err_msg}\n\nTraceback:\n{trace}"
        )

    def _populate_pair_list(self):
        selected_date = self.date_var.get()
        if selected_date == "All Dates" or not selected_date:
            self.filtered_df = self.val_df.reset_index(drop=True)
        else:
            self.filtered_df = self.val_df[self.val_df["lr_date"] == selected_date].reset_index(drop=True)

        options = []
        for i, row in self.filtered_df.iterrows():
            patch_id = row.get("patch_id", f"idx_{i}")
            date_str = row.get("lr_date", "Date")
            options.append(f"[{i + 1:03d}/{len(self.filtered_df):03d}]  {date_str}  |  Patch {patch_id}")

        self.pair_cb["values"] = options
        if options:
            self.pair_cb.current(0)

    def _on_date_filter_changed(self, event):
        self._populate_pair_list()
        if len(self.filtered_df) > 0:
            self.pair_cb.current(0)
            self._on_pair_selected(None)

    def _prev_pair(self):
        if self.filtered_df is None or len(self.filtered_df) == 0:
            return
        idx = self.pair_cb.current()
        if idx > 0:
            self.pair_cb.current(idx - 1)
            self._on_pair_selected(None)

    def _next_pair(self):
        if self.filtered_df is None or len(self.filtered_df) == 0:
            return
        idx = self.pair_cb.current()
        if idx < len(self.filtered_df) - 1:
            self.pair_cb.current(idx + 1)
            self._on_pair_selected(None)

    def _on_pair_selected(self, event):
        idx = self.pair_cb.current()
        if idx < 0 or self.filtered_df is None or idx >= len(self.filtered_df):
            return

        row = self.filtered_df.iloc[idx]
        patch_id = row.get("patch_id", f"idx_{idx}")
        date_str = row.get("lr_date", "Unknown")

        self._set_status(f"Evaluating validation sample: Patch {patch_id} ({date_str})...", is_busy=True)
        threading.Thread(target=self._evaluation_worker, args=(row,), daemon=True).start()

    def _evaluation_worker(self, row):
        start_time = time.time()
        try:
            lr_path = row["lr_resolved_path"]
            hr_path = row["hr_resolved_path"]

            lr_np = sr_core.read_image(lr_path)
            hr_np = sr_core.read_image(hr_path)

            sr_np, bicubic_np = sr_core.run_model_inference(
                self.model, lr_np, hr_np.shape, self.device
            )

            metrics = sr_core.calculate_metrics(sr_np, bicubic_np, hr_np)
            elapsed_ms = (time.time() - start_time) * 1000.0

            result = {
                "row": row,
                "lr_np": lr_np,
                "sr_np": sr_np,
                "bicubic_np": bicubic_np,
                "hr_np": hr_np,
                "metrics": metrics,
                "elapsed_ms": elapsed_ms
            }
            self.root.after(0, lambda: self._on_evaluation_complete(result))

        except Exception as e:
            trace = traceback.format_exc()
            self.root.after(0, lambda: self._on_evaluation_error(str(e), trace))

    def _on_evaluation_complete(self, data):
        self.current_pair_data = data
        row = data["row"]
        metrics = data["metrics"]
        elapsed_ms = data["elapsed_ms"]

        patch_id = row.get("patch_id", "N/A")
        date_str = row.get("lr_date", "N/A")

        # Update metadata card
        self.lbl_meta_patch.config(text=f"• Patch ID: {patch_id}")
        self.lbl_meta_date.config(text=f"• Acquisition Date: {date_str}")
        self.lbl_meta_shapes.config(text=f"• Dimensions: LR 128×128 (10m) ➔ SR 256×256 (5m)")
        self.lbl_meta_time.config(text=f"• Inference Latency: {elapsed_ms:.1f} ms ({self.device.type.upper()})")

        # Update Hero Gain Badge
        gain = metrics["gain_db"]
        if gain >= 0:
            self.hero_gain_badge.config(
                text=f"PSNR GAIN: +{gain:.2f} dB ▲",
                fg=self.C_SUCCESS,
                bg=self.C_SUCCESS_BG
            )
        else:
            self.hero_gain_badge.config(
                text=f"PSNR REGRESSION: {gain:.2f} dB ▼",
                fg=self.C_DANGER,
                bg=self.C_DANGER_BG
            )

        # Update Metrics Table Cells
        # PSNR
        self.tbl_cells["psnr"][0].config(text=f"{metrics['sr_psnr']:.3f} dB")
        self.tbl_cells["psnr"][1].config(text=f"{metrics['bicubic_psnr']:.3f} dB")
        gain_fg = self.C_SUCCESS if gain >= 0 else self.C_DANGER
        gain_arrow = "▲" if gain >= 0 else "▼"
        self.tbl_cells["psnr"][2].config(text=f"{gain:+.3f} dB {gain_arrow}", fg=gain_fg)

        # RMSE
        rmse_diff = metrics["sr_rmse"] - metrics["bicubic_rmse"]
        self.tbl_cells["rmse"][0].config(text=f"{metrics['sr_rmse']:.5f}")
        self.tbl_cells["rmse"][1].config(text=f"{metrics['bicubic_rmse']:.5f}")
        rmse_fg = self.C_SUCCESS if rmse_diff <= 0 else self.C_DANGER
        rmse_arrow = "▼" if rmse_diff <= 0 else "▲"
        self.tbl_cells["rmse"][2].config(text=f"{rmse_diff:+.5f} {rmse_arrow}", fg=rmse_fg)

        # SSIM
        ssim_diff = metrics["sr_ssim"] - metrics["bicubic_ssim"]
        self.tbl_cells["ssim"][0].config(text=f"{metrics['sr_ssim']:.4f}")
        self.tbl_cells["ssim"][1].config(text=f"{metrics['bicubic_ssim']:.4f}")
        ssim_fg = self.C_SUCCESS if ssim_diff >= 0 else self.C_DANGER
        ssim_arrow = "▲" if ssim_diff >= 0 else "▼"
        self.tbl_cells["ssim"][2].config(text=f"{ssim_diff:+.4f} {ssim_arrow}", fg=ssim_fg)

        # Update Panel Subtitle for SR with live PSNR
        self.panel_headers[1][1].config(
            text=f"ResidualSR • 256 × 256 px • PSNR {metrics['sr_psnr']:.2f} dB"
        )

        # Render Visuals
        self._render_visualization()

        self._set_status(f"Ready: Evaluated Patch {patch_id} ({date_str}) in {elapsed_ms:.1f} ms | SR PSNR: {metrics['sr_psnr']:.2f} dB")

    def _on_evaluation_error(self, err_msg, trace):
        self._set_status(f"Evaluation Failed: {err_msg}", is_error=True)
        messagebox.showerror(
            "Evaluation Error",
            f"Failed to evaluate image pair:\n\n{err_msg}\n\nTraceback:\n{trace}"
        )

    def _on_color_mode_changed(self, event):
        if self.current_pair_data is not None:
            self._render_visualization()

    def _render_visualization(self):
        """Displays LR, SR, HR cleanly side-by-side with high contrast."""
        if self.current_pair_data is None:
            return

        mode_key = "FalseColor" if "False Color" in self.color_mode_var.get() else "RGB"
        lr_np = self.current_pair_data["lr_np"]
        sr_np = self.current_pair_data["sr_np"]
        hr_np = self.current_pair_data["hr_np"]

        # Convert to display RGB
        lr_rgb = sr_core.to_display_rgb(lr_np, mode=mode_key)
        sr_rgb = sr_core.to_display_rgb(sr_np, mode=mode_key)
        hr_rgb = sr_core.to_display_rgb(hr_np, mode=mode_key)

        # Shared contrast limits from HR reference (2nd - 98th percentile)
        low, high = sr_core.compute_contrast_limits(hr_rgb)

        lr_disp = sr_core.apply_contrast_stretch(lr_rgb, low, high)
        sr_disp = sr_core.apply_contrast_stretch(sr_rgb, low, high)
        hr_disp = sr_core.apply_contrast_stretch(hr_rgb, low, high)

        self.current_pair_data["sr_display_rgb"] = sr_disp
        self.current_pair_data["contrast_limits"] = (low, high)

        images = [lr_disp, sr_disp, hr_disp]

        for ax, img in zip(self.axes, images):
            ax.clear()
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#cbd5e1")
                spine.set_linewidth(1.2)

        self.canvas.draw()

    def _save_sr_geotiff(self):
        if self.current_pair_data is None:
            messagebox.showinfo("No Prediction", "Please select a validation example first.")
            return

        row = self.current_pair_data["row"]
        patch_id = row.get("patch_id", "patch")
        date_str = row.get("lr_date", "date")
        default_name = f"SR_prediction_{patch_id}_{date_str}.tif"

        out_path = filedialog.asksaveasfilename(
            title="Save 4-Band GeoTIFF",
            initialfile=default_name,
            defaultextension=".tif",
            filetypes=[("GeoTIFF Image", "*.tif;*.tiff"), ("All Files", "*.*")]
        )
        if not out_path:
            return

        try:
            sr_core.save_sr_as_geotiff(
                out_path,
                self.current_pair_data["sr_np"],
                row["hr_resolved_path"]
            )
            self._set_status(f"Saved GeoTIFF: {Path(out_path).name}")
            messagebox.showinfo("Export Complete", f"GeoTIFF saved successfully:\n{out_path}")
        except Exception as e:
            messagebox.showerror("Export Error", f"Failed to save GeoTIFF:\n{e}")

    def _save_sr_png(self):
        if self.current_pair_data is None:
            messagebox.showinfo("No Prediction", "Please select a validation example first.")
            return

        row = self.current_pair_data["row"]
        patch_id = row.get("patch_id", "patch")
        date_str = row.get("lr_date", "date")
        mode = "falsecolor" if "False Color" in self.color_mode_var.get() else "rgb"
        default_name = f"SR_display_{patch_id}_{date_str}_{mode}.png"

        out_path = filedialog.asksaveasfilename(
            title="Save Display Image",
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("All Files", "*.*")]
        )
        if not out_path:
            return

        try:
            sr_core.save_sr_as_png(out_path, self.current_pair_data["sr_display_rgb"])
            self._set_status(f"Saved Image: {Path(out_path).name}")
            messagebox.showinfo("Export Complete", f"Display image saved successfully:\n{out_path}")
        except Exception as e:
            messagebox.showerror("Export Error", f"Failed to save image:\n{e}")

    def _save_comparison_figure(self):
        if self.current_pair_data is None:
            messagebox.showinfo("No Prediction", "Please select a validation example first.")
            return

        row = self.current_pair_data["row"]
        patch_id = row.get("patch_id", "patch")
        date_str = row.get("lr_date", "date")
        default_name = f"Comparison_{patch_id}_{date_str}.png"

        out_path = filedialog.asksaveasfilename(
            title="Save Comparison Figure",
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("All Files", "*.*")]
        )
        if not out_path:
            return

        try:
            self.fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="#ffffff")
            self._set_status(f"Saved Figure: {Path(out_path).name}")
            messagebox.showinfo("Export Complete", f"Comparison figure saved successfully:\n{out_path}")
        except Exception as e:
            messagebox.showerror("Export Error", f"Failed to save figure:\n{e}")


# Backward-compatibility alias
SatelliteSRApp = ModernSatelliteSRApp


def main():
    root = tk.Tk()
    app = ModernSatelliteSRApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
