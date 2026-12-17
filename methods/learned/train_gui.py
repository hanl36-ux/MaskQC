"""Graphical front end for train.py: choose data, set options, train, monitor and install.

Run from the repository root:  python -m methods.learned.train_gui
On Windows you can double-click TrainRun.cmd.
"""
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

if __package__:
    from . import dataset as ds
    from .train import DEFAULTS, WEIGHTS, install
else:
    import dataset as ds
    from train import DEFAULTS, WEIGHTS, install

ERROR_LABELS = dict(dilate="Dilation", erode="Erosion", shift="Translation", boundary="Boundary jitter",
                    drop="Object removal", spurious="False-positive blobs", holes="Holes",
                    cut="Branch cut (within-object)", warp="Fine boundary warp (1-3 px)",
                    relabel="Wrong class on one region", speck="Tiny extra/missing region")
MODE_LABELS = dict(global_="Whole mask", local="Local mix (separate objects)",
                   within="Within-object mix (one object, several sites)")
NUMBERS = [  # key, label, type, tooltip
    ("size", "Input size (px)", int, "Long side after resizing. Must match at inference (stored in the checkpoint)."),
    ("epochs", "Epochs", int, "Maximum passes over the training slices."),
    ("repeats", "Groups per slice per epoch", int, "Fresh candidate groups drawn from each reference slice each epoch."),
    ("groups_per_batch", "Groups per batch", int, "Each group holds all candidates of one slice. Reduce if GPU memory runs out."),
    ("candidates", "Candidates per group", int, "Candidates ranked together, like the 4-10 predictions per image in the challenge."),
    ("lr", "Learning rate", float, "AdamW learning rate with cosine decay."),
    ("rank_weight", "Ranking loss weight", float, "0 = pure Dice regression. Higher values emphasise the ordering within a group."),
    ("rank_margin", "Ranking margin", float, "Candidate pairs whose Dice differs by no more than this are ignored by the ranking loss. Use 0 for real candidates with tiny differences."),
    ("crop", "Native crop (px)", int, "0 = resize the whole image to Input size. >0 = cut windows of this size at original resolution where candidates disagree (keeps 1-3 px boundary differences)."),
    ("crops", "Windows at inference", int, "With Native crop: number of windows scored and averaged per image or slice."),
    ("real_fraction", "Real candidate share", float, "Share of training groups built from the real candidates listed in the manifest column candidates (0-1). Validation uses them whenever available. 0 = synthetic only."),
    ("val_fraction", "Validation fraction", float, "Share of groups (specimens) held out. 0 disables validation."),
    ("seed", "Random seed", int, "Controls the split, candidates and initialisation."),
    ("max_slices", "Max slices per volume", int, "Evenly spaced Z slices with foreground taken from each 3D reference."),
    ("patience", "Early-stop patience", int, "Stop after this many epochs without validation improvement. 0 disables."),
    ("workers", "Data workers", int, "Background processes for candidate generation. 0 is safest on Windows."),
]
ERROR_NUMBERS = [
    ("low", "Min strength", int, "Pixels at training resolution, or percent of object diameter (1-50) with Adaptive strength."),
    ("high", "Max strength", int, "Pixels, or percent with Adaptive strength. Sampled log-uniformly between min and max."),
    ("max_drop", "Max objects removed", int, "Upper limit for whole-mask object removal."),
    ("identity", "Share of perfect copies", float, "Probability that a group contains the unchanged reference (Dice 1)."),
    ("trials", "Trials per candidate", int, "Attempts to hit the target Dice band; the closest result is kept."),
    ("slab_half", "3D slab half-depth", int, "0 = perturb 3D data slice by slice. N > 0 = perturb 2N+1 neighbouring slices in 3D "
                                            "and keep the centre, so Z shifts and slice inconsistencies are learned."),
]


def open_path(path):
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except OSError:
        pass


class Tip:
    def __init__(self, widget, text):
        self.widget, self.text, self.win = widget, text, None
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)

    def show(self, _):
        x, y = self.widget.winfo_rootx() + 20, self.widget.winfo_rooty() + 24
        self.win = tk.Toplevel(self.widget)
        self.win.wm_overrideredirect(True)
        self.win.geometry(f"+{x}+{y}")
        tk.Label(self.win, text=self.text, background="#ffffe0", relief="solid", borderwidth=1,
                 wraplength=320, justify="left").pack()

    def hide(self, _):
        if self.win:
            self.win.destroy()
            self.win = None


class Plot(tk.Canvas):
    """Minimal live plot: training loss and validation Spearman per epoch."""

    def __init__(self, parent):
        super().__init__(parent, width=440, height=220, background="white", highlightthickness=1,
                         highlightbackground="#bbb")
        self.rows = []
        self.bind("<Configure>", lambda e: self.draw())

    def add(self, row):
        self.rows.append(row)
        self.draw()

    def reset(self):
        self.rows = []
        self.draw()

    def draw(self):
        self.delete("all")
        w, h, pad = self.winfo_width(), self.winfo_height(), 34
        x = pad
        for label, color in (("Train loss", "#d1495b"), ("Val Spearman", "#00798c"), ("Val MAE", "#edae49")):
            item = self.create_text(x, 10, anchor="w", text=label, fill=color)
            x = self.bbox(item)[2] + 16
        self.create_rectangle(pad, 20, w - 10, h - pad + 10, outline="#ccc")
        if not self.rows:
            self.create_text(w / 2, h / 2, text="Metrics appear after the first epoch", fill="#888")
            return
        n = len(self.rows)
        xs = [pad + (w - pad - 10) * (i / max(1, n - 1)) for i in range(n)]
        top, bottom = 24, h - pad + 6
        losses = [r["train_loss"] for r in self.rows]
        hi = max(losses) or 1
        series = [([1 - v / hi for v in losses], "#d1495b")]
        if "val_spearman" in self.rows[0]:
            series.append(([(r["val_spearman"] + 1) / 2 if r["val_spearman"] == r["val_spearman"] else 0.5
                            for r in self.rows], "#00798c"))
            series.append(([1 - min(1, r["val_mae"] / 0.5) for r in self.rows], "#edae49"))
        for values, color in series:
            pts = [(x, bottom - (bottom - top) * v) for x, v in zip(xs, values)]
            if len(pts) > 1:
                self.create_line(*[c for p in pts for c in p], fill=color, width=2)
            for x, y in pts:
                self.create_oval(x - 2, y - 2, x + 2, y + 2, fill=color, outline=color)
        self.create_text(pad, h - 12, anchor="w", text="epoch 1", fill="#666")
        self.create_text(w - 10, h - 12, anchor="e", text=f"epoch {self.rows[-1]['epoch']}", fill="#666")
        self.create_text(4, top, anchor="nw", text="high", fill="#888", font=("TkDefaultFont", 7))
        self.create_text(4, bottom, anchor="sw", text="low", fill="#888", font=("TkDefaultFont", 7))


class App:
    def __init__(self, root):
        self.root = root
        root.title("MaskQC - Train the Learned quality model")
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.worker = None
        self.last_summary = None
        self.vars = {}
        self.build()
        self.load_settings(DEFAULTS)
        root.after(100, self.poll)
        root.protocol("WM_DELETE_WINDOW", self.close)

    # ---------- layout ----------
    def build(self):
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)
        left, right = ttk.Frame(outer), ttk.Frame(outer)
        left.pack(side="left", fill="y")
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))

        tabs = ttk.Notebook(left)
        tabs.pack(fill="x")
        data = ttk.Frame(tabs, padding=8)
        opts = ttk.Frame(tabs, padding=8)
        errs = ttk.Frame(tabs, padding=8)
        tabs.add(data, text="1. Data")
        tabs.add(opts, text="2. Training")
        tabs.add(errs, text="3. Synthetic errors")

        ttk.Label(data, text="External training data only - never official challenge files.\n"
                             "Masks must be the correct (unperturbed) references; errors are generated during training.",
                  foreground="#a33").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 6))
        self.mode = tk.StringVar(value="folders")
        ttk.Radiobutton(data, text="Image folder + mask folder (matched by name)", value="folders",
                        variable=self.mode, command=self.toggle).grid(row=1, column=0, columnspan=3, sticky="w")
        ttk.Radiobutton(data, text="Manifest CSV (columns image, mask, optional group)", value="manifest",
                        variable=self.mode, command=self.toggle).grid(row=2, column=0, columnspan=3, sticky="w")
        self.path_rows = {}
        for r, (key, label, kind) in enumerate([("image_dir", "Images", "dir"), ("mask_dir", "Masks", "dir"),
                                                ("manifest", "Manifest", "csv"), ("output", "Output", "dir")], 3):
            var = tk.StringVar()
            self.vars[key] = var
            ttk.Label(data, text=label).grid(row=r, column=0, sticky="w")
            entry = ttk.Entry(data, textvariable=var, width=46)
            entry.grid(row=r, column=1, padx=4, pady=2)
            button = ttk.Button(data, text="Browse...", command=lambda k=key, t=kind: self.browse(k, t))
            button.grid(row=r, column=2)
            self.path_rows[key] = (entry, button)
        ttk.Label(data, text="Mask names may end in _mask, _label, _seg or _gt. 2D and 3D, binary,\n"
                             "semantic or instance labels; background = 0. Files of one specimen\n"
                             "should share a group (manifest) so they never split across train/val.",
                  foreground="#555").grid(row=7, column=0, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Button(data, text="Check data", command=self.check).grid(row=8, column=0, columnspan=3, pady=(6, 0))

        for i, (key, label, typ, tip) in enumerate(NUMBERS):
            self.number(opts, key, label, tip, i // 2, (i % 2) * 2)
        row = len(NUMBERS) // 2 + 1
        ttk.Label(opts, text="Device").grid(row=row, column=0, sticky="w")
        self.vars["device"] = tk.StringVar()
        ttk.Combobox(opts, textvariable=self.vars["device"], values=["auto", "cuda", "cpu"], width=8,
                     state="readonly").grid(row=row, column=1, sticky="w")
        for j, (key, label, tip) in enumerate([
                ("consensus", "Consensus channel", "Adds the leave-one-out agreement of the other candidates as an input."),
                ("tta", "Test-time augmentation", "Inference only: average the 8 flips/rotations of every input. About 8x slower prediction; on held-out official SEM images it raised top-1 from 0.60 to 0.78 (dev split)."),
                ("class_channels", "Class channels", "Adds the label map and the per-pixel share of other candidates with a different label. Needed for multi-class masks."),
                ("pretrained", "ImageNet init", "Start from ImageNet ResNet18 weights (downloads once, about 45 MB)."),
                ("amp", "Mixed precision", "Faster on CUDA. Ignored on CPU.")]):
            self.check_box(opts, key, label, tip, row + 1 + j // 2, 2 * (j % 2))

        ttk.Label(errs, text="Error types").grid(row=0, column=0, columnspan=3, sticky="w")
        self.op_vars = {}
        for i, op in enumerate(ds.ERRORS):
            var = tk.BooleanVar()
            self.op_vars[op] = var
            ttk.Checkbutton(errs, text=ERROR_LABELS[op], variable=var).grid(row=1 + i // 3, column=i % 3, sticky="w")
        ttk.Label(errs, text="Placement (each candidate picks one enabled mode)").grid(
            row=4, column=0, columnspan=3, sticky="w", pady=(8, 0))
        self.mode_vars = {}
        for i, mode in enumerate(ds.MODES):
            var = tk.BooleanVar()
            self.mode_vars[mode] = var
            ttk.Checkbutton(errs, text=MODE_LABELS["global_" if mode == "global" else mode],
                            variable=var).grid(row=5 + i, column=0, columnspan=3, sticky="w")
        self.check_box(errs, "adaptive", "Adaptive strength (percent of object diameter)",
                       "Strength fields become percentages (1-50) of the local object size, so thin and thick "
                       "structures receive comparable damage. Uses adaptive.py from the perturbation tool.", 8, 0, 3)
        self.check_box(errs, "balance", "Balance target Dice bands",
                       "Cycle candidates through [0.90,1), [0.75,0.90), [0.50,0.75), [0,0.50) so quality labels "
                       "are spread evenly.", 9, 0, 3)
        for i, (key, label, typ, tip) in enumerate(ERROR_NUMBERS):
            self.number(errs, key, label, tip, 10 + i // 2, (i % 2) * 2)

        buttons = ttk.Frame(left)
        buttons.pack(fill="x", pady=8)
        self.start_button = ttk.Button(buttons, text="Start training", command=self.start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(buttons, text="Stop", command=self.request_stop, state="disabled")
        self.stop_button.pack(side="left", padx=4)
        ttk.Button(buttons, text="Load config", command=self.load_config).pack(side="left", padx=4)
        ttk.Button(buttons, text="Save config", command=self.save_config).pack(side="left")

        self.status = tk.StringVar(value="Ready")
        ttk.Label(right, textvariable=self.status).pack(anchor="w")
        self.bar = ttk.Progressbar(right, maximum=1)
        self.bar.pack(fill="x", pady=4)
        self.plot = Plot(right)
        self.plot.pack(fill="x")
        self.text = tk.Text(right, width=72, height=20, wrap="word")
        self.text.pack(fill="both", expand=True, pady=6)
        after = ttk.Frame(right)
        after.pack(fill="x")
        self.install_button = ttk.Button(after, text="Use best model in pipeline", command=self.install,
                                         state="disabled")
        self.install_button.pack(side="left")
        self.open_button = ttk.Button(after, text="Open run folder", state="disabled",
                                      command=lambda: open_path(self.last_summary["run"]))
        self.open_button.pack(side="left", padx=4)
        self.toggle()

    def check_box(self, parent, key, label, tip, row, col, span=2):
        var = tk.BooleanVar()
        self.vars[key] = var
        box = ttk.Checkbutton(parent, text=label, variable=var)
        box.grid(row=row, column=col, columnspan=span, sticky="w")
        Tip(box, tip)

    def number(self, parent, key, label, tip, row, col):
        var = tk.StringVar()
        self.vars[key] = var
        lab = ttk.Label(parent, text=label)
        lab.grid(row=row, column=col, sticky="w", padx=(0, 4), pady=2)
        ttk.Entry(parent, textvariable=var, width=9).grid(row=row, column=col + 1, sticky="w", padx=(0, 10))
        Tip(lab, tip)

    def toggle(self):
        manifest = self.mode.get() == "manifest"
        for key, (entry, button) in self.path_rows.items():
            if key == "output":
                continue
            state = "normal" if (key == "manifest") == manifest else "disabled"
            entry.config(state=state)
            button.config(state=state)

    def browse(self, key, kind):
        if kind == "csv":
            path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
        else:
            path = filedialog.askdirectory()
        if path:
            self.vars[key].set(path)

    # ---------- settings ----------
    def load_settings(self, cfg):
        cfg = dict(DEFAULTS, **cfg)
        for key, var in self.vars.items():
            if key in cfg:
                var.set(cfg[key])
        for op, var in self.op_vars.items():
            var.set(op in cfg["ops"])
        for mode, var in self.mode_vars.items():
            var.set(mode in cfg["modes"])
        self.mode.set("manifest" if cfg.get("manifest") else "folders")
        self.toggle()

    def settings(self, need_output=True):
        cfg = {}
        types = {k: t for k, _, t, _ in NUMBERS + ERROR_NUMBERS}
        for key, var in self.vars.items():
            value = var.get()
            if key in types:
                try:
                    value = types[key](value)
                except ValueError:
                    raise ValueError(f"{key}: '{value}' is not a valid {types[key].__name__}")
            cfg[key] = value
        if self.mode.get() == "manifest":
            cfg["image_dir"] = cfg["mask_dir"] = ""
        else:
            cfg["manifest"] = ""
        cfg["ops"] = [op for op, var in self.op_vars.items() if var.get()]
        cfg["modes"] = [mode for mode, var in self.mode_vars.items() if var.get()]
        checks = [(cfg["size"] >= 32, "Input size must be at least 32"),
                  (cfg["epochs"] >= 1 and cfg["repeats"] >= 1 and cfg["groups_per_batch"] >= 1, "Epochs, repeats and batch must be positive"),
                  (cfg["candidates"] >= 2, "Need at least two candidates per group"),
                  (0 <= cfg["val_fraction"] < 1, "Validation fraction must be in [0, 1)"),
                  (1 <= cfg["low"] <= cfg["high"], "Need 1 <= min strength <= max strength"),
                  (0 <= cfg["identity"] <= 1, "Share of perfect copies must be in [0, 1]"),
                  (cfg["max_drop"] >= 1 and cfg["lr"] > 0 and cfg["workers"] >= 0, "Check removal count, learning rate and workers"),
                  (bool(cfg["ops"]), "Select at least one error type"),
                  (bool(cfg["modes"]), "Select at least one placement mode"),
                  (not cfg["adaptive"] or cfg["high"] <= 50, "Adaptive strength is a percentage: use 1 to 50"),
                  (cfg["trials"] >= 1 and cfg["slab_half"] >= 0, "Trials must be positive and slab half-depth non-negative"),
                  (bool(cfg["output"]) or not need_output, "Choose an output folder")]
        for ok, msg in checks:
            if not ok:
                raise ValueError(msg)
        return cfg

    def load_config(self):
        path = filedialog.askopenfilename(filetypes=[("Config", "*.json")])
        if path:
            self.load_settings(json.loads(Path(path).read_text(encoding="utf-8")))

    def save_config(self):
        try:
            cfg = self.settings()
        except ValueError as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("Config", "*.json")])
        if path:
            Path(path).write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # ---------- actions ----------
    def log(self, msg):
        self.text.insert("end", msg + "\n")
        self.text.see("end")

    def check(self):
        try:
            cfg = self.settings(need_output=False)
        except ValueError as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return
        self.run_thread(self._check, cfg)

    def _check(self, cfg):
        from collections import Counter
        if __package__:
            from .train import collect_pairs
        else:
            from train import collect_pairs
        pairs, problems = collect_pairs(cfg)
        self.events.put(("log", f"Found {len(pairs)} pairs in {len({p.group for p in pairs})} groups."))
        for msg in problems[:15]:
            self.events.put(("log", "  Warning: " + msg))
        if len(problems) > 15:
            self.events.put(("log", f"  ... {len(problems) - 15} more warnings"))
        kinds, labels, bad = Counter(), Counter(), 0
        for i, p in enumerate(pairs):
            self.events.put(("progress", (i + 1, len(pairs))))
            try:
                img, msk = ds.read_image(p.image), ds.read_reference(p.mask)
                if img.shape != msk.shape:
                    raise ValueError(f"shape {img.shape} vs mask {msk.shape}")
                ids = int(len(set(msk.ravel().tolist())) - (0 in msk))
                kinds[f"{img.ndim}D {tuple(img.shape)}"] += 1
                labels["empty" if ids == 0 else "binary" if ids == 1 else f"{ids} labels"] += 1
            except Exception as exc:
                bad += 1
                self.events.put(("log", f"  Problem: {p.image.name}: {exc}"))
        for k, n in kinds.most_common(8):
            self.events.put(("log", f"  {n} x {k}"))
        self.events.put(("log", "  Label content: " + ", ".join(f"{n} {k}" for k, n in labels.most_common())))
        try:
            train_pairs, val_pairs = ds.split_pairs(pairs, cfg["val_fraction"], cfg["seed"])
            self.events.put(("log", f"  Split by group: {len(train_pairs)} train / {len(val_pairs)} validation pairs"))
        except ValueError as exc:
            self.events.put(("log", f"  Split problem: {exc}"))
        self.events.put(("log", f"Check finished: {bad} unreadable pair(s)."))
        return None

    def start(self):
        try:
            cfg = self.settings()
        except ValueError as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return
        try:
            import torch  # noqa: F401
            import torchvision  # noqa: F401
        except ImportError:
            messagebox.showerror("PyTorch missing", "Install torch and torchvision first. See methods/learned/README.md.")
            return
        self.plot.reset()
        self.stop.clear()
        self.stop_button.config(state="normal")
        self.run_thread(self._train, cfg)

    def _train(self, cfg):
        if __package__:
            from .train import train
        else:
            from train import train
        return train(cfg, log=lambda m: self.events.put(("log", m)),
                     on_epoch=lambda r: self.events.put(("epoch", r)),
                     on_step=lambda d, t: self.events.put(("progress", (d, t))), stop=self.stop)

    def run_thread(self, func, cfg):
        if self.worker and self.worker.is_alive():
            return
        self.start_button.config(state="disabled")
        self.status.set("Working...")

        def body():
            try:
                self.events.put(("done", func(cfg)))
            except Exception as exc:
                self.events.put(("error", f"{type(exc).__name__}: {exc}"))
        self.worker = threading.Thread(target=body, daemon=True)
        self.worker.start()

    def request_stop(self):
        self.stop.set()
        self.status.set("Stopping after the current batch...")

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "log":
                    self.log(value)
                elif kind == "progress":
                    done, total = value
                    self.bar.config(maximum=max(total, 1), value=done)
                elif kind == "epoch":
                    self.plot.add(value)
                    self.status.set(f"Epoch {value['epoch']} done (best {value['best_epoch']})")
                elif kind in ("done", "error"):
                    self.start_button.config(state="normal")
                    self.stop_button.config(state="disabled")
                    if kind == "error":
                        self.status.set("Failed")
                        self.log("ERROR " + value)
                        messagebox.showerror("Failed", value)
                    else:
                        self.status.set("Finished")
                        if value:
                            self.last_summary = value
                            self.install_button.config(state="normal")
                            self.open_button.config(state="normal")
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def install(self):
        best = Path(self.last_summary["best"])
        if not best.is_file():
            messagebox.showerror("No checkpoint", f"{best} not found")
            return
        if WEIGHTS.exists() and not messagebox.askyesno("Replace model", f"Replace the existing model?\n{WEIGHTS}"):
            return
        target = install(best)
        self.log(f"Installed {best} -> {target}. python main.py now uses it for the learned method.")

    def close(self):
        if self.worker and self.worker.is_alive():
            if not messagebox.askyesno("Training running", "Stop training and quit?"):
                return
            self.stop.set()
        self.root.destroy()


def run():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    run()
