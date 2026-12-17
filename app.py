"""MaskQC desktop app: rank candidate segmentations of one image or a whole dataset, without ground truth.

Run from the repository root:  python app.py   (on Windows you can double-click MaskQC.cmd)

Two inputs:
  - Dataset folder: the official layout (image/ + segmentations/ with <image>_pred_*.tif, or data.csv).
  - One image: pick an image file and its candidate masks (TIFF; PNG/BMP/JPEG with Pillow; NPY).
All available methods score every candidate. The app writes results.csv and an offline report.html,
shows the recommendation per sample and opens the report in the browser. No reference masks are read.
"""
import csv
import queue
import threading
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np

import loader
from main import csv_rows
from pipeline import METHODS, combine, run_pipeline

MASK_TYPES = [("Images and masks", "*.tif *.tiff *.png *.bmp *.jpg *.jpeg *.npy"), ("All files", "*.*")]


# ---------- core functions (no GUI; used by the tests) ----------
def read_array(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        import tifffile
        return tifffile.imread(path)
    if suffix == ".npy":
        return np.load(path, allow_pickle=False)
    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError(f"{path.name}: install Pillow to read {suffix} files, or use TIFF") from exc
    with Image.open(path) as im:
        return np.asarray(im)


def load_files(image_path, mask_paths):
    """One image plus candidate masks, prepared exactly like loader.load."""
    image = np.asarray(read_array(image_path), dtype=np.float32)
    if image.ndim == 3 and image.shape[-1] in (3, 4):
        image = image[..., :3].mean(-1)           # RGB(A) picture of a greyscale image
    if image.ndim not in (2, 3) or not np.isfinite(image).all():
        raise ValueError(f"{Path(image_path).name}: expected a finite 2D image or 3D volume")
    image -= image.min()
    if image.max() > 0:
        image /= image.max()
    masks, ids = [], []
    for p in mask_paths:
        m = np.asarray(read_array(p))
        if m.ndim == image.ndim + 1 and m.shape[-1] in (3, 4):
            m = m[..., 0]
        if m.shape != image.shape:
            raise ValueError(f"{Path(p).name}: shape {m.shape} differs from the image {image.shape}")
        if m.dtype.kind not in "biu" or m.min() < 0:
            raise ValueError(f"{Path(p).name}: masks must contain non-negative integer labels")
        masks.append(m.astype(np.int32))
        ids.append(Path(p).stem)
    if len(masks) < 2:
        raise ValueError("Select at least two candidate masks to compare")
    if len(set(ids)) != len(ids):
        ids = [f"{i + 1}_{n}" for i, n in enumerate(ids)]
    meta = dict(sample_id=Path(image_path).stem, ndim=image.ndim, background=0, spacing=None,
                candidate_ids=ids, full_shape=image.shape, preview=False,
                mask_type="semantic" if any(m.max() > 1 for m in masks) else "binary")
    return image, masks, meta


def run_batch(jobs, out_dir, methods=METHODS, log=print, progress=None, stop=None):
    """Score each job (a function returning image, masks, metadata). Writes results.csv and report.html.

    Returns a list of per-sample summaries for display."""
    from report import card, page
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, cards, summary = [], [], []
    for i, get in enumerate(jobs):
        if stop is not None and stop.is_set():
            log("Stopped by user.")
            break
        try:
            image, masks, meta = get()
        except Exception as exc:
            log(f"Could not load sample {i + 1}: {exc}")
            continue
        log(f"Scoring {meta['sample_id']} ({len(masks)} candidates, {image.ndim}D) ...")
        results = run_pipeline(image, masks, meta, methods=methods)
        rec = combine(results)
        for name, r in results.items():
            if r.get("error"):
                log(f"  {name}: error {r['error'][:160]}")
            elif not r["available"]:
                log(f"  {name}: unavailable ({str(r['details'].get('reason', ''))[:160]})")
        rows += csv_rows(meta, results, rec)
        cards.append(card(image, masks, meta, results, rec))
        summary.append(dict(sample_id=meta["sample_id"], n=len(masks), top=rec["top"], primary=rec["primary"],
                            confidence=rec["confidence"] or "-", review=rec["review"],
                            reasons="; ".join(rec["reasons"])))
        log(f"  recommended {rec['top']} by {rec['primary']}" + ("  [review]" if rec["review"] else ""))
        if progress:
            progress(i + 1, len(jobs))
        del image, masks
    if cards:
        with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (out_dir / "report.html").write_text(page(cards), encoding="utf-8")
        log(f"Saved {out_dir / 'report.html'} and results.csv")
    return summary


# ---------- GUI ----------
class App:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk, self.root = tk, ttk, root
        root.title("MaskQC: rank segmentations without ground truth")
        self.f = f = max(1.0, root.winfo_fpixels("1i") / 96)   # display scaling
        root.geometry(f"{int(1180 * f)}x{int(840 * f)}")
        ttk.Style(root).configure("Treeview", rowheight=int(24 * f))
        self.q, self.stop, self.worker, self.out = queue.Queue(), threading.Event(), None, None
        self.mode = tk.StringVar(value="folder")
        self.folder, self.image = tk.StringVar(), tk.StringVar()
        self.output = tk.StringVar(value=str(Path.home() / "MaskQC_results"))
        self.depth = tk.StringVar()
        self.use = {m: tk.BooleanVar(value=True) for m in METHODS}
        self.masks, self.samples = [], []
        self.build()
        root.after(100, self.poll)

    def build(self):
        tk, ttk = self.tk, self.ttk
        pad = dict(padx=8, pady=4)
        head = ttk.Frame(self.root)
        head.pack(fill="x", **pad)
        ttk.Label(head, text="MaskQC", font=("Segoe UI", 18, "bold")).pack(side="left")
        ttk.Label(head, text="  Pick the best of several candidate masks, with no ground truth.",
                  foreground="#57606a").pack(side="left")

        src = ttk.LabelFrame(self.root, text="1. Input")
        src.pack(fill="x", **pad)
        ttk.Radiobutton(src, text="Dataset folder", variable=self.mode, value="folder").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(src, textvariable=self.folder, width=70).grid(row=0, column=1, sticky="we", **pad)
        ttk.Button(src, text="Choose folder...", command=self.pick_folder).grid(row=0, column=2, **pad)
        ttk.Label(src, text="Folder with image/ and segmentations/ (<image>_pred_*.tif), or an official data.csv.",
                  foreground="#57606a").grid(row=1, column=1, sticky="w", padx=8)
        ttk.Radiobutton(src, text="One image", variable=self.mode, value="files").grid(row=2, column=0, sticky="w", **pad)
        ttk.Entry(src, textvariable=self.image, width=70).grid(row=2, column=1, sticky="we", **pad)
        ttk.Button(src, text="Choose image...", command=self.pick_image).grid(row=2, column=2, **pad)
        self.mask_label = ttk.Label(src, text="No masks selected", foreground="#57606a")
        self.mask_label.grid(row=3, column=1, sticky="w", padx=8)
        b = ttk.Frame(src)
        b.grid(row=3, column=2, **pad)
        ttk.Button(b, text="Add masks...", command=self.pick_masks).pack(side="left")
        ttk.Button(b, text="Clear", command=self.clear_masks).pack(side="left", padx=4)
        src.columnconfigure(1, weight=1)

        opt = ttk.LabelFrame(self.root, text="2. Options")
        opt.pack(fill="x", **pad)
        ttk.Label(opt, text="Methods:").grid(row=0, column=0, sticky="w", **pad)
        for i, m in enumerate(METHODS):
            ttk.Checkbutton(opt, text=m, variable=self.use[m]).grid(row=0, column=1 + i, sticky="w", **pad)
        ttk.Label(opt, text="3D: central slices only (blank = whole volume):").grid(row=0, column=5, sticky="e", **pad)
        ttk.Entry(opt, textvariable=self.depth, width=6).grid(row=0, column=6, sticky="w", **pad)
        ttk.Label(opt, text="Save results to:").grid(row=1, column=0, sticky="w", **pad)
        ttk.Entry(opt, textvariable=self.output, width=70).grid(row=1, column=1, columnspan=5, sticky="we", **pad)
        ttk.Button(opt, text="Choose...", command=self.pick_output).grid(row=1, column=6, **pad)

        run = ttk.Frame(self.root)
        run.pack(fill="x", **pad)
        self.run_btn = ttk.Button(run, text="3. Run MaskQC", command=self.start)
        self.run_btn.pack(side="left")
        ttk.Button(run, text="Stop", command=self.stop.set).pack(side="left", padx=6)
        self.bar = ttk.Progressbar(run, length=300)
        self.bar.pack(side="left", padx=10)
        self.open_btn = ttk.Button(run, text="Open report", command=self.open_report, state="disabled")
        self.open_btn.pack(side="right")
        ttk.Button(run, text="Open results folder", command=self.open_folder).pack(side="right", padx=6)

        res = ttk.LabelFrame(self.root, text="Recommendations")
        res.pack(fill="both", expand=True, **pad)
        cols = ("sample", "n", "top", "by", "confidence", "flag")
        self.table = ttk.Treeview(res, columns=cols, show="headings", height=8)
        for c, title, w in zip(cols, ("Sample", "Candidates", "Recommended mask", "By", "Confidence", "Review"),
                               (150, 90, 250, 95, 100, 420)):
            self.table.heading(c, text=title)
            self.table.column(c, width=int(w * self.f), anchor="w")
        self.table.tag_configure("review", foreground="#9a6700")
        self.table.pack(fill="both", expand=True, padx=4, pady=4)

        self.text = tk.Text(self.root, height=8, font=("Consolas", 9))
        self.text.pack(fill="both", **pad)
        self.log("Ready. Choose a dataset folder or one image with its candidate masks, then press Run.")

    # --- small helpers
    def log(self, msg):
        self.text.insert("end", f"{datetime.now():%H:%M:%S}  {msg}\n")
        self.text.see("end")

    def pick_folder(self):
        from tkinter import filedialog
        d = filedialog.askdirectory(title="Dataset folder")
        if d:
            self.folder.set(d)
            self.mode.set("folder")
            n = sum(1 for _ in loader.samples(d))
            self.log(f"Found {n} sample(s) in {d}")

    def pick_image(self):
        from tkinter import filedialog
        f = filedialog.askopenfilename(title="Image", filetypes=MASK_TYPES)
        if f:
            self.image.set(f)
            self.mode.set("files")

    def pick_masks(self):
        from tkinter import filedialog
        fs = filedialog.askopenfilenames(title="Candidate masks", filetypes=MASK_TYPES)
        if fs:
            self.masks += [f for f in fs if f not in self.masks]
            self.mode.set("files")
            self.mask_label.config(text=f"{len(self.masks)} masks: " + ", ".join(Path(m).name for m in self.masks)[:110])

    def clear_masks(self):
        self.masks = []
        self.mask_label.config(text="No masks selected")

    def pick_output(self):
        from tkinter import filedialog
        d = filedialog.askdirectory(title="Save results to")
        if d:
            self.output.set(d)

    def open_report(self):
        if self.out and (self.out / "report.html").exists():
            webbrowser.open((self.out / "report.html").as_uri())

    def open_folder(self):
        target = self.out or Path(self.output.get())
        if target.exists():
            webbrowser.open(target.as_uri())

    # --- run
    def jobs(self):
        depth = int(self.depth.get()) if self.depth.get().strip() else None
        if self.mode.get() == "folder":
            if not self.folder.get():
                raise ValueError("Choose a dataset folder first")
            found = list(loader.samples(self.folder.get()))
            if not found:
                raise ValueError("No samples found. Expected image/ and segmentations/ with <image>_pred_*.tif")
            return [lambda s=s: loader.load(s, depth) for s in found]
        if not self.image.get():
            raise ValueError("Choose an image first")
        image, masks = self.image.get(), list(self.masks)
        return [lambda: load_files(image, masks)]

    def start(self):
        from tkinter import messagebox
        if self.worker and self.worker.is_alive():
            return
        methods = [m for m in METHODS if self.use[m].get()]
        try:
            if not methods:
                raise ValueError("Select at least one method")
            jobs = self.jobs()
        except Exception as exc:
            messagebox.showerror("MaskQC", str(exc))
            return
        self.out = Path(self.output.get()) / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.stop.clear()
        self.table.delete(*self.table.get_children())
        self.bar.config(value=0, maximum=len(jobs))
        self.run_btn.config(state="disabled")
        self.open_btn.config(state="disabled")
        self.log(f"Running {', '.join(methods)} on {len(jobs)} sample(s). First run loads the models.")

        def body():
            try:
                summary = run_batch(jobs, self.out, methods, log=lambda m: self.q.put(("log", m)),
                                    progress=lambda i, n: self.q.put(("progress", i)), stop=self.stop)
                self.q.put(("done", summary))
            except Exception as exc:
                self.q.put(("log", f"Error: {type(exc).__name__}: {exc}"))
                self.q.put(("done", []))
        self.worker = threading.Thread(target=body, daemon=True)
        self.worker.start()

    def poll(self):
        try:
            while True:
                kind, value = self.q.get_nowait()
                if kind == "log":
                    self.log(value)
                elif kind == "progress":
                    self.bar.config(value=value)
                elif kind == "done":
                    for s in value:
                        self.table.insert("", "end", tags=("review",) if s["review"] else (), values=(
                            s["sample_id"], s["n"], s["top"], s["primary"], s["confidence"],
                            ("Review: " + s["reasons"]) if s["review"] else "OK"))
                    self.run_btn.config(state="normal")
                    if value:
                        self.open_btn.config(state="normal")
                        self.open_report()
        except queue.Empty:
            pass
        self.root.after(150, self.poll)


def make_root():
    """Tk root window; sharp text on scaled Windows displays."""
    import sys
    import tkinter as tk
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    return tk.Tk()


def run():
    root = make_root()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    run()
