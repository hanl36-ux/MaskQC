"""Use a trained Learned model: score and rank candidate masks for one image or a whole dataset.

Run from the repository root:  python -m methods.learned.predict_gui
On Windows you can double-click PredictRun.cmd.

Prediction only. This tool never reads key.csv, sample_groundtruth or any reference;
candidate IDs only label the results.
"""
import csv
import queue
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import tifffile

if __package__:
    from . import dataset as ds
    from .method import DEFAULT_WEIGHTS, predict
    from .streaming import predict_files
else:
    import dataset as ds
    from method import DEFAULT_WEIGHTS, predict
    from streaming import predict_files

CSV_FIELDS = ["sample_id", "ndim", "shape", "n_candidates", "rank", "candidate_id", "score", "logit",
              "slices_used", "weights", "error"]


# ---------- core functions (also used by tests) ----------
def model_info(path):
    import torch
    meta = torch.load(path, map_location="cpu", weights_only=True)["meta"]
    cfg, m = meta["config"], meta.get("metrics") or {}
    text = (f"Epoch {meta.get('epoch')}  |  input {cfg['size']} px  |  channels {', '.join(meta['channels'])}\n"
            f"Trained {meta.get('created', '?')[:16]}  |  {meta.get('n_train_slices')} train / "
            f"{meta.get('n_val_slices')} val slices")
    if "val_spearman" in m:
        text += f"\nValidation (synthetic): Spearman {m['val_spearman']:.3f}, MAE {m['val_mae']:.3f}, top-1 {m['val_top1']:.2f}"
    return text


def load_custom(image_path, mask_paths):
    """One raw image plus candidate masks from any supported format."""
    image = ds.read_image(image_path)
    image -= image.min()
    if image.max() > 0:
        image /= image.max()
    masks, ids = [], []
    for p in mask_paths:
        m = ds.read_reference(p)
        if m.shape != image.shape:
            raise ValueError(f"{Path(p).name}: shape {m.shape} differs from image {image.shape}")
        masks.append(m)
        ids.append(Path(p).name)
    if not masks:
        raise ValueError("Select at least one candidate mask")
    return image, masks, ids


def rank_rows(sample_id, image, ids, scores, details):
    # Rank by logit when available: it keeps the order of near-perfect candidates.
    key = details.get("logits") or list(scores)
    order = sorted(range(len(ids)), key=lambda i: -key[i])
    rank = {i: r + 1 for r, i in enumerate(order)}
    return [dict(sample_id=sample_id, ndim=image.ndim, shape="x".join(map(str, image.shape)),
                 n_candidates=len(ids), rank=rank[i], candidate_id=ids[i], score=float(scores[i]),
                 logit=float(key[i]) if details.get("logits") else "",
                 slices_used=" ".join(map(str, details["slices"])), weights=details["weights"], error="")
            for i in order]


def score_dataset(root, weights, out_csv, depth=None, names=None, log=print, progress=None, stop=None):
    """Score every sample found by the shared loader under root and write one CSV."""
    import loader
    records = [r for r in loader.samples(root) if names is None or r[0] in names]
    if not records:
        raise ValueError("No samples found under this folder")
    out_csv = Path(out_csv)
    done = failed = 0
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for i, record in enumerate(records, 1):
            if stop is not None and stop.is_set():
                log("Stopped by user.")
                break
            try:
                if depth is None:
                    # Streamed: reads only the slices the model uses (low memory for 512^3 volumes).
                    name, raw, paths = record
                    scores, details = predict_files(raw, paths, weights)
                    ids = [p.parent.name if p.parent.name.endswith("_labels") else p.stem for p in paths]
                    with tifffile.TiffFile(raw) as tif:
                        shape = tif.series[0].shape
                    rows = rank_rows(name, np.empty((0,) * len(shape)), ids, scores, details)
                    for r in rows:
                        r["shape"] = "x".join(map(str, shape))
                else:
                    image, masks, meta = loader.load(record, depth)
                    scores, details = predict(image, masks, weights)
                    rows = rank_rows(meta["sample_id"], image, meta["candidate_ids"], scores, details)
                    del image, masks
                writer.writerows(rows)
                log(f"{rows[0]['sample_id']}: best {rows[0]['candidate_id']} ({rows[0]['score']:.3f})")
                done += 1
            except Exception as exc:  # keep going; record the failure
                failed += 1
                writer.writerow(dict(sample_id=record[0], error=f"{type(exc).__name__}: {exc}"))
                log(f"{record[0]}: ERROR {type(exc).__name__}: {exc}")
            f.flush()
            if progress:
                progress(i, len(records))
    return dict(csv=str(out_csv), scored=done, failed=failed, total=len(records))


def overlay(image, mask, size=440):
    """RGB preview: image in gray, candidate foreground green, label boundaries red."""
    from PIL import Image
    from scipy import ndimage as ndi
    if image.ndim == 3:
        z = int(np.argmax(mask.reshape(len(mask), -1).sum(1))) if mask.any() else len(mask) // 2
        image, mask, title = image[z], mask[z], f"z = {z}"
    else:
        title = ""
    gray = (ds.normalize(image) * 255).astype(np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)
    fg = mask > 0
    rgb[fg] = rgb[fg] * 0.6 + np.array([40, 220, 120]) * 0.4
    edge = (ndi.maximum_filter(mask, 3) != ndi.minimum_filter(mask, 3))
    rgb[edge] = [255, 60, 60]
    picture = Image.fromarray(rgb.clip(0, 255).astype(np.uint8))
    picture.thumbnail((size, size), Image.Resampling.NEAREST if max(mask.shape) < size else Image.Resampling.BILINEAR)
    return picture, title


# ---------- GUI ----------
class App:
    def __init__(self, root):
        self.root = root
        root.title("MaskQC - Score candidate masks with the Learned model")
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.worker = None
        self.current = None  # (image, masks, ids) of the last scored sample
        self.photo = None
        self.build()
        if DEFAULT_WEIGHTS.is_file():
            self.weights.set(str(DEFAULT_WEIGHTS))
            self.show_info()
        # Datasets usually sit in the folder that holds the repository (data.csv or extracted folders).
        parent = Path(__file__).resolve().parents[3]
        if (parent / "data.csv").is_file() or any(parent.glob("*/*/segmentations")):
            self.root_dir.set(str(parent))
        root.after(100, self.poll)

    def build(self):
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        top = ttk.LabelFrame(outer, text="Model", padding=8)
        top.pack(fill="x")
        self.weights = tk.StringVar()
        ttk.Entry(top, textvariable=self.weights, width=80).grid(row=0, column=0, padx=(0, 4))
        ttk.Button(top, text="Browse...", command=self.pick_model).grid(row=0, column=1)
        self.info = tk.StringVar(value="Choose a checkpoint (best.pt). The installed model is used by default.")
        ttk.Label(top, textvariable=self.info, foreground="#444", justify="left").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))

        body = ttk.Frame(outer)
        body.pack(fill="both", expand=True, pady=8)
        left, right = ttk.Frame(body), ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)
        right.pack(side="left", fill="y", padx=(10, 0))

        tabs = ttk.Notebook(left)
        tabs.pack(fill="x")
        official, custom = ttk.Frame(tabs, padding=8), ttk.Frame(tabs, padding=8)
        tabs.add(official, text="Dataset folder")
        tabs.add(custom, text="Custom files")

        self.root_dir = tk.StringVar()
        self.depth = tk.StringVar()
        ttk.Label(official, text="Folder containing the extracted datasets (image/ + segmentations/, or data.csv)").grid(
            row=0, column=0, columnspan=3, sticky="w")
        ttk.Entry(official, textvariable=self.root_dir, width=56).grid(row=1, column=0, columnspan=2, sticky="we")
        ttk.Button(official, text="Browse...", command=lambda: self.pick_dir(self.root_dir)).grid(row=1, column=2)
        ttk.Button(official, text="List samples", command=self.list_samples).grid(row=2, column=0, sticky="w", pady=4)
        ttk.Label(official, text="Volume slices to read (blank = full volume)").grid(row=2, column=1, sticky="e")
        ttk.Entry(official, textvariable=self.depth, width=6).grid(row=2, column=2, sticky="w")
        self.samples = tk.Listbox(official, height=8, selectmode="extended", exportselection=False)
        self.samples.grid(row=3, column=0, columnspan=3, sticky="we")
        self.samples.bind("<Double-Button-1>", lambda e: self.score_selected())
        row = ttk.Frame(official)
        row.grid(row=4, column=0, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Button(row, text="Score selected", command=self.score_selected).pack(side="left")
        ttk.Button(row, text="Score all -> CSV", command=lambda: self.score_all(False)).pack(side="left", padx=4)
        ttk.Button(row, text="Selected -> CSV", command=lambda: self.score_all(True)).pack(side="left")
        self.stop_button = ttk.Button(row, text="Stop", command=self.stop.set, state="disabled")
        self.stop_button.pack(side="left", padx=4)

        self.image_path = tk.StringVar()
        self.mask_paths = []
        ttk.Label(custom, text="Raw image (2D or 3D)").grid(row=0, column=0, sticky="w")
        ttk.Entry(custom, textvariable=self.image_path, width=56).grid(row=1, column=0, sticky="we")
        ttk.Button(custom, text="Browse...", command=self.pick_image).grid(row=1, column=1)
        ttk.Label(custom, text="Candidate masks (same shape, select several)").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.mask_list = tk.Listbox(custom, height=6)
        self.mask_list.grid(row=3, column=0, sticky="we")
        ttk.Button(custom, text="Add masks...", command=self.pick_masks).grid(row=3, column=1, sticky="n")
        ttk.Button(custom, text="Clear", command=self.clear_masks).grid(row=3, column=1, sticky="s")
        ttk.Button(custom, text="Score", command=self.score_custom).grid(row=4, column=0, sticky="w", pady=6)

        ttk.Label(left, text="Ranking (best first). Click a row to preview it.").pack(anchor="w", pady=(8, 0))
        self.table = ttk.Treeview(left, columns=("rank", "candidate", "score"), show="headings", height=8)
        for col, width in (("rank", 50), ("candidate", 300), ("score", 90)):
            self.table.heading(col, text=col.capitalize())
            self.table.column(col, width=width, anchor="w" if col == "candidate" else "center")
        self.table.pack(fill="x")
        self.table.bind("<<TreeviewSelect>>", self.show_preview)
        actions = ttk.Frame(left)
        actions.pack(fill="x", pady=4)
        ttk.Button(actions, text="Save this ranking as CSV", command=self.save_ranking).pack(side="left")
        evaluate_button = ttk.Button(actions, text="Evaluate predictions vs answers...", command=self.evaluate_csv)
        evaluate_button.pack(side="left", padx=6)
        self.bar = ttk.Progressbar(left, maximum=1)
        self.bar.pack(fill="x")
        self.log_box = tk.Text(left, height=7, wrap="word")
        self.log_box.pack(fill="both", expand=True, pady=(4, 0))

        self.preview = ttk.Label(right, text="Preview appears here", anchor="center", width=56)
        self.preview.pack()
        self.caption = tk.StringVar()
        ttk.Label(right, textvariable=self.caption, wraplength=440, justify="left").pack(anchor="w", pady=4)
        ttk.Label(right, text="Green: candidate foreground   Red: label boundaries\n"
                              "Scores are predicted Dice, uncalibrated across datasets.\n"
                              "Compare candidates within one image only.", foreground="#555").pack(anchor="w")

    # ---------- helpers ----------
    def log(self, msg):
        self.log_box.insert("end", msg + "\n")
        self.log_box.see("end")

    def pick_dir(self, var):
        path = filedialog.askdirectory()
        if path:
            var.set(path)

    def pick_model(self):
        path = filedialog.askopenfilename(filetypes=[("Checkpoint", "*.pt"), ("All files", "*.*")])
        if path:
            self.weights.set(path)
            self.show_info()

    def show_info(self):
        try:
            self.info.set(model_info(self.weights.get()))
        except Exception as exc:
            self.info.set(f"Cannot read checkpoint: {type(exc).__name__}: {exc}")

    def pick_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", " ".join("*" + f for f in ds.IMAGE_FORMATS)),
                                                     ("All files", "*.*")])
        if path:
            self.image_path.set(path)

    def pick_masks(self):
        for p in filedialog.askopenfilenames(filetypes=[("Masks", " ".join("*" + f for f in ds.MASK_FORMATS)),
                                                        ("All files", "*.*")]):
            self.mask_paths.append(p)
            self.mask_list.insert("end", Path(p).name)

    def clear_masks(self):
        self.mask_paths = []
        self.mask_list.delete(0, "end")

    def model_path(self):
        path = Path(self.weights.get())
        if not path.is_file():
            raise ValueError("Choose a trained checkpoint (best.pt) first")
        return path

    def depth_value(self):
        text = self.depth.get().strip()
        if not text:
            return None
        value = int(text)
        if value < 2:
            raise ValueError("Volume slices must be at least 2, or blank for the full volume")
        return value

    def run(self, func, *args):
        if self.worker and self.worker.is_alive():
            return
        self.stop.clear()

        def body():
            try:
                self.events.put(("done", func(*args)))
            except Exception as exc:
                self.events.put(("error", f"{type(exc).__name__}: {exc}"))
        self.worker = threading.Thread(target=body, daemon=True)
        self.worker.start()

    # ---------- actions ----------
    def list_samples(self):
        import loader
        try:
            records = list(loader.samples(self.root_dir.get()))
        except Exception as exc:
            messagebox.showerror("Cannot list samples", f"{type(exc).__name__}: {exc}")
            return
        self.samples.delete(0, "end")
        for name, _, paths in records:
            self.samples.insert("end", f"{name}    ({len(paths)} candidates)")
        self.log(f"Found {len(records)} samples in {self.root_dir.get()}")
        if not records:
            messagebox.showwarning(
                "No samples found",
                "Choose the folder that CONTAINS the datasets, not a folder inside them.\n\n"
                "Volumes are found through a 'segmentations' folder next to an 'image' folder.\n"
                "SEM images are found through data.csv, which sits next to the extracted "
                "'cryo-FIB lamella segmentation' folder.\n\n"
                "Example: C:\\Users\\<you>\\Desktop\\Hackathon")

    def selected_names(self):
        return [self.samples.get(i).split()[0] for i in self.samples.curselection()]

    def score_selected(self):
        names = self.selected_names()
        if len(names) != 1:
            messagebox.showinfo("Select one sample", "Select one sample to view, or use the CSV buttons for several.")
            return
        try:
            weights, depth = self.model_path(), self.depth_value()
        except ValueError as exc:
            messagebox.showerror("Check settings", str(exc))
            return
        self.log(f"Scoring {names[0]}...")

        def job():
            import loader
            record = next(r for r in loader.samples(self.root_dir.get()) if r[0] == names[0])
            image, masks, meta = loader.load(record, depth)
            scores, details = predict(image, masks, weights)
            return ("one", meta["sample_id"], image, masks, meta["candidate_ids"], scores, details)
        self.run(job)

    def score_custom(self):
        try:
            weights = self.model_path()
            if not self.image_path.get():
                raise ValueError("Choose a raw image")
        except ValueError as exc:
            messagebox.showerror("Check settings", str(exc))
            return
        paths = list(self.mask_paths)

        def job():
            image, masks, ids = load_custom(self.image_path.get(), paths)
            scores, details = predict(image, masks, weights)
            return ("one", Path(self.image_path.get()).name, image, masks, ids, scores, details)
        self.run(job)

    def score_all(self, only_selected):
        names = self.selected_names() if only_selected else None
        if only_selected and not names:
            messagebox.showinfo("Nothing selected", "Select samples in the list first.")
            return
        try:
            weights, depth = self.model_path(), self.depth_value()
        except ValueError as exc:
            messagebox.showerror("Check settings", str(exc))
            return
        default = datetime.now().strftime("learned_predictions_%Y%m%d_%H%M%S.csv")
        out = filedialog.asksaveasfilename(defaultextension=".csv", initialfile=default,
                                           filetypes=[("CSV", "*.csv")])
        if not out:
            return
        self.stop_button.config(state="normal")
        self.run(lambda: ("batch", score_dataset(
            self.root_dir.get(), weights, out, depth, names,
            log=lambda m: self.events.put(("log", m)),
            progress=lambda d, t: self.events.put(("progress", (d, t))), stop=self.stop)))

    def show_result(self, sample_id, image, masks, ids, scores, details):
        self.current = (image, masks, ids)
        self.rows = rank_rows(sample_id, image, ids, scores, details)
        self.table.delete(*self.table.get_children())
        index = {cid: i for i, cid in enumerate(ids)}
        for row in self.rows:
            self.table.insert("", "end", iid=str(index[row["candidate_id"]]),
                              values=(row["rank"], row["candidate_id"], f"{row['score']:.6f}"))
        self.log(f"{sample_id}: {len(ids)} candidates scored on {details['device']}"
                 + (f", slices {details['slices']}" if details["slices"] else ""))
        first = self.table.get_children()[0]
        self.table.selection_set(first)

    def show_preview(self, _=None):
        if not self.current or not self.table.selection():
            return
        i = int(self.table.selection()[0])
        image, masks, ids = self.current
        picture, where = overlay(image, masks[i])
        from PIL import ImageTk
        self.photo = ImageTk.PhotoImage(picture)
        self.preview.config(image=self.photo, text="")
        row = next(r for r in self.rows if r["candidate_id"] == ids[i])
        self.caption.set(f"{ids[i]}   rank {row['rank']}   score {row['score']:.6f}   {where}")

    def save_ranking(self):
        if not self.current:
            messagebox.showinfo("No results", "Score a sample first.")
            return
        out = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if out:
            with open(out, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                writer.writeheader()
                writer.writerows(self.rows)
            self.log(f"Saved {out}")

    def evaluate_csv(self):
        pred = filedialog.askopenfilename(title="Frozen predictions CSV (from Score all / Selected -> CSV)",
                                          filetypes=[("CSV", "*.csv")])
        if not pred:
            return
        answers = filedialog.askopenfilename(title="Answers CSV (columns sample_id, candidate_id, dice)",
                                             filetypes=[("CSV", "*.csv")])
        if not answers:
            return
        data = self.root_dir.get() or None
        if __package__:
            from .evaluate import evaluate, format_summary, write_rows
        else:
            from evaluate import evaluate, format_summary, write_rows

        def job():
            rows, summary = evaluate(pred, answers, data, log=lambda m: self.events.put(("log", m)))
            out = str(Path(pred).with_name(Path(pred).stem + "_evaluation.csv"))
            write_rows(rows, out)
            return ("eval", format_summary(summary), out)
        self.log("Evaluating" + (f" (consensus baseline from {data})" if data else "") + "...")
        self.run(job)

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "log":
                    self.log(value)
                elif kind == "progress":
                    self.bar.config(maximum=value[1], value=value[0])
                elif kind == "error":
                    self.stop_button.config(state="disabled")
                    self.log("ERROR " + value)
                    messagebox.showerror("Failed", value)
                elif kind == "done":
                    self.stop_button.config(state="disabled")
                    if value[0] == "one":
                        self.show_result(*value[1:])
                    elif value[0] == "eval":
                        self.log(value[1] + f"\nPer-sample results: {value[2]}")
                        messagebox.showinfo("Evaluation", value[1] + f"\n\nSaved {value[2]}")
                    else:
                        r = value[1]
                        self.log(f"Done: {r['scored']}/{r['total']} scored, {r['failed']} failed. {r['csv']}")
                        messagebox.showinfo("Finished", f"{r['scored']} of {r['total']} samples scored.\n{r['csv']}")
        except queue.Empty:
            pass
        self.root.after(100, self.poll)


def run():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    run()
