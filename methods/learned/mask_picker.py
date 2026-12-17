from datetime import datetime
from pathlib import Path
import os
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
import numpy as np
from PIL import Image, ImageTk
if __package__:
    from .perturbation import FORMATS, OPS, read_mask
else:
    from perturbation import FORMATS, OPS, read_mask
if __package__:
    from .random_masks import create, MODES
else:
    from random_masks import create, MODES
from tkinter import ttk


def open_folder(path):
    """Show a folder in the system file browser. Failure is ignored because the path was already displayed."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except OSError:
        pass


def choose(title, keys):
    labels = "\n".join(f"{i}: {k}" for i, k in enumerate(keys[:15]))
    index = simpledialog.askinteger(title, f"{title}\n{labels}\nEnter an index from 0 to {len(keys)-1}",
                                    minvalue=0, maxvalue=len(keys)-1)
    if index is None:
        raise InterruptedError
    return index


def confirm(root, path, mask):
    win = tk.Toplevel(root)
    win.title("Confirm label map")
    plane = mask if mask.ndim == 2 else mask[len(mask)//2]
    colors = np.array([73, 151, 211], dtype=np.uint64)
    picture = Image.fromarray((plane.astype(np.uint64)[..., None]*colors % 251).astype(np.uint8))
    picture.thumbnail((520, 420), Image.Resampling.NEAREST)
    photo = ImageTk.PhotoImage(picture)
    tk.Label(win, text=f"{path.name}\nShape {mask.shape}   Label range {mask.min()}–{mask.max()}\nBackground = 0. For volumes, only the middle slice is shown.").pack()
    tk.Label(win, image=photo).pack()
    tk.Label(win, text="Check the labels. Skip raw images, overlays and probability maps.").pack()
    action = tk.StringVar(value="stop")
    for title, code in [("Generate masks", "go"), ("Skip file", "skip"), ("Stop", "stop")]:
        tk.Button(win, text=title, command=lambda c=code: (action.set(c), win.destroy())).pack(side="left",padx=10,pady=12)
    root.wait_window(win)
    return action.get()


def settings(root):
    win = tk.Toplevel(root)
    win.title("Mask perturbation settings")
    box = ttk.Frame(win, padding=16)
    box.pack()
    fields = []
    for i,(label,value) in enumerate([("Variants per mask","10"),("Minimum strength (steps or %)","1"),("Maximum strength (steps or %)","12"),("Maximum components to remove","3"),("Random seed (blank for a new seed)","")]):
        ttk.Label(box,text=label).grid(row=i,column=0,sticky="w",pady=4)
        entry=ttk.Entry(box,width=22)
        entry.insert(0,value)
        entry.grid(row=i,column=1)
        fields.append(entry)
    ttk.Label(box,text="Target Macro Dice").grid(row=5,column=0,sticky="w")
    mode=ttk.Combobox(box,values=MODES,state="readonly",width=29)
    mode.current(0)
    mode.grid(row=5,column=1)
    flags=[]
    for i,t in enumerate(["Dilation","Erosion","Translation","Boundary jitter","Object removal","Allow two global operations"]):
        v=tk.BooleanVar(value=True)
        ttk.Checkbutton(box,text=t,variable=v).grid(row=6+i//2,column=i%2,sticky="w",pady=3)
        flags.append(v)
    local=tk.BooleanVar(value=False)
    ttk.Checkbutton(box,text="Local mix: apply different errors to separate objects",variable=local).grid(row=9,column=0,columnspan=2,sticky="w")
    adaptive = tk.BooleanVar(value=False)
    intra = tk.BooleanVar(value=False)
    holes = tk.BooleanVar(value=True)
    cuts = tk.BooleanVar(value=True)
    ttk.Checkbutton(box,text="Adaptive strength (% of estimated thickness, 1 to 50)",variable=adaptive).grid(row=10,column=0,columnspan=2,sticky="w")
    ttk.Checkbutton(box,text="Within-object mix: separate sites on one component",variable=intra).grid(row=11,column=0,columnspan=2,sticky="w")
    ttk.Checkbutton(box,text="Allow internal holes",variable=holes).grid(row=12,column=0,sticky="w")
    ttk.Checkbutton(box,text="Allow branch cuts",variable=cuts).grid(row=12,column=1,sticky="w")
    ttk.Label(box,text="Within-object mix takes priority over Local mix. Holes and cuts apply within objects only.\nAdaptive or local modes override global pairing. Removal within an object removes a patch.\nUp to 12 attempts per variant. Empty, duplicate and unchanged results are skipped.").grid(row=13,column=0,columnspan=2,pady=6)
    config={}
    def accept():
        try:
            count,lo,hi,drop=[int(e.get()) for e in fields[:4]]
            value=fields[4].get().strip()
            seed=int(value) if value else None
            ops=[op for op,v in zip(OPS,flags) if v.get()]
            if not (1<=count<=10000 and 1<=lo<=hi<=512 and 1<=drop<=512 and (ops or (intra.get() and holes.get() and cuts.get())) and (seed is None or seed>=0)):
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid settings","Choose 1–10,000 variants, values of 1–512 for strength and removal, a nonnegative seed or blank, and at least one operation.",parent=win)
            return
        if adaptive.get() and hi > 50:
            messagebox.showerror("Invalid range","Set strengths between 1 and 50 percent.",parent=win)
            return
        config.update(adaptive=adaptive.get(),intra=intra.get(),holes=holes.get(),cuts=cuts.get(),count=count,low=lo,high=hi,max_drop=drop,seed=seed,ops=ops,mix=flags[-1].get(),mode=mode.current(),local=local.get())
        win.destroy()
    ttk.Button(box,text="Next: preview labels",command=accept).grid(row=14,column=0,columnspan=2,pady=4)
    root.wait_window(win)
    return config


def select_input_source(root):
    """Return folder/files, or None when cancelled."""
    selection = None
    window = tk.Toplevel(root)
    window.title("Mask perturbation")
    window.resizable(False, False)

    def finish(value=None):
        nonlocal selection
        selection = value
        window.destroy()

    panel = ttk.Frame(window, padding=20)
    panel.pack(fill="both", expand=True)
    ttk.Label(
        panel,
        text="Choose 2D or 3D segmentation masks from any software.\n"
             "Use binary or integer label maps (background = 0).",
        wraplength=440,
        justify="left",
    ).pack(anchor="w", pady=(0, 16))
    buttons = ttk.Frame(panel)
    buttons.pack(fill="x")
    folder_button = ttk.Button(
        buttons, text="Select folder", command=lambda: finish("folder")
    )
    folder_button.pack(side="left", padx=(0, 8))
    ttk.Button(
        buttons, text="Select files", command=lambda: finish("files")
    ).pack(side="left", padx=(0, 8))
    ttk.Button(buttons, text="Cancel", command=finish).pack(side="left")
    window.protocol("WM_DELETE_WINDOW", finish)
    window.bind("<Escape>", lambda event: finish())
    window.wait_visibility()
    window.grab_set()
    folder_button.focus_set()
    root.wait_window(window)
    return selection


def run():
    root = tk.Tk()
    root.withdraw()
    source = select_input_source(root)
    if source is None:
        root.destroy()
        return
    folder = source == "folder"
    if folder:
        directory = filedialog.askdirectory()
        if not directory:
            return
        paths = sorted(p for p in Path(directory).iterdir() if p.is_file() and p.name.lower().endswith(FORMATS))
    else:
        paths = list(map(Path, filedialog.askopenfilenames(title="Select one or more masks", filetypes=[
            ("Mask", " ".join("*"+f for f in FORMATS)), ("All files", "*.*")])))
    if not paths:
        messagebox.showinfo("No files selected","No supported files found.")
        return
    parent = filedialog.askdirectory(title="Choose output folder")
    if not parent:
        return
    dest = Path(parent) / datetime.now().strftime("perturbed_%Y%m%d_%H%M%S_%f")
    config = settings(root)
    if not config:
        return
    done = 0
    summaries = []
    for path in paths:
        try:
            mask = read_mask(path, choose)
            action = confirm(root, path, mask)
            if action == "stop":
                break
            if action == "skip":
                continue
            target = dest if len(paths)==1 else dest / path.name
            status=tk.Toplevel(root)
            status.title("Generating masks")
            status.protocol("WM_DELETE_WINDOW",lambda: None)
            info=ttk.Label(status,padding=22)
            info.pack()
            def progress(i,n,attempt):
                info.config(text=f"{path.name}    Variant {i}/{n}    Trial {attempt}")
                root.update()
            try:
                saved,hits,seed=create(mask,path.name,target,progress=progress,**config)
            finally:
                status.destroy()
            summaries.append(f"{path.name}  Saved {saved}/{config['count']}  In range {hits}  Seed {seed}")
            done += 1
            del mask
        except InterruptedError:
            continue
        except Exception as exc:
            messagebox.showerror("File incomplete", f"{path.name}\n{exc}\nCheck the input format. Partial output may remain.")
    if done:
        messagebox.showinfo("Finished", "\n".join(summaries[:10])+f"\nProcessed {done} file(s). See diff for color maps and scores.csv for measurements.\n{dest}")
        open_folder(dest)
    root.destroy()


if __name__ == "__main__":
    run()

