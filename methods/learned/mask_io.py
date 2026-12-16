from pathlib import Path
import pickle

import numpy as np
import tifffile

FORMATS = (".tif", ".tiff", ".png", ".bmp", ".npy", ".npz", ".nii", ".nii.gz",
           ".nrrd", ".h5", ".hdf5", ".mat")


class ArrayReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name in ("_reconstruct", "scalar"):
            from numpy.core import multiarray
            return getattr(multiarray, name)
        if module == "numpy" and name in ("dtype", "ndarray"):
            return getattr(np, name)
        raise ValueError("Unsupported object type " + module + "." + name)


def cellpose(path):
    with path.open("rb") as f:
        fmt = np.lib.format
        version = fmt.read_magic(f)
        header = {(1, 0): fmt.read_array_header_1_0, (2, 0): fmt.read_array_header_2_0}
        shape, _, dtype = header[version](f)
        if shape != () or not dtype.hasobject:
            raise ValueError("Unrecognized Cellpose file")
        data = ArrayReader(f).load().item()
        return data["masks"]


def select(keys, choose):
    keys = list(keys)
    if not keys:
        raise ValueError("No usable arrays found")
    if len(keys) == 1:
        return keys[0]
    if choose:
        return keys[choose("Choose the label array", keys)]
    raise ValueError("Multiple arrays. Use the GUI to choose among " + str(keys))


def read_array(path, choose=None):
    path = Path(path)
    ext = path.suffix.lower()
    axes = None
    if ext == ".npy":
        try:
            a = np.load(path, allow_pickle=False)
        except ValueError:
            if not path.name.lower().endswith("_seg.npy"):
                raise
            a = cellpose(path)
    elif ext == ".npz":
        with np.load(path, allow_pickle=False) as f:
            a = f[select(f.files, choose)]
    elif ext in (".png", ".bmp"):
        from PIL import Image
        with Image.open(path) as im:
            a = np.asarray(im)
            if a.ndim == 3:
                axes = "YXC"
    elif ext in (".tif", ".tiff"):
        with tifffile.TiffFile(path) as f:
            idx = select(range(len(f.series)), choose)
            series = f.series[idx]
            axes = series.axes.replace("S", "C")
            a = series.asarray()
    elif ext == ".nii" or path.name.lower().endswith(".nii.gz"):
        import nibabel as nib
        a = np.asanyarray(nib.load(path).dataobj)
        if a.ndim == 4:
            axes = "TZYX"
        a = a.T
    elif ext == ".nrrd":
        import nrrd
        a, meta = nrrd.read(str(path), index_order="C")
        if "kinds" in meta:
            axes = "".join("C" if k in ("list","vector","RGB-color","RGBA-color") else "D"
                           for k in reversed(meta["kinds"]))
    elif ext in (".h5", ".hdf5", ".mat"):
        import h5py
        if h5py.is_hdf5(path):
            with h5py.File(path, "r") as f:
                keys = []
                def collect(name, obj):
                    if isinstance(obj, h5py.Dataset) and obj.ndim >= 2 and obj.dtype.kind in "biuf":
                        keys.append(name)
                f.visititems(collect)
                dataset = f[select(keys, choose)]
                if dataset.external or dataset.is_virtual:
                    raise ValueError("External or virtual datasets are unsupported")
                a = dataset[()]
                if ext == ".mat":
                    a = a.T
        else:
            from scipy.io import whosmat, loadmat
            key = select([n for n, shape, _ in whosmat(path) if len(shape) >= 2], choose)
            a = loadmat(path, variable_names=[key])[key]
    else:
        raise ValueError("Unsupported format")
    if axes:
        for dim in reversed(range(len(axes))):
            if axes[dim] in "CT":
                size = a.shape[dim]
                index = 0 if size == 1 else select(range(size), choose)
                a = a.take(index, axis=dim)
    elif a.ndim >= 3 and choose:
        while a.ndim >= 3:
            options = (["3D label volume (ZYX)"] if a.ndim == 3 else []) + [
                f"Select channel or frame along axis {i+1}" for i in range(a.ndim)]
            dim = choose(f"Array shape {a.shape}", options) - int(a.ndim == 3)
            if dim < 0:
                break
            a = a.take(select(range(a.shape[dim]), choose), axis=dim)
    if a.dtype.kind == "f":
        if not np.isfinite(a).all() or a.min() < 0 or a.max() > 2147483647 or not np.equal(a, np.floor(a)).all():
            raise ValueError("Select integer labels. Convert probability maps to a discrete mask first.")
        a = a.astype(np.int32)
    if a.dtype.kind in "ui" and a.dtype.itemsize > 4 and a.min() >= 0 and a.max() <= 2147483647:
        a = a.astype(np.int32)
    return a
