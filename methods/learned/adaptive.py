"""Scale perturbations by component thickness and edit isolated boundary sites."""
import numpy as np
from scipy import ndimage as ndi

if __package__:
    from .perturbation import perturb
else:
    from perturbation import perturb


def depth_map(binary):
    # Chessboard distance matches the full-neighborhood erosion kernel.
    interior = (slice(1, -1),) * binary.ndim
    return ndi.distance_transform_cdt(np.pad(binary, 1), metric="chessboard")[interior]


def scaled_steps(depth, strength):
    # A setting of 12 means 12 percent of estimated local diameter.
    return max(1, min(int(depth), round(2 * int(depth) * strength / 100)))


def adaptive_object(binary, op, strength, seed):
    depth = depth_map(binary)
    peak = int(depth.max())
    radius = scaled_steps(peak, strength)
    if op == "erode":
        # Preserve the local centerline even where a branch is a single pixel wide.
        nearby = ndi.maximum_filter(depth, size=2*radius+1)
        ridge = depth == ndi.maximum_filter(depth, size=3)
        limit = np.maximum(1, np.rint(nearby * (2 * strength / 100)))
        after = (depth > np.minimum(radius, limit)) | ((depth > 0) & ridge)
    else:
        after = perturb(binary, op, radius, seed)
    return after, radius


def window(center, radius, shape):
    return tuple(slice(max(0, x-radius), min(n, x+radius+1))
                 for x, n in zip(center, shape))


def patch_edit(before, op, radius, seed, zone):
    if op in ("hole", "cut", "drop"):
        return before & ~zone
    edited = perturb(before, op, radius, seed)
    return np.where(zone, edited, before)


def within_object(mask, items, ops, low, high, seed, adaptive):
    rng = np.random.default_rng(seed)
    result = mask.copy()
    # Select a component with enough room for at least two disjoint edits.
    eligible = [i for i, (_, _, part) in enumerate(items) if part.size >= 9]
    if not eligible:
        return result, []
    index = int(rng.choice(eligible))
    label, region, part = items[index]
    margin = max(4, high if not adaptive else scaled_steps((min(part.shape)+1)//2, high))
    outer = tuple(slice(max(0, s.start-margin), min(n, s.stop+margin))
                  for s, n in zip(region, mask.shape))
    original = np.zeros(mask[outer].shape, dtype=bool)
    original[tuple(slice(s.start-b.start, s.stop-b.start)
                   for s, b in zip(region, outer))] = part
    depth = depth_map(original)
    current = original.copy()
    records = []
    occupied = []
    boundary = np.flatnonzero(depth == 1)
    # Give connectivity and enclosed-hole checks priority over surface edits.
    order = [op for op in ("cut", "hole") if op in ops]
    order.extend(rng.permutation([op for op in ops if op not in order]).tolist())
    for op in order:
        candidates = np.flatnonzero(depth >= 3) if op == "hole" else boundary
        if op == "cut":
            # Probe narrow medial sites first, including the middle of a 3D branch.
            ridge = (depth > 0) & (depth == ndi.maximum_filter(depth, size=3))
            candidates = np.flatnonzero(ridge & (depth <= 6))
        if not len(candidates):
            continue
        trials = 40 if op == "cut" else 16
        old_count = ndi.label(current)[1] if op == "cut" else 0
        for flat in rng.choice(candidates, min(trials, len(candidates)), replace=False):
            center = tuple(int(x) for x in np.unravel_index(flat, depth.shape))
            strength = int(rng.integers(low, high+1))
            probe = window(center, max(3, min(32, max(part.shape)//8)), depth.shape)
            thickness = int(depth[probe].max())
            radius = scaled_steps(thickness, strength) if adaptive else strength
            if op == "hole":
                radius = min(radius, int(depth[center])-2)
            if op == "cut":
                radius = max(radius, int(np.ceil(np.sqrt(mask.ndim-1)*depth[center])))
            extent = radius if op in ("cut","hole","drop") else max(2, 2*radius)
            if any(sum((a-b)**2 for a,b in zip(center, point)) <= (extent+size+1)**2
                   for point, size in occupied):
                continue
            box = window(center, extent+radius+1, depth.shape)
            grid = np.ogrid[tuple(slice(s.start-x, s.stop-x) for s,x in zip(box,center))]
            zone = sum(axis**2 for axis in grid) <= extent**2
            sub = int(rng.integers(2**32))
            before = original[box]
            after = patch_edit(before, op, radius, sub, zone)
            after &= before | (mask[outer][box] == 0)
            delta = before != after
            changed = int(delta.sum())
            if not changed:
                continue
            if op == "erode" and adaptive and not (after & zone).any():
                continue
            current[box][delta] = after[delta]
            if op == "cut" and ndi.label(current)[1] <= old_count:
                current[box][delta] = before[delta]
                continue
            occupied.append((center, extent))
            records.append(dict(op=op, radius=radius, seed=sub, label=label,
                                component=index, strength=strength, changed=changed,
                                center=[x+s.start for x,s in zip(center,outer)],
                                extent=extent, depth=thickness))
            break
    result[outer][original & ~current] = 0
    result[outer][current & ~original] = label
    return result, records

