"""Apply separate errors to different connected components."""
import numpy as np
from scipy import ndimage as ndi
if __package__:
    from .perturbation import perturb
    from .adaptive import adaptive_object, scaled_steps
else:
    from perturbation import perturb
    from adaptive import adaptive_object, scaled_steps


def components(mask):
    ids = np.unique(mask)
    ids = ids[ids != 0]
    if len(ids) > 100000:
        raise ValueError("Too many labels. Select a discrete segmentation mask.")
    # Dense relabelling prevents allocation proportional to the largest label ID.
    dense = np.searchsorted(ids, mask).astype(np.int32) + 1
    dense[mask == 0] = 0
    boxes = ndi.find_objects(dense)
    del dense
    items = []
    for label, box in zip(ids, boxes):
        parts, n = ndi.label(mask[box] == label)
        for index, inner in enumerate(ndi.find_objects(parts), 1):
            region = tuple(slice(b.start+i.start,b.start+i.stop) for b,i in zip(box,inner))
            local = parts[inner] == index
            items.append((int(label), region, local))
    return items


def apply_local(mask, items, ops, low, high, seed, adaptive=False, all_objects=False):
    rng = np.random.default_rng(seed)
    result = mask.copy()
    changes = []
    choices = rng.permutation(len(items)).tolist()
    order = [str(rng.choice(ops))] * len(items) if all_objects else rng.permutation(ops).tolist()
    for op in order:
        pool = [choices.pop()] if all_objects else choices
        for pos, index in enumerate(pool):
            label, region, local = items[index]
            radius = 1 if op == "drop" else int(rng.integers(low,high+1))
            strength = radius
            if adaptive and op != "drop":
                radius = scaled_steps((min(local.shape)+1)//2, strength)
            sub = int(rng.integers(2**32))
            box = tuple(slice(max(0,s.start-radius), min(n,s.stop+radius))
                        for s,n in zip(region,mask.shape))
            before = np.zeros(result[box].shape, bool)
            before[tuple(slice(s.start-b.start,s.stop-b.start) for s,b in zip(region,box))] = local
            if adaptive and op != "drop":
                after, radius = adaptive_object(before,op,strength,sub)
            else:
                after = perturb(before,op,radius,sub)
            # Reserve original foreground and all pixels already changed by other objects.
            after &= before | ((mask[box] == 0) & (result[box] == 0))
            if op != "drop" and not after.any():
                continue
            changed = int(np.count_nonzero(before != after))
            if not changed:
                continue
            patch = result[box]
            patch[before] = 0
            patch[after] = label
            changes.append(dict(op=op, radius=radius, seed=sub, label=label,
                                component=index, strength=strength, box=[[s.start,s.stop] for s in box],
                                changed=changed))
            if not all_objects:
                choices.pop(pos)
            break
    return result, changes

