"""Offline HTML report of MaskQC results (one card per sample). numpy and the standard library only.

Each card shows the raw image, every candidate overlaid on it, a map of where the candidates disagree,
the scores and ranks of every method, the recommended candidate (pipeline.combine) and the review flag
with its reasons. Volumes are shown by their middle slice. Images are embedded, so the file stands alone.
"""
import base64
import html
import struct
import zlib
from datetime import datetime

import numpy as np

# Okabe-Ito colours (distinguishable with colour-vision deficiency) for label IDs 1, 2, ...
PALETTE = np.array([(230, 159, 0), (86, 180, 233), (0, 158, 115), (240, 228, 66),
                    (0, 114, 178), (213, 94, 0), (204, 121, 167)], np.float32)
THUMB = 240
SHOWN = 4  # candidate thumbnails per card when there are more: the top 3 and the last of the recommended ranking


def png_uri(rgb):
    """data: URI of an 8-bit RGB (H, W, 3) or grey (H, W) array."""
    a = np.ascontiguousarray(np.asarray(rgb, np.uint8))
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    h, w, _ = a.shape
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def plane(array):
    """2D view: the array itself, or the middle slice of a volume."""
    a = np.asarray(array)
    return a[len(a) // 2] if a.ndim == 3 else a


def shrink(a, size=THUMB):
    step = max(1, int(np.ceil(max(a.shape) / size)))
    return a[::step, ::step]


def grey(image):
    g = shrink(plane(image)).astype(np.float32)
    lo, hi = np.percentile(g, [1, 99]) if g.size else (0, 1)
    return (np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def overlay(image, mask):
    g = grey(image).astype(np.float32)[..., None].repeat(3, axis=2)
    m = shrink(plane(mask))
    colour = np.zeros_like(g)
    on = m > 0
    colour[on] = PALETTE[(m[on] - 1) % len(PALETTE)]
    return np.where(on[..., None], 0.55 * g + 0.45 * colour, g).astype(np.uint8)


def disagreement(masks):
    """Fraction of candidates that differ from the per-pixel majority label (0 = all agree)."""
    stack = np.stack([shrink(plane(m)) for m in masks])
    flat = stack.reshape(len(masks), -1)
    mode = np.array([np.bincount(col).argmax() for col in flat.T]) if flat.size else np.zeros(0, int)
    frac = (flat != mode).mean(0).reshape(stack.shape[1:])
    peak = frac.max() or 1.0
    t = (frac / peak)[..., None]  # light grey -> dark orange where candidates disagree most
    return ((1 - t) * np.array([235, 235, 235]) + t * np.array([213, 94, 0])).astype(np.uint8)


def card(image, masks, metadata, results, recommendation):
    """HTML for one sample. Only thumbnails are kept, so large inputs can be freed afterwards."""
    e = html.escape
    ids = list(metadata["candidate_ids"])
    rec = recommendation or {}
    flag = rec.get("review")
    head = (f'<span class="flag">&#9888; Review suggested</span>' if flag
            else '<span class="ok">&#10003; No review flag</span>')
    order = [c for c in rec.get("ranking") or [] if c in ids] or ids
    shown = order if len(order) <= SHOWN else order[:SHOWN - 1] + order[-1:]
    tiles = [("Image", png_uri(grey(image)))]
    for c in shown:
        k = order.index(c) + 1
        label = f"{c} (#{k}{', recommended' if c == rec.get('top') else ''})" if rec.get("ranking") else c
        tiles.append((label, png_uri(overlay(image, masks[ids.index(c)]))))
    tiles.append(("Where candidates disagree", png_uri(disagreement(masks))))
    hidden = len(ids) - len(shown)
    figs = "".join(f'<figure><img src="{u}" alt="{e(t)}"><figcaption>{e(t)}</figcaption></figure>' for t, u in tiles)
    methods = [n for n in results]
    rows = []
    for c in order:
        i = ids.index(c)
        cells = []
        for n in methods:
            r = results[n]
            if r.get("available") and r.get("scores") is not None:
                rank = r["ranking"].index(c) + 1 if c in r.get("ranking", []) else "-"
                cells.append(f'<td>{float(r["scores"][i]):.4f} <span class="rank">#{rank}</span></td>')
            else:
                cells.append('<td class="na">n/a</td>')
        cls = ' class="top"' if c == rec.get("top") else ""
        rows.append(f"<tr{cls}><th>{e(c)}</th>{''.join(cells)}</tr>")
    status = []
    for n in methods:
        r = results[n]
        if r.get("error"):
            status.append(f"{n}: error ({e(r['error'][:120])})")
        elif not r.get("available"):
            status.append(f"{n}: unavailable ({e(str(r.get('details', {}).get('reason', ''))[:120])})")
        elif r.get("details", {}).get("fallback"):
            status.append(f"{n}: {e(r['details']['fallback'])} fallback (outside training domain)")
    reasons = "".join(f"<li>{e(x)}</li>" for x in rec.get("reasons", []))
    conf = rec.get("confidence")
    summary = (f"Recommended: <b>{e(str(rec.get('top')))}</b> by <b>{e(str(rec.get('primary')))}</b>"
               + (f", ranking confidence <b>{e(conf)}</b>" if conf else "")
               + ('. <span class="note">Confidence says how clearly the first candidate beats the second, '
                  'not whether it is good.</span>' if conf else ""))
    sid = str(metadata.get("sample_id"))
    attrs = (f'id="s-{e(sid)}" data-id="{e(sid)}" data-top="{e(str(rec.get("top")))}" '
             f'data-primary="{e(str(rec.get("primary")))}" data-conf="{e(str(conf or ""))}" '
             f'data-n="{len(ids)}" data-review="{int(bool(flag))}"')
    return (f'<section class="card" {attrs}><h2>{e(sid)} '
            f'<small>{len(ids)} candidates, {"3D (middle slice shown)" if np.ndim(image) == 3 else "2D"}</small> {head}</h2>'
            f'<div class="tiles">{figs}</div>'
            + (f'<p class="note">{hidden} more candidates are listed in the table only.</p>' if hidden > 0 else "")
            + f'<p>{summary}</p>'
            + (f'<ul class="reasons">{reasons}</ul>' if reasons else "")
            + "".join(f'<p class="note">Note: {e(x)} (not a review reason when the recommending method '
                      f'has a calibrated confidence).</p>' for x in rec.get("notes", []))
            + f'<table><tr><th>Candidate</th>{"".join(f"<th>{e(n)}</th>" for n in methods)}</tr>{"".join(rows)}</table>'
            + (f'<p class="note">{"; ".join(status)}</p>' if status else "") + "</section>")


def page(cards, title="MaskQC report"):
    import re
    n, flagged = len(cards), sum('data-review="1"' in c for c in cards)
    rows = []
    for c in cards:
        a = dict(re.findall(r'data-(id|top|primary|conf|n|review)="([^"]*)"', c.split(">", 1)[0]))
        rows.append(f'<tr><td><a href="#s-{a.get("id", "")}">{a.get("id", "")}</a></td><td>{a.get("n", "")}</td>'
                    f'<td>{a.get("top", "")}</td><td>{a.get("primary", "")}</td><td>{a.get("conf", "") or "-"}</td>'
                    f'<td>{"&#9888; review" if a.get("review") == "1" else "&#10003;"}</td></tr>')
    overview = ("<table><tr><th>Sample</th><th>Candidates</th><th>Recommended</th><th>By</th>"
                "<th>Confidence</th><th>Flag</th></tr>" + "".join(rows) + "</table>")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title><style>
body{{font:14px/1.5 "Segoe UI",Arial,sans-serif;margin:24px;background:#f7f7f8;color:#1f2328}}
h1{{font-size:20px;margin:0}} .card{{background:#fff;border:1px solid #d0d7de;border-radius:8px;padding:14px 16px;margin:14px 0}}
h2{{font-size:16px;margin:0 0 8px}} h2 small{{color:#656d76;font-weight:normal;margin:0 8px}}
.tiles{{display:flex;flex-wrap:wrap;gap:8px}} figure{{margin:0}} figure img{{display:block;max-width:240px;border-radius:4px}}
figcaption{{font-size:12px;color:#656d76;max-width:240px}} table{{border-collapse:collapse;margin-top:6px}}
td,th{{padding:3px 10px;border-bottom:1px solid #eaeef2;text-align:left}} tr.top th{{color:#0b5cad}}
.rank{{color:#656d76;font-size:12px}} .na{{color:#8c959f}} .flag{{color:#9a6700;font-size:13px}} .ok{{color:#1a7f37;font-size:13px}}
.note{{color:#656d76;font-size:12px}} .reasons{{margin:4px 0;color:#9a6700}}
</style></head><body><h1>{html.escape(title)}</h1>
<p class="note">Generated {datetime.now():%Y-%m-%d %H:%M}. {n} sample{"s" if n != 1 else ""}, {flagged} with a review flag. Scores are
method-specific and compared within one sample only. The recommendation follows a fixed rule (pipeline.combine):
the first available method in priority order that scored the sample with its own model; no averaging across methods.</p>
<div class="card">{overview}</div>
{"".join(cards)}</body></html>"""
