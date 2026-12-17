import argparse
import csv
import json
from loader import samples, load, demo
from pipeline import METHODS, combine, run_pipeline


def summarize(results):
    """JSON-safe copy of the method results (heatmaps dropped, scores as floats)."""
    out = {}
    for name, result in results.items():
        r = {k: v for k, v in result.items() if k != "heatmaps"}
        if r["available"]:
            r["scores"] = list(map(float, r["scores"]))
        out[name] = r
    return out


def csv_rows(meta, results, rec):
    """One row per candidate and method: score, rank, and the recommendation for the sample."""
    rows = []
    for name, r in results.items():
        ok = bool(r["available"] and r.get("ranking"))
        for i, cid in enumerate(meta["candidate_ids"]):
            rows.append(dict(sample_id=meta["sample_id"], method=name, candidate_id=cid,
                             score=f"{float(r['scores'][i]):.6f}" if ok else "",
                             rank=r["ranking"].index(cid) + 1 if ok else "",
                             status="ok" if ok else ("error" if r.get("error") else "unavailable"),
                             recommended=int(cid == rec["top"]), primary=rec["primary"] or "",
                             review=int(rec["review"]), reasons=" | ".join(rec["reasons"])))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root")
    p.add_argument("--sample")
    p.add_argument("--depth", type=int)
    p.add_argument("--list", action="store_true")
    p.add_argument("--method", choices=METHODS)
    p.add_argument("--volume", action="store_true")
    p.add_argument("--all", action="store_true", help="score every sample under --root")
    p.add_argument("--csv", help="write scores, ranks and recommendations to this CSV file")
    p.add_argument("--report", help="write an offline HTML report to this file")
    args = p.parse_args()
    methods = [args.method] if args.method else METHODS
    if args.root:
        records = samples(args.root)
        if args.list:
            for name, _, paths in records:
                print(name, len(paths))
            return
        if args.all:
            chosen = list(records)
            if not chosen:
                p.error("No samples under --root")
        else:
            sample = next((s for s in records if s[0] == args.sample), None)
            if not sample:
                p.error("Unknown sample. Check --root and --list")
            chosen = [sample]
        jobs = [lambda s=s: load(s, args.depth) for s in chosen]
    else:
        if args.sample or args.list or args.depth or args.all:
            p.error("Specify --root")
        jobs = [lambda: demo(args.volume)]
    rows, cards, failed, single = [], [], False, None
    for get in jobs:
        image, masks, meta = get()
        results = run_pipeline(image, masks, meta, methods=methods)
        rec = combine(results)
        failed |= any("error" in r for r in results.values())
        if args.csv:
            rows += csv_rows(meta, results, rec)
        if args.report:
            from report import card
            cards.append(card(image, masks, meta, results, rec))
        if args.all:
            note = f" [review: {'; '.join(rec['reasons'])}]" if rec["review"] else ""
            print(f"{meta['sample_id']}: recommended {rec['top']} by {rec['primary']}{note}", flush=True)
        else:
            single = dict(metadata=meta, shape=image.shape, results=summarize(results), recommendation=rec)
        del image, masks
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["sample_id"])
            w.writeheader()
            w.writerows(rows)
    if args.report:
        from report import page
        with open(args.report, "w", encoding="utf-8") as f:
            f.write(page(cards))
    if single is not None:
        print(json.dumps(single, indent=2, default=str, allow_nan=False))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
