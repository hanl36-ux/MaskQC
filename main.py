import argparse
import json
from loader import samples, load, demo
from pipeline import METHODS, run_pipeline


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root")
    p.add_argument("--sample")
    p.add_argument("--depth", type=int)
    p.add_argument("--list", action="store_true")
    p.add_argument("--method", choices=METHODS)
    p.add_argument("--volume", action="store_true")
    args = p.parse_args()
    if args.root:
        records = samples(args.root)
        if args.list:
            for name, _, paths in records:
                print(name, len(paths))
            return
        sample = next((s for s in records if s[0] == args.sample), None)
        if not sample:
            p.error("Unknown sample. Check --root and --list")
        data = load(sample, args.depth)
    else:
        if args.sample or args.list or args.depth:
            p.error("Specify --root")
        data = demo(args.volume)
    results = run_pipeline(*data, methods=[args.method] if args.method else METHODS)
    for result in results.values():
        result.pop("heatmaps")
        if result["available"]:
            result["scores"] = list(map(float, result["scores"]))
    print(json.dumps(dict(metadata=data[2], shape=data[0].shape, results=results),
                     indent=2, default=str, allow_nan=False))
    return int(any("error" in r for r in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
