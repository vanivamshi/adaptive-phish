import argparse


def main():
    ap = argparse.ArgumentParser(prog="aph")
    ap.add_argument("step", choices=["labels", "graph", "features", "drift", "attack", "scale", "report"])
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    if args.step == "labels":
        from . import labels
        labels.run(refresh=args.refresh)
    elif args.step == "graph":
        import pandas as pd
        from . import graph
        from .config import DATA
        lab = pd.read_parquet(DATA / "labels.parquet")
        graph.build(lab).to_parquet(DATA / "graph_features.parquet")
    elif args.step == "features":
        from . import features
        features.build()
    elif args.step == "drift":
        from . import drift
        drift.run()
    elif args.step == "attack":
        from . import attack
        attack.run()
    elif args.step == "scale":
        from . import scale
        scale.run()
    elif args.step == "report":
        from . import report
        report.run()


if __name__ == "__main__":
    main()
