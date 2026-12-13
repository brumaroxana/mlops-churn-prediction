"""Quality gate: decide whether a newly trained model may replace the one in production.

The new model is promoted only if
  1. its ROC-AUC on the test set is at least --min-auc, and
  2. it is better than the model the production API is serving right now (asked via GET /model).
If the production API cannot be reached (first deployment), rule 2 is skipped.
--force promotes anyway (manual override from the workflow).

Writes promote=true|false and reason=... to $GITHUB_OUTPUT and a table to the job summary.
"""
import argparse
import json
import os
import urllib.request


def production_auc(url: str, host: str):
    try:
        # Ask the ingress on localhost with the Host header (Python does not resolve *.localhost)
        request = urllib.request.Request(url, headers={"Host": host} if host else {})
        with urllib.request.urlopen(request, timeout=5) as response:
            info = json.load(response)
        return float(info["metrics"]["roc_auc"]), str(info.get("version", "?"))
    except Exception as exc:  # no API running yet -> nothing to compare with
        print(f"Production model not reachable at {url}: {exc}")
        return None, None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="api/model/metrics.json")
    parser.add_argument("--prod-url", default="http://localhost/model")
    parser.add_argument("--host", default="churn.localhost", help="Ingress host name")
    parser.add_argument("--min-auc", type=float, default=0.80)
    parser.add_argument("--force", default="false")
    args = parser.parse_args()

    with open(args.metrics) as f:
        metrics = json.load(f)
    new_auc = metrics["candidates"][metrics["best_model"]]["roc_auc"]
    prod_auc, prod_version = production_auc(args.prod_url, args.host)

    if args.force.lower() == "true":
        promote, reason = True, "manual override (force_deploy)"
    elif new_auc < args.min_auc:
        promote, reason = False, f"ROC-AUC {new_auc:.4f} is below the minimum {args.min_auc:.2f}"
    elif prod_auc is not None and new_auc <= prod_auc:
        promote, reason = False, (f"ROC-AUC {new_auc:.4f} is not better than production "
                                  f"model v{prod_version} ({prod_auc:.4f})")
    else:
        promote, reason = True, (f"ROC-AUC {new_auc:.4f} >= {args.min_auc:.2f}"
                                 + (f" and better than production v{prod_version} ({prod_auc:.4f})"
                                    if prod_auc is not None else " (no production model yet)"))

    print(f"promote={promote}: {reason}")
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"promote={'true' if promote else 'false'}\nreason={reason}\n")
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write("### Quality gate\n\n| | ROC-AUC |\n|---|---|\n")
            f.write(f"| New model ({metrics['best_model']}) | {new_auc:.4f} |\n")
            f.write(f"| Production (v{prod_version}) | "
                    f"{prod_auc if prod_auc is not None else 'n/a'} |\n")
            f.write(f"| Minimum | {args.min_auc:.2f} |\n\n")
            f.write(f"**{'PROMOTE' if promote else 'SKIP build and deploy'}**: {reason}\n")


if __name__ == "__main__":
    main()
