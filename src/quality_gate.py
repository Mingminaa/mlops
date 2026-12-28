"""Stage 6. Fail the pipeline when the best model is below the threshold."""
import sys

import hydra

from common import read_json, write_json


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg):
    best = read_json(f"{cfg.paths.reports}/metrics.json")["best_accuracy"]
    threshold = cfg.quality_gate.min_accuracy
    write_json(f"{cfg.paths.reports}/quality_gate.json",
               {"best_accuracy": best, "threshold": threshold, "passed": best >= threshold})
    if best < threshold:
        print(f"Quality gate FAILED: {best:.4f} < {threshold}")
        sys.exit(1)
    print(f"Quality gate passed: {best:.4f} >= {threshold}")


if __name__ == "__main__":
    main()
