"""Create data version 2 by removing duplicated texts from version 1."""
import hydra
import pandas as pd


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg):
    df = pd.read_csv(cfg.data.raw)
    deduplicated = df.drop_duplicates(subset=cfg.data.text_column, keep="first")
    deduplicated.to_csv(cfg.data.raw, index=False, lineterminator="\n")
    print(f"Removed {len(df) - len(deduplicated)} duplicates, {len(deduplicated)} rows left")


if __name__ == "__main__":
    main()
