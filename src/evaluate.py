import json

from .config import METRICS_PATH


def main() -> None:
    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            "Metrics file not found. Run `python -m src.train` first."
        )

    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    print("Saved evaluation summary")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
