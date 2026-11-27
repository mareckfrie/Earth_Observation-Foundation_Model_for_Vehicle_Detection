import argparse
from pathlib import Path
import sys

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config
from src.distillation import distill_model
from src.distillation import compare_models


def main():


    parser = argparse.ArgumentParser(description="Space_DP Model Distillation Script")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to YAML configuration file (default: config/config.yaml)",
    )
    args = parser.parse_args()
    
    config=load_config(args.config)

    distill_model(teacher=config.get(""),
                  student=config.get(""),
                  train_loader=config.get("")
                  )



if __name__ == "__main__":
    main()
