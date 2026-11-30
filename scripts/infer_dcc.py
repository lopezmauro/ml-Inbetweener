import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.inference import list_dataset_metadata, run_inference_from_json


def main() -> None:
    parser = argparse.ArgumentParser(description="DCC-agnostic inference CLI for Blender, Maya, etc.")
    parser.add_argument("--request", type=Path, default=None, help="JSON request exported by a DCC UI")
    parser.add_argument("--list_styles", action="store_true", help="Print JSON list of styles & joints in --data_pt")
    parser.add_argument("--data_pt", type=Path, default=None, help="Preprocessed dataset .pt for --list_styles")
    args = parser.parse_args()

    if args.list_styles:
        assert args.data_pt is not None, "--data_pt required with --list_styles"
        print(json.dumps(list_dataset_metadata(args.data_pt)))
        return

    assert args.request is not None, "Provide --request <path.json>"
    run_inference_from_json(args.request)


if __name__ == "__main__":
    main()
