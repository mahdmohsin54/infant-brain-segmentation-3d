"""
Step 1: Preprocess all iSeg-2019 data.
Run this once before training.

Usage:
    python run_preprocess.py --data_dir ./data
    python run_preprocess.py --data_dir ./data --no_n4   # skip N4 (faster, less accurate)
"""
import argparse
from preprocessing import preprocess_all


def main():
    parser = argparse.ArgumentParser(description="Preprocess iSeg-2019 data")
    parser.add_argument(
        "--data_dir", type=str, default="./data",
        help="Root directory containing iSeg-2019 data folders "
             "(e.g., iSeg-2019-Training/, iSeg-2019-Testing/)"
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Output directory for preprocessed data (default: <data_dir>/preprocessed)"
    )
    parser.add_argument(
        "--no_n4", action="store_true",
        help="Skip N4 bias field correction (faster but less robust)"
    )

    args = parser.parse_args()
    output_dir = args.output_dir or f"{args.data_dir}/preprocessed"

    print("=" * 60)
    print("iSeg-2019 Preprocessing Pipeline")
    print("=" * 60)
    print(f"  Input:  {args.data_dir}")
    print(f"  Output: {output_dir}")
    print(f"  N4 bias correction: {not args.no_n4}")
    print()

    preprocess_all(
        data_dir=args.data_dir,
        output_base=output_dir,
        do_n4=not args.no_n4,
    )


if __name__ == "__main__":
    main()
