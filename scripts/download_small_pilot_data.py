"""Download and register small pilot datasets for Colab experiments."""

from __future__ import annotations

import argparse

from ysub.io import write_json
from ysub.small_data_download import (
    download_ami_pilot,
    download_ava_labels_pilot,
    download_minilibrimix_pilot,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ami", "ava", "minilibrimix"], default="ami")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--asset-manifest", required=True)
    parser.add_argument("--dataset-id")
    parser.add_argument("--summary-out")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-bytes", type=int)

    parser.add_argument("--meeting-id", default="ES2002a")
    parser.add_argument("--stream", action="append", help="AMI audio stream, e.g. Mix-Headset or Headset-0")
    parser.add_argument("--no-annotations", action="store_true")
    parser.add_argument("--no-extract-reference", action="store_true")

    parser.add_argument("--ava-split", choices=["train", "val", "speech"], default="val")
    parser.add_argument("--ava-max-csv-files", type=int, default=1)
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args()

    if args.dataset == "ami":
        summary = download_ami_pilot(
            out_dir=args.out_dir,
            asset_manifest_path=args.asset_manifest,
            dataset_id=args.dataset_id or "ami_small_pilot",
            meeting_id=args.meeting_id,
            streams=args.stream,
            download_annotations=not args.no_annotations,
            extract_reference=not args.no_extract_reference,
            overwrite=args.overwrite,
            max_bytes=args.max_bytes if args.max_bytes is not None else 250_000_000,
        )
    elif args.dataset == "ava":
        summary = download_ava_labels_pilot(
            out_dir=args.out_dir,
            asset_manifest_path=args.asset_manifest,
            dataset_id=args.dataset_id or "ava_active_speaker_small_pilot",
            split=args.ava_split,
            extract=not args.no_extract,
            max_csv_files=args.ava_max_csv_files,
            overwrite=args.overwrite,
            max_bytes=args.max_bytes if args.max_bytes is not None else 250_000_000,
        )
    else:
        summary = download_minilibrimix_pilot(
            out_dir=args.out_dir,
            asset_manifest_path=args.asset_manifest,
            dataset_id=args.dataset_id or "minilibrimix_small_pilot",
            overwrite=args.overwrite,
            max_bytes=args.max_bytes if args.max_bytes is not None else 800_000_000,
        )
    if args.summary_out:
        write_json(args.summary_out, summary)
    print(summary["out_dir"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
