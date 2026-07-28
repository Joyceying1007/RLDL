#!/usr/bin/env python3
import argparse
import csv
import math
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

REQUIRED_FIELDS = ["id", "filename", "label", "data_source", "split"]
VALID_SPLITS = {"train", "validation", "test"}


def parse_args():
    parser = argparse.ArgumentParser(description="Check UKB retinal age dataset integrity")
    parser.add_argument("--csv-file", required=True, help="input CSV file")
    parser.add_argument("--data-dir", required=True, help="root directory for image paths")
    parser.add_argument("--workers", type=int, default=8, help="parallel image check workers")
    parser.add_argument("--report-file", required=True, help="CSV report file for issues")
    return parser.parse_args()


def is_valid_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number)


def resolve_path(data_dir, filename):
    path = Path(filename)
    if path.is_absolute():
        return path
    return Path(data_dir) / filename


def make_issue(row, issue, error=""):
    return {
        "row_index": row.get("row_index", ""),
        "id": row.get("id", ""),
        "filename": row.get("filename", ""),
        "split": row.get("split", ""),
        "issue": issue,
        "error": error,
    }


def verify_image(task):
    row_index, participant_id, filename, split, full_path = task
    row = {"row_index": row_index, "id": participant_id, "filename": filename, "split": split}
    if not full_path.exists():
        return make_issue(row, "missing_file", str(full_path))
    if not full_path.is_file():
        return make_issue(row, "not_regular_file", str(full_path))
    try:
        with Image.open(full_path) as image:
            image.verify()
    except Exception as exc:  # noqa: BLE001
        return make_issue(row, "corrupt_image", repr(exc))
    return None


def main():
    args = parse_args()
    start_time = time.time()
    csv_path = Path(args.csv_file)
    data_dir = Path(args.data_dir)
    report_path = Path(args.report_file)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    issues = []
    rows_for_images = []
    split_image_counts = Counter()
    split_participants = defaultdict(set)
    participant_splits = defaultdict(set)
    full_row_counts = Counter()
    filename_counts = Counter()
    total_rows = 0

    with csv_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing_fields = [field for field in REQUIRED_FIELDS if field not in fieldnames]
        for field in missing_fields:
            issues.append({
                "row_index": "",
                "id": "",
                "filename": "",
                "split": "",
                "issue": "missing_required_field",
                "error": field,
            })

        for row_index, row in enumerate(reader):
            total_rows += 1
            participant_id = (row.get("id") or "").strip()
            filename = (row.get("filename") or "").strip()
            label = (row.get("label") or "").strip()
            split = (row.get("split") or "").strip()
            data_source = (row.get("data_source") or "").strip()
            normalized = {
                "row_index": row_index,
                "id": participant_id,
                "filename": filename,
                "split": split,
            }

            full_row_counts[(participant_id, filename, label, data_source, split)] += 1
            if filename:
                filename_counts[filename] += 1

            if split in VALID_SPLITS:
                split_image_counts[split] += 1
                split_participants[split].add(participant_id)
                participant_splits[participant_id].add(split)
            else:
                issues.append(make_issue(normalized, "invalid_split", split))

            if not filename:
                issues.append(make_issue(normalized, "empty_filename"))
            if not label or not is_valid_number(label):
                issues.append(make_issue(normalized, "invalid_label", label))

            if filename:
                rows_for_images.append((row_index, participant_id, filename, split, resolve_path(data_dir, filename)))

    duplicate_full_rows = sum(count - 1 for count in full_row_counts.values() if count > 1)
    duplicate_filenames = sum(count - 1 for count in filename_counts.values() if count > 1)

    seen_full_rows = Counter()
    seen_filenames = Counter()
    with csv_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        for row_index, row in enumerate(reader):
            participant_id = (row.get("id") or "").strip()
            filename = (row.get("filename") or "").strip()
            label = (row.get("label") or "").strip()
            split = (row.get("split") or "").strip()
            data_source = (row.get("data_source") or "").strip()
            normalized = {"row_index": row_index, "id": participant_id, "filename": filename, "split": split}
            full_key = (participant_id, filename, label, data_source, split)
            seen_full_rows[full_key] += 1
            if seen_full_rows[full_key] > 1:
                issues.append(make_issue(normalized, "duplicate_full_row"))
            if filename:
                seen_filenames[filename] += 1
                if seen_filenames[filename] > 1:
                    issues.append(make_issue(normalized, "duplicate_filename"))

    overlap_participants = {pid: splits for pid, splits in participant_splits.items() if len(splits) > 1}
    for pid, splits in sorted(overlap_participants.items()):
        issues.append({
            "row_index": "",
            "id": pid,
            "filename": "",
            "split": "|".join(sorted(splits)),
            "issue": "participant_split_overlap",
            "error": "participant appears in multiple splits",
        })

    checked = 0
    missing_files = 0
    corrupt_images = 0
    not_regular_files = 0
    workers = max(1, args.workers)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(verify_image, task) for task in rows_for_images]
        for future in as_completed(futures):
            checked += 1
            issue = future.result()
            if issue is not None:
                issues.append(issue)
                if issue["issue"] == "missing_file":
                    missing_files += 1
                elif issue["issue"] == "corrupt_image":
                    corrupt_images += 1
                elif issue["issue"] == "not_regular_file":
                    not_regular_files += 1
            if checked % 10000 == 0 or checked == len(rows_for_images):
                elapsed = time.time() - start_time
                print(f"checked {checked}/{len(rows_for_images)} images, elapsed {elapsed:.1f}s", flush=True)

    with report_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["row_index", "id", "filename", "split", "issue", "error"])
        writer.writeheader()
        writer.writerows(issues)

    invalid_labels = sum(1 for issue in issues if issue["issue"] == "invalid_label")
    invalid_splits = sum(1 for issue in issues if issue["issue"] == "invalid_split")
    elapsed = time.time() - start_time

    print("\n=== UKB dataset check summary ===")
    print(f"total_rows: {total_rows}")
    for split in ["train", "validation", "test"]:
        print(f"split {split}: images={split_image_counts[split]} participants={len(split_participants[split])}")
    print(f"missing_files: {missing_files}")
    print(f"not_regular_files: {not_regular_files}")
    print(f"corrupt_images: {corrupt_images}")
    print(f"invalid_labels: {invalid_labels}")
    print(f"invalid_splits: {invalid_splits}")
    print(f"duplicate_full_rows: {duplicate_full_rows}")
    print(f"duplicate_filenames: {duplicate_filenames}")
    print(f"participant_split_overlap: {len(overlap_participants)}")
    print(f"report_file: {report_path}")
    print(f"report_file_size_bytes: {report_path.stat().st_size}")
    print(f"total_time_seconds: {elapsed:.2f}")


if __name__ == "__main__":
    main()
