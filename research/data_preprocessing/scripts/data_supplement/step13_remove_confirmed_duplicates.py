# -*- coding: utf-8 -*-
"""Step 13 resolution: remove seven confirmed duplicate crops from VAL/TEST of Classification V2.

Does not modify TRAIN, Detection, or previous Classification versions.
Files are moved to a reversible quarantine with CSV/JSON evidence.

Commands from C:\\coconut_do_an:
    python -m scripts.data_supplement.step13_remove_confirmed_duplicates --dry-run
    python -m scripts.data_supplement.step13_remove_confirmed_duplicates --apply
    python -m scripts.data_supplement.step13_remove_confirmed_duplicates --restore reports/data_processing/13_duplicates_removed_<timestamp>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}
DATASET_REL = Path('data/classification/processed/dataset_classification_augmented_v2')
REPORT_PARENT_REL = Path('reports/data_processing')

# Paths transcribed from the actual six rows in Step13's
# 13_final_audit_full_20261112_201523_554862/cross_split_duplicates.csv.
# Both crop files from the VAL-vs-TEST pair (row 5) are excluded;
# for the remaining pairs only the VAL/TEST file is excluded.
CONFIRMED_PAIRS = [
    ('train/mature_coconut/130_jpg.rf.83df146611f6efb96d52ab2c83fb4ddf__box0004.jpg',
     'val/mature_coconut/190_jpg.rf.0fb952ae54cc28149dd3f459d28c59f8__box0005.jpg', 0),
    ('train/mature_coconut/130_jpg.rf.83df146611f6efb96d52ab2c83fb4ddf__box0007.jpg',
     'val/mature_coconut/190_jpg.rf.0fb952ae54cc28149dd3f459d28c59f8__box0007.jpg', 2),
    ('train/mature_coconut/130_jpg.rf.83df146611f6efb96d52ab2c83fb4ddf__box0008.jpg',
     'val/mature_coconut/190_jpg.rf.0fb952ae54cc28149dd3f459d28c59f8__box0008.jpg', 4),
    ('train/mature_coconut/1150_jpg.rf.a18bc46dd332b11ccd8beb8bf80924ca__box0009.jpg',
     'test/mature_coconut/1199_jpg.rf.a96ac9089a7c5d559b75b6ce31764bc9__box0006.jpg', 4),
    ('val/mature_coconut/549_jpg.rf.6d8be19a261b0d7e6ef1f7414e74076c__box0004.jpg',
     'test/mature_coconut/194_jpg.rf.694f8f60d5472e40a7fabd10bb9da916__box0003.jpg', 4),
    ('train/mature_coconut/973_jpg.rf.1092a6bc61de6dc22594767c2efee4b1__box0005.jpg',
     'test/mature_coconut/972_jpg.rf.5157bbb97e6a9aa08385fb279a2b27b5__box0004.jpg', 4),
]


def project_root() -> Path:
    # Works when placed at scripts/data_supplement/ or at project root.
    src = Path(__file__).resolve()
    for base in (Path.cwd(), src.parent, *src.parents):
        if (base / DATASET_REL).is_dir():
            return base.resolve()
    raise FileNotFoundError(
        'Khong tim thay dataset Classification V2. Hay chay tu C:\\coconut_do_an '
        'va kiem tra duong dan data/classification/processed/dataset_classification_augmented_v2.'
    )


def safe_under(root: Path, rel: str) -> Path:
    p = (root / Path(rel)).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError(f'Duong dan vuot ra ngoai dataset: {rel}')
    return p


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def count_images(root: Path) -> Counter:
    counts = Counter()
    for split in ('train', 'val', 'test'):
        p = root / split
        if not p.is_dir():
            raise FileNotFoundError(f'Thieu split trong Classification V2: {p}')
        for clsdir in p.iterdir():
            if clsdir.is_dir():
                counts[(split, clsdir.name)] += sum(1 for x in clsdir.rglob('*')
                                                      if x.is_file() and x.suffix.lower() in IMAGE_EXTS)
    return counts


def gather_targets(dataset: Path) -> list[dict]:
    rows_by_name = {}
    for idx, (a, b, distance) in enumerate(CONFIRMED_PAIRS, start=1):
        for rel in (a, b):
            part = Path(rel).parts
            if len(part) != 3 or part[0] not in ('train', 'val', 'test'):
                raise ValueError(f'Duong dan ngoai cau truc split/class/file: {rel}')
            path = safe_under(dataset, rel)
            if not path.is_file():
                raise FileNotFoundError(f'Khong tim thay crop trong dataset (chua xoa gi): {path}')
            if part[0] in ('val', 'test'):
                existing = rows_by_name.get(rel)
                if existing:
                    existing['pair_ids'].append(idx)
                else:
                    rows_by_name[rel] = dict(
                        path=rel, split=part[0], class_name=part[1],
                        pair_ids=[idx], phash_distance=distance,
                        reason='CONFIRMED_CROSS_SPLIT_DUPLICATE_BY_USER',
                        sha256=sha256_file(path), bytes=path.stat().st_size,
                    )
    targets = sorted(rows_by_name.values(), key=lambda d: (d['split'], d['path']))
    if len(targets) != 7 or Counter(x['split'] for x in targets) != {'val': 4, 'test': 3}:
        raise RuntimeError('Canh bao: tap anh can loai khong dung 4 VAL + 3 TEST; huy thao tac.')
    return targets


def write_csv(path: Path, rows: list[dict], headers: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        wr = csv.DictWriter(f, fieldnames=headers)
        wr.writeheader()
        for row in rows:
            wr.writerow({key: row.get(key, '') for key in headers})


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def stats_rows(before: Counter, after: Counter) -> list[dict]:
    return [dict(split=split, class_name=cls, before=before[(split, cls)],
                 removed=before[(split, cls)] - after[(split, cls)], after=after[(split, cls)])
            for split in ('train', 'val', 'test')
            for cls in sorted({k[1] for k in before.keys() | after.keys()})]


def print_counts(c: Counter, title: str) -> None:
    print(f'\n{title}')
    for split in ('train', 'val', 'test'):
        print(f'  {split.upper():5s}: {sum(n for (s, _), n in c.items() if s == split)} crop')
    print(f'  TOTAL: {sum(c.values())} crop')


def apply(root: Path, dataset: Path, targets: list[dict], before: Counter) -> None:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    report = root / REPORT_PARENT_REL / f'13_duplicates_removed_{timestamp}'
    report.mkdir(parents=True, exist_ok=False)
    quarantine = report / 'quarantine'
    manifest = []
    for t in targets:
        row = dict(t)
        row['pair_ids'] = ';'.join(map(str, t['pair_ids']))
        row['dataset_path'] = dataset.relative_to(root).as_posix()
        row['status'] = 'PLANNED'
        manifest.append(row)
    fields = ['path', 'split', 'class_name', 'pair_ids', 'phash_distance', 'reason',
              'sha256', 'bytes', 'dataset_path', 'status']
    manifest_path = report / 'removed_manifest.csv'
    write_csv(manifest_path, manifest, fields)
    write_json(report / 'audit_result.json', {
        'status': 'IN_PROGRESS', 'source_pairs': 6, 'planned_removed': 7,
        'classification_dataset': str(dataset),
        'detection_modified': False, 'train_modified': False,
        'previous_dataset_versions_modified': False,
        'provenance_note': 'The user visually confirmed these six cross-split pairs as true duplicates.',
    })

    moved = []
    try:
        for i, t in enumerate(targets):
            src = safe_under(dataset, t['path'])
            dst = safe_under(quarantine, t['path'])
            if dst.exists():
                raise FileExistsError(f'Quarantine already exists: {dst}')
            if sha256_file(src) != t['sha256']:
                raise ValueError(f'Anh thay doi ke tu luc dry-run: {src}')
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            moved.append((src, dst))
            manifest[i]['status'] = 'QUARANTINED'
            write_csv(manifest_path, manifest, fields)
        after = count_images(dataset)
        if sum(before.values()) - sum(after.values()) != 7:
            raise RuntimeError('Tong crop khong giam dung 7; se rollback.')
        if any(before[k] != after[k] for k in before if k[0] == 'train'):
            raise RuntimeError('TRAIN thay doi bat ngo; se rollback.')
        expected = Counter({('val', 'mature_coconut'): 4, ('test', 'mature_coconut'): 3})
        if any(before[k] - after[k] != expected[k] for k in before.keys() | after.keys()):
            raise RuntimeError('Sai phan bo class/split sau khi loai; se rollback.')
        write_csv(report / 'split_class_before_after.csv', stats_rows(before, after),
                  ['split', 'class_name', 'before', 'removed', 'after'])
        write_json(report / 'audit_result.json', {
            'status': 'APPLY_PASSED',
            'source_pairs': 6, 'removed_crop_files': 7,
            'removed_val': 4, 'removed_test': 3, 'removed_train': 0,
            'before_total': sum(before.values()),
            'after_total': sum(after.values()),
            'classification_dataset': str(dataset),
            'quarantine_directory': str(quarantine),
            'manifest_csv': str(manifest_path),
            'detection_modified': False, 'train_modified': False,
            'previous_dataset_versions_modified': False,
            'provenance_note': '6 pairs confirmed by user. Same-source relation to old TRAIN still requires independent verification.',
            'previous_step13_report_note': 'The former Step13 report is a PRE-REMOVAL snapshot. Baseline-preservation checks will now detect 7 intentional removals unless the comparison is adjusted.',
        })
    except Exception as exc:
        errors = []
        for src, dst in reversed(moved):
            try:
                if src.exists():
                    raise FileExistsError(f'Khong the rollback vi file da ton tai: {src}')
                shutil.move(str(dst), str(src))
            except Exception as ex:
                errors.append(str(ex))
        write_json(report / 'audit_result.json', {
            'status': 'FAILED_ROLLBACK_INCOMPLETE' if errors else 'FAILED_ROLLED_BACK',
            'error': str(exc), 'rollback_errors': errors,
            'manifest_csv': str(manifest_path),
        })
        raise
    print('\nAPPLY PASSED: Da loai 7 crop khoi Classification V2 (4 VAL, 3 TEST).')
    print(f'Ban sao luu co the khoi phuc: {quarantine}')
    print(f'Bao cao: {report}')
    print_counts(after, 'THONG KE SAU KHI LOAI')


def restore(root: Path, dataset: Path, location: Path) -> None:
    report = location if location.is_absolute() else root / location
    report = report.resolve()
    manifest_file = report / 'removed_manifest.csv'
    if not manifest_file.is_file():
        raise FileNotFoundError(f'Thieu removed_manifest.csv: {manifest_file}')
    with manifest_file.open('r', newline='', encoding='utf-8-sig') as f:
        manifest = list(csv.DictReader(f))
    if not manifest:
        raise ValueError('Manifest rong.')
    for row in manifest:
        if row.get('split') not in ('val', 'test'):
            raise ValueError('Manifest co split khong hop le, huy restore.')
        src = safe_under(report / 'quarantine', row['path'])
        dst = safe_under(dataset, row['path'])
        if src.is_file() and dst.exists():
            raise FileExistsError(f'File dich da ton tai, khong ghi de: {dst}')
        if src.is_file() and sha256_file(src) != row['sha256']:
            raise ValueError(f'File quarantine sai SHA-256: {src}')
    n = 0
    for row in manifest:
        src = safe_under(report / 'quarantine', row['path'])
        dst = safe_under(dataset, row['path'])
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            n += 1
    write_json(report / 'restore_result.json', {
        'status': 'RESTORE_PASSED', 'restored_files': n,
        'classification_dataset': str(dataset),
        'note': 'The pre-removal audit report is not automatically rewritten.',
    })
    print(f'RESTORE PASSED: Da khoi phuc {n} crop vao Classification V2.')


def main() -> int:
    p = argparse.ArgumentParser(description='Loại 6 cặp trùng xác nhận khỏi Classification V2 (7 crop VAL/TEST), có thể khôi phục.')
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--dry-run', action='store_true', help='Xem truoc, khong thay doi file.')
    modes.add_argument('--apply', action='store_true', help='Chuyen 7 crop sang quarantine va ghi bao cao.')
    modes.add_argument('--restore', metavar='REPORT_DIR', help='Khoi phuc theo bao cao tu mot lan --apply.')
    args = p.parse_args()
    root = project_root()
    dataset = (root / DATASET_REL).resolve()
    print('Project:', root)
    print('Classification V2:', dataset)
    if args.restore:
        restore(root, dataset, Path(args.restore))
        return 0
    targets = gather_targets(dataset)
    before = count_images(dataset)
    print('\nCac cap da duoc ban xac nhan trung: 6')
    print('So crop se loai khoi VAL/TEST: 7 (VAL=4, TEST=3); TRAIN=0')
    for i, row in enumerate(targets, start=1):
        print(f"  {i}. [{row['split'].upper()}] {row['path']}")
    print_counts(before, 'THONG KE TRUOC KHI LOAI')
    print('\nSau khi loai du kien:', sum(before.values()) - len(targets), 'crop')
    if args.dry_run:
        print('\nDRY-RUN: Khong file nao bi xoa/di chuyen. Chay --apply de thuc hien.')
        return 0
    apply(root, dataset, targets, before)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
