"""
Picks a BIG, FRESH set of evaluation pictures: pictures that were NOT used for
training (train_subset), calibration (calib_pictures) or the small test (test_pictures).

Files are named person_000.jpg / nonperson_000.jpg so compare_formats.py knows the
right answer.

Run (inside the folder that contains person and non_person):
    python3 make_eval_subset.py --person person --nonperson non_person \
        --exclude train_subset kaggle_upload/calib_pictures kaggle_upload/test_pictures \
        --per-class 500 --out eval_pictures
"""
import argparse
import hashlib
import os
import random
import shutil

EXT = (".jpg", ".jpeg", ".png", ".bmp")


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def all_pictures(folder):
    found = []
    for root, _dirs, files in os.walk(folder):
        found += [os.path.join(root, f) for f in files if f.lower().endswith(EXT)]
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True)
    ap.add_argument("--nonperson", required=True)
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="folders whose pictures must NOT be used (training, calibration, test)")
    ap.add_argument("--per-class", type=int, default=500)
    ap.add_argument("--out", default="eval_pictures")
    args = ap.parse_args()

    banned = set()
    for folder in args.exclude:
        if not os.path.isdir(folder):
            print(f"WARNING: exclude folder not found, skipping: {folder}")
            continue
        pics = all_pictures(folder)
        banned |= {md5(p) for p in pics}
        print(f"excluding {len(pics)} pictures from {folder}")

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(2024)
    for label, folder in [("person", args.person), ("nonperson", args.nonperson)]:
        names = sorted(f for f in os.listdir(folder) if f.lower().endswith(EXT))
        rng.shuffle(names)
        kept = 0
        for n in names:
            p = os.path.join(folder, n)
            if md5(p) in banned:
                continue
            shutil.copy(p, os.path.join(args.out, f"{label}_{kept:04d}{os.path.splitext(n)[1].lower()}"))
            kept += 1
            if kept >= args.per_class:
                break
        print(f"{label}: copied {kept} fresh pictures")
        if kept < args.per_class:
            print(f"  WARNING: only found {kept} (wanted {args.per_class}). Fewer fresh pictures are available.")
    print(f"Done. {len(os.listdir(args.out))} pictures in {args.out}")


if __name__ == "__main__":
    main()
