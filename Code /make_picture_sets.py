"""
Builds the two small picture folders from your person / non-person folders.

    calib_pictures : 200 pictures (100 person + 100 non-person)  -> used for shrinking the model
    test_pictures  :  40 pictures ( 20 person +  20 non-person)  -> used for checking the models

The two folders never share a picture. Picking is random but FIXED (seed), so
running it again gives the same pictures - important for a fair comparison.

Run:
    python make_picture_sets.py --person person --nonperson non_person --out kaggle_upload
"""
import argparse
import os
import random
import shutil

EXT = (".jpg", ".jpeg", ".png", ".bmp")


def pictures_in(folder):
    names = sorted(f for f in os.listdir(folder) if f.lower().endswith(EXT))
    return [os.path.join(folder, n) for n in names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True, help="folder with person pictures")
    ap.add_argument("--nonperson", required=True, help="folder with non-person pictures")
    ap.add_argument("--out", default="kaggle_upload", help="new folder to create")
    ap.add_argument("--calib-each", type=int, default=100)
    ap.add_argument("--test-each", type=int, default=20)
    args = ap.parse_args()

    need = args.calib_each + args.test_each
    rng = random.Random(42)
    calib_dir = os.path.join(args.out, "calib_pictures")
    test_dir = os.path.join(args.out, "test_pictures")
    os.makedirs(calib_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    for label, folder in [("person", args.person), ("nonperson", args.nonperson)]:
        files = pictures_in(folder)
        if len(files) < need:
            raise SystemExit(f"{folder} has only {len(files)} pictures, need at least {need}.")
        rng.shuffle(files)
        calib = files[:args.calib_each]
        test = files[args.calib_each:need]
        for i, p in enumerate(calib):
            shutil.copy(p, os.path.join(calib_dir, f"{label}_{i:03d}{os.path.splitext(p)[1].lower()}"))
        for i, p in enumerate(test):
            shutil.copy(p, os.path.join(test_dir, f"{label}_{i:03d}{os.path.splitext(p)[1].lower()}"))

    print(f"Done. Made:\n  {calib_dir}  ({len(os.listdir(calib_dir))} pictures)"
          f"\n  {test_dir}  ({len(os.listdir(test_dir))} pictures)")


if __name__ == "__main__":
    main()
