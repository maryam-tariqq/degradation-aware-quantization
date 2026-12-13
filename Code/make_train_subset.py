"""
Copies a random SUBSET of your person / non_person pictures into one small folder
that is easy to upload to Kaggle (thousands of tiny files upload slowly).

Run (inside the folder that contains person and non_person):
    python3 make_train_subset.py --person person --nonperson non_person --per-class 4000 --out train_subset
"""
import argparse
import os
import random
import shutil

EXT = (".jpg", ".jpeg", ".png", ".bmp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True)
    ap.add_argument("--nonperson", required=True)
    ap.add_argument("--per-class", type=int, default=4000)
    ap.add_argument("--out", default="train_subset")
    args = ap.parse_args()

    rng = random.Random(7)
    for label, folder in [("person", args.person), ("non_person", args.nonperson)]:
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(EXT))
        print(f"{folder}: {len(files)} pictures found")
        rng.shuffle(files)
        pick = files[:args.per_class]
        dest = os.path.join(args.out, label)
        os.makedirs(dest, exist_ok=True)
        for f in pick:
            shutil.copy(os.path.join(folder, f), os.path.join(dest, f))
        print(f"  copied {len(pick)} to {dest}")
    print("Done.")


if __name__ == "__main__":
    main()
