import argparse, shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("new", help="folder under data/ with the new demos")
ap.add_argument("out", help="folder under data/ to create")
ap.add_argument("n", nargs="?", type=int, default=None, help="max new demos to use")
ap.add_argument("--base", default="demo_clean", help="folder under data/ to start from")
ap.add_argument("--keep-dups", action="store_true", help="keep several demos for the same seed")
a = ap.parse_args()

task = "beat_block_hammer/aloha_agilex"
base = Path("data")
orig = base / a.base / task / "data"
new_root = base / a.new / task
out = base / a.out / task / "data"
out.mkdir(parents=True, exist_ok=False)

seeds = [int(s) for s in (new_root / "seed.txt").read_text().split()]
seen, keep = set(), []
for i, s in enumerate(seeds):
    if a.keep_dups or s not in seen:
        seen.add(s)
        keep.append(i)
if a.n is not None:
    if a.n > len(keep):
        print(f"WARNING: asked for {a.n} new demos but only {len(keep)} available")
    keep = keep[:a.n]

files = sorted(orig.glob("episode_*.hdf5"))
new_files = [new_root / "data" / f"episode_{i:07d}.hdf5" for i in keep]
for i, f in enumerate(files + new_files):
    shutil.copy(f, out / f"episode_{i:07d}.hdf5")
print(f"{out}: {len(files)} base ({a.base}) + {len(new_files)} new = {len(files) + len(new_files)}")