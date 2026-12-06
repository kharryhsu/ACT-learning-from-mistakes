import shutil, sys
from pathlib import Path

base = Path("data")
orig = base / "demo_clean/beat_block_hammer/aloha_agilex/data"
new_root = base / sys.argv[1] / "beat_block_hammer/aloha_agilex"
out = base / sys.argv[2] / "beat_block_hammer/aloha_agilex/data"
n = int(sys.argv[3]) if len(sys.argv) > 3 else None
out.mkdir(parents=True, exist_ok=False)

seeds = [int(s) for s in (new_root / "seed.txt").read_text().split()]
seen, keep = set(), []
for i, s in enumerate(seeds):
    if s not in seen:
        seen.add(s)
        keep.append(i)
if n is not None:
    keep = keep[:n]

files = sorted(orig.glob("episode_*.hdf5"))
new_files = [new_root / "data" / f"episode_{i:07d}.hdf5" for i in keep]
for i, f in enumerate(files + new_files):
    shutil.copy(f, out / f"episode_{i:07d}.hdf5")
print(f"{out}: {len(files)} original + {len(new_files)} new = {len(files) + len(new_files)}")