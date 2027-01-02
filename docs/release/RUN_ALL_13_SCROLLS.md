# Running the 13 judged scrolls (`v13.0` / `--preset v13_champ`)

One model, one set of 9 weights, one set of options for every scroll (`--preset v13_champ`, `step = 144`, `core_gaussian`, linear `u8_gamma = 1.0`, preferred rendering slab `±8` voxels). Only three inputs change: the scan, its voxel size, and the scroll axis (umbilicus), which the rules allow as an extra input.

**Always pass `--umbilicus`.** It tells the model which side of each sheet is the written one (the recto). Without it the model guesses the side from the CT. On labelled text outside the judged regions, omitting it dropped AUC by 1.1 points on PHerc0358 (95% interval 0.1 to 2.5) and by 4.3 points on PHerc0846A (0.7 to 8.0), and 5.1 points less of the labelled ink was visible on PHerc0358. All 13 files are bundled in [`config/umbilicus/`](../../config/umbilicus/).

## One scroll

```bash
python scripts/infer_volume.py \
    --preset v13_champ --weights-dir weights/ --compile-models --resume \
    --scroll PHerc0125 --voxel-um 9.362 --z-roi reserved \
    --umbilicus config/umbilicus/PHerc0125.json \
    --volume s3://vesuvius-challenge-open-data/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr \
    --out outputs/PHerc0125_reserved.zarr
```

## All 13 scrolls

Scan, voxel size and axis of each scroll are read from [`config/umbilicus/manifest.json`](../../config/umbilicus/manifest.json). Run the same loop again to continue after an interruption.

```bash
python - <<'PY' > scrolls.tsv
import json
for name, s in json.load(open("config/umbilicus/manifest.json"))["scrolls"].items():
    print(name, s["voxel_um"], s["volume_url"].rstrip("/"), sep="\t")
PY
while IFS=$'\t' read -r NAME UM URL; do
  python scripts/infer_volume.py \
      --preset v13_champ --weights-dir weights/ --compile-models --resume \
      --scroll "$NAME" --voxel-um "$UM" --z-roi reserved \
      --umbilicus "config/umbilicus/$NAME.json" \
      --volume "$URL" --out "outputs/${NAME}_reserved.zarr" < /dev/null || break
done < scrolls.tsv
```

## Several GPUs

Start one process per GPU with the same `--out`. The result is bit-identical to a single process, and `--resume` safely recovers from mid-run worker crashes (verified via live `SIGKILL` + resume test below).

```bash
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i python scripts/infer_volume.py \
      --preset v13_champ --weights-dir weights/ --compile-models --resume \
      --scroll PHerc0125 --voxel-um 9.362 --z-roi reserved \
      --umbilicus config/umbilicus/PHerc0125.json \
      --volume s3://vesuvius-challenge-open-data/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr \
      --worker $i --workers 8 --out outputs/PHerc0125_reserved.zarr &
done; wait
```

## Only part of a scroll

Replace `--z-roi reserved` by a slice range of the scan you pass, for example `--z-range 14000:15000`. 1,000 slices are about 9 mm. A range may be any height; cubes are always 256 voxels (at most 2.4 mm) a side and read alone.

## Hardware, memory & scratch disk (measured live)

- **4-GPU full-width rehearsal (`PHerc1545`, `7506 × 7506`, `z = 12320:12848` [`528` slices], `--preset v13_champ --compile-models --resume`):**
  - Processed **`11,236` lattice cubes** (`8,791` empty skipped, **`2,445` non-empty** inferred) in `5.34 GPU-hours` (`7.86 s/non-empty cube` end-to-end including cold Inductor compile warmup, shared-FS I/O, mid-run `SIGKILL` + `--resume` on worker 2, and full Z-boundary merge).
  - **Host RAM:** peak **`7.64 GiB/worker`** (`5.0–7.6 GiB`).
  - **GPU VRAM (80 GB datacenter GPU, `m7_slab="auto" -> 0` full-volume M7 + `--compile-models`):** peak **`28.4–32.1 GiB/GPU`**.
  - **Temporary scratch disk (`.sp_cache` float32 boundary accumulators):** peak **`~9.3 GiB/worker`** (`37.1 GiB` for 4 parallel workers, so plan **`~75–85 GiB` free scratch** for 8 parallel workers on a full-width scroll); accumulators are deleted automatically once each Z-layer merges.
  - **Final compressed `uint8` OME-Zarr size:** **`0.58 GiB`** for `528` full-width slices (`~1.1 MiB/slice`, or `~7–10 GiB` per full reserved third).
  - **Output integrity:** OME-Zarr v0.4 check `PASSED`, `0` missing slices, `max_z_seam_ratio = 1.0078` across all 6 inter-worker & Z-row boundaries, fail-closed overwrite guard verified (`refused=True` without `--resume`/`--overwrite`).
- **16 GB GPU compatibility (`Tesla T4 14.56 GiB`, `sm_75`, verified live on clean Colab):** Works out of the box with no extra flags — automatically selects native `float16` on pre-Ampere GPUs (`SM < 8.0`), `m7_slab=32` z-slabbing (stages 0, 1, 3, 4), `atlas_batch_size=2`, and `sheet_batch_size=8` (`peak_allocated = 9.84 GiB`, `peak_reserved = 13.35 GiB`, `76.6 s` for 1 cold real S3 `PHerc1545` crop incl. model load). On Ampere+ GPUs (`>= 24 GiB`), native `bfloat16` is used unchanged.

## What it costs (`v13.0` at `step = 144` vs `v12.0` at `step = 128`)

Exact non-empty cubes holding papyrus in each judged third using `global_crop_starts(..., crop=256, step=144, core_margin=32)` on the 1/32 level of each original scan (**`616,499`** cubes total vs `873,568` under the same `core_margin=32` lattice at `step=128`, **`-29.4%` fewer cubes**). Combined with `v13.0`'s faster primary-only + 21M `Paranke-Slim-3D` forward pass (`5.66 s/c` compiled on dense `PHerc0125` vs `8.17 s/c` for `v12.0`, `4.66 s/c` on `512³ PHerc1447` incl. warmup, `7.86 s/c` end-to-end full-width 4-GPU on `PHerc1545`), whole-competition runtime is cut roughly in half vs `v12.0` (`~1,040 GPU-hours` / `~130 hours` on 8 GPUs vs `~2,060 GPU-hours` / `~260 hours` for `v12.0`):

| Scroll | Voxel (µm) | Axis | Cubes (`step=144`) | Est. `v13` s/cube | Est. GPU-hours | Est. hours on 8 GPUs |
|---|---:|---|---:|---:|---:|---:|
| `PHerc0125` | 9.362 | official | 44,178 | 5.7 *(measured)* | 70 | 9 |
| `PHerc0191` | 9.362 | Drobkov | 53,374 | 4.4 | 65 | 8 |
| `PHerc0211` | 9.362 | official | 42,861 | 6.4 | 76 | 10 |
| `PHerc0257` | 9.362 | Drobkov | 34,501 | 7.8 | 75 | 9 |
| `PHerc0268` | 8.640 | Drobkov | 86,355 | 7.9 | 190 | 24 |
| `PHerc0358` | 9.362 | official | 31,632 | 6.0 *(7.5 eager)* | 53 | 7 |
| `PHerc0800` | 8.640 | official | 91,989 | 6.1 | 156 | 20 |
| `PHerc0813` | 9.362 | official | 36,699 | 6.0 | 61 | 8 |
| `PHerc0826` | 9.362 | official | 25,609 | 5.6 | 40 | 5 |
| `PHerc1203` | 9.362 | official | 39,289 | 6.1 | 67 | 8 |
| `PHerc1218` | 8.640 | Drobkov | 42,596 | 7.3 | 86 | 11 |
| `PHerc1447` | 8.640 | Drobkov | 59,701 | 4.9 *(4.7–5.0 meas.)* | 81 | 10 |
| `PHerc1545` | 9.362 | Drobkov | 27,715 | 7.9 *(4-GPU full-width)* | 61 | 8 |
| **All 13** | | | **616,499** | | **about 1,080** | **about 135** |

Cube counts use `global_crop_starts(..., crop=256, step=144, core_margin=32)` on the 1/32 level of each original scan. `PHerc0125`, `PHerc0358`, `PHerc1447`, and `PHerc1545` reflect direct `v13_champ` measurements (`PHerc1545` includes full-width shared-FS I/O, cold compile warmup, `SIGKILL`+resume, and Zarr chunk merge); the remaining scrolls scale `v12.0`'s per-scroll timings conservatively by `0.70×` (`v13/v12` measured compiled speedup on `PHerc0125` is `0.69×`, and `0.51–0.63×` eager across `0306B/0846A/0846B/0358/w058`). Other parts of a scroll or slower remote S3 storage can vary.

## Where the axes come from

- **Seven official files**, unchanged, from `representations/umbilicus/` of the open data: PHerc0125, 0211, 0358, 0800, 0813, 0826, 1203.
- **Six hand-placed files by Alexey Drobkov**, unchanged, from [herculaneum-umbilici](https://github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici) at commit `de7642a` (MIT, licence included), for the scrolls without an official file: PHerc0191, 0257, 0268, 1218, 1447, 1545.

Coordinates are voxels of the original scan. The same file works for the December 23, 2026 reconstruction. Source address, SHA-256 and the check against traced sheets are in the manifest. PHerc0268 has two winding centres in part of its height, and a single axis can only follow one of them.
