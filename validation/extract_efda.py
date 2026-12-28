"""Stream the European Forest Disturbance Atlas rasters for Czechia into a coarse
(year x block x agent) table. 30 m pixels are aggregated into blocks of 128 x 128,
which is 3.84 km, a landscape rather than a stand.

Source: Viana-Soto, A., & Senf, C. (2024). European Forest Disturbance Atlas (v2.1.1).
Zenodo, https://doi.org/10.5281/zenodo.13333034  (CC BY 4.0)
Agent codes per the dataset description: 1 wind/bark beetle complex, 2 fire,
3 harvest, 4 mixed; 0 undisturbed forest; 255 outside the forest mask.
"""
from __future__ import annotations
import numpy as np
import tifffile

BLOCK = 128
YEARS = np.arange(1985, 2024)
SRC = "/home/claude/efda_cz"
OUT = "/home/claude/hazard-cascade/validation/efda_czechia_blocks.npz"


def main() -> None:
    ann = tifffile.TiffFile(f"{SRC}/annual_disturbances_1985_2023_czechia.tif").pages[0]
    agt = tifffile.TiffFile(f"{SRC}/disturbance_agent_1985_2023_czechia.tif").pages[0]
    fm = tifffile.TiffFile(f"{SRC}/forest_mask_czechia.tif").pages[0]
    H, W = ann.imagelength, ann.imagewidth
    ny, nx = (H + BLOCK - 1) // BLOCK, (W + BLOCK - 1) // BLOCK
    nyr = len(YEARS)
    print(f"raster {H} x {W} x {nyr} -> blocks {ny} x {nx} ({BLOCK*30/1000:.2f} km)")

    # disturbed pixels per block per year, split by agent class
    natural = np.zeros((nyr, ny, nx), dtype=np.int32)   # agent 1, wind/bark beetle complex
    harvest = np.zeros((nyr, ny, nx), dtype=np.int32)   # agent 3
    other = np.zeros((nyr, ny, nx), dtype=np.int32)     # agents 2 and 4
    forest = np.zeros((ny, nx), dtype=np.int32)         # forest pixels per block

    g_ann = ann.segments()
    g_agt = agt.segments()
    g_fm = fm.segments()
    for r in range(H):
        a_seg, _, _ = next(g_ann)
        g_seg, _, _ = next(g_agt)
        f_seg, _, _ = next(g_fm)
        if a_seg is None:
            continue
        a = a_seg.reshape(-1, nyr)          # (W, nyr) uint8, 1 = disturbed
        g = g_seg.reshape(-1, nyr)          # (W, nyr) agent code
        f = f_seg.reshape(-1)[:W]
        bi = r // BLOCK
        cols = np.arange(W) // BLOCK
        forest[bi] += np.bincount(cols[f == 1], minlength=nx)[:nx]
        dist = a == 1
        for yi in range(nyr):
            d = dist[:, yi]
            if not d.any():
                continue
            gc = g[:, yi]
            c = cols[d & (gc == 1)]
            if c.size: natural[yi, bi] += np.bincount(c, minlength=nx)[:nx]
            c = cols[d & (gc == 3)]
            if c.size: harvest[yi, bi] += np.bincount(c, minlength=nx)[:nx]
            c = cols[d & ((gc == 2) | (gc == 4))]
            if c.size: other[yi, bi] += np.bincount(c, minlength=nx)[:nx]
        if (r + 1) % 2000 == 0:
            print(f"  row {r+1}/{H}")

    np.savez_compressed(OUT, years=YEARS, natural=natural, harvest=harvest,
                        other=other, forest=forest, block_px=BLOCK, pixel_m=30)
    print(f"\nwrote {OUT}")
    print(f"forest pixels total {forest.sum():,} = {forest.sum()*0.09:,.0f} ha")
    for nm, arr in (("wind/bark beetle complex", natural), ("harvest", harvest), ("fire+mixed", other)):
        print(f"  {nm:26s} {arr.sum():>12,} px = {arr.sum()*0.09:>10,.0f} ha")


if __name__ == "__main__":
    main()
