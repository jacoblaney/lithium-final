"""Download one Sentinel-2 RGB crop for each brine / evaporation pond site.

Input:  data/mining_area_data.gpkg (see data/README.md)
Output: data/brine_images/brine_site_<tile_id>.png and metadata.csv

Run `python -m src.preprocess` from the repository root (needs internet).
The crops keep their native size. They are not yet the 224x224 padded images
that the analysis reads from data/images/.
"""

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import planetary_computer
import pystac
import stackstac

ROOT = Path(__file__).resolve().parents[1]
GPKG_FILE = ROOT / "data" / "mining_area_data.gpkg"
OUTPUT_DIR = ROOT / "data" / "brine_images"

PADDING_METERS = 500  # margin around each mine polygon
RESOLUTION = 10  # meters per pixel
STAC_ITEMS_URL = (
    "https://planetarycomputer.microsoft.com/api/stac/v1/"
    "collections/sentinel-2-l2a/items/"
)
# Checked in this order; the first usable geometry for a site wins.
POLYGON_LAYERS = ["preferred_polygons", "maus_polygons", "tang_polygons"]


def load_brine_sites():
    tiles = gpd.read_file(GPKG_FILE, layer="tiles")
    is_brine = tiles["minetype1"].str.contains(
        "brine|evaporation", case=False, na=False
    ) | tiles["minetype2"].str.contains("brine|evaporation", case=False, na=False)
    return tiles[is_brine].copy()


def load_polygons():
    """Map tile_id to (geometry, source layer), in latitude/longitude."""
    lookup = {}
    for layer in POLYGON_LAYERS:
        gdf = gpd.read_file(GPKG_FILE, layer=layer)
        if gdf.crs is None:
            raise ValueError(f"{layer} has no CRS defined.")
        gdf = gdf.to_crs("EPSG:4326")

        for _, row in gdf.iterrows():
            tile_id = str(row["tile_id"])
            geom = row.geometry
            if tile_id in lookup or geom is None or geom.is_empty:
                continue
            if not geom.is_valid:
                geom = geom.buffer(0)  # repair self-intersections
            if geom is None or geom.is_empty:
                continue
            lookup[tile_id] = (geom, layer)
    return lookup


def stretch_to_rgb(raw):
    """Scale each band separately from its 2nd-98th percentile to 0-1."""
    rgb = np.zeros(raw.shape, dtype=np.float32)
    for band in range(3):
        channel = raw[:, :, band]
        valid_pixels = channel[np.isfinite(channel)]
        if len(valid_pixels) == 0:
            raise ValueError("Image contains no valid pixels.")
        low, high = np.percentile(valid_pixels, [2, 98])
        if high <= low:
            raise ValueError("Invalid image contrast.")
        rgb[:, :, band] = np.clip((channel - low) / (high - low), 0, 1)
    return np.nan_to_num(rgb)


def download_crop(scene_id, geometry):
    """Return the RGB crop around one polygon and the scene's timestamp."""
    item = planetary_computer.sign(pystac.read_file(STAC_ITEMS_URL + scene_id))
    epsg = int(item.properties["proj:code"].split(":")[-1])

    mine = gpd.GeoDataFrame(geometry=[geometry], crs="EPSG:4326").to_crs(epsg=epsg)
    xmin, ymin, xmax, ymax = mine.total_bounds
    bounds = [
        xmin - PADDING_METERS,
        ymin - PADDING_METERS,
        xmax + PADDING_METERS,
        ymax + PADDING_METERS,
    ]

    stack = stackstac.stack(
        item,
        assets=["B04", "B03", "B02"],  # red, green, blue
        resolution=RESOLUTION,
        epsg=epsg,
        bounds=bounds,
        dtype="float32",
        chunksize=512,
    )
    stack = stack.squeeze("time", drop=True).compute()
    rgb = stretch_to_rgb(stack.values.transpose(1, 2, 0))
    return rgb, item.properties.get("datetime")


def main() -> None:
    if not GPKG_FILE.exists():
        raise FileNotFoundError(f"Missing {GPKG_FILE}. See data/README.md.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sites = load_brine_sites()
    polygons = load_polygons()
    has_polygon = sites["tile_id"].astype(str).isin(polygons)
    print(f"Brine sites: {len(sites)}, with polygons: {has_polygon.sum()}")

    results = []
    for _, site in sites[has_polygon].iterrows():
        tile_id = site["tile_id"]
        scene_id = site["s2_tile_id"]
        geometry, source = polygons[str(tile_id)]
        print("Processing tile:", tile_id)

        # One failed download should not stop the rest.
        try:
            rgb, acquired = download_crop(scene_id, geometry)
            image_path = OUTPUT_DIR / f"brine_site_{tile_id}.png"
            plt.imsave(image_path, rgb)
            results.append({
                "tile_id": tile_id,
                "minetype1": site["minetype1"],
                "minetype2": site["minetype2"],
                "polygon_source": source,
                "scene_id": scene_id,
                "acquisition_date": acquired,
                "image_path": image_path.relative_to(ROOT).as_posix(),
                "longitude": geometry.centroid.x,
                "latitude": geometry.centroid.y,
                "status": "success",
            })
        except Exception as error:
            print("FAILED:", tile_id, "|", error)
            results.append({
                "tile_id": tile_id,
                "scene_id": scene_id,
                "status": "failed",
                "error": str(error),
            })

    for _, site in sites[~has_polygon].iterrows():
        results.append({
            "tile_id": site["tile_id"],
            "minetype1": site["minetype1"],
            "minetype2": site["minetype2"],
            "status": "skipped: no usable polygon",
        })

    table = pd.DataFrame(results)
    table.to_csv(OUTPUT_DIR / "metadata.csv", index=False)
    print(table["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
