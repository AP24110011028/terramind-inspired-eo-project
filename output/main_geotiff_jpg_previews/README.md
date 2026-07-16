# Main GeoTIFF JPG Previews

This folder contains a small set of JPG preview images created from selected representative Sen1Floods11 GeoTIFF samples.

## Important Notes

- The original dataset files are GeoTIFF `.tif` satellite raster files.
- GeoTIFF files may look binary, blank, or unsupported in VS Code because they are not normal text files and often contain multi-band geospatial raster data.
- Only selected representative samples were converted to JPG for visualization and explanation/demo.
- The remaining dataset is intentionally kept in the original `.tif` format.
- Actual model processing still uses the original GeoTIFF files from `sen1floods11_v1.1/data/`.
- JPG previews are only for visual explanation/demo to sir and should not replace the original training/evaluation data.

## Selected Tiles

| Tile number | Tile ID |
|---|---|
| tile_01 | Ghana_313799 |
| tile_02 | Ghana_1078550 |
| tile_03 | Ghana_97059 |

## Preview Types

For each selected tile, the preview set includes:

- Sentinel-1 radar grayscale JPG
- Sentinel-2 RGB JPG using B4/B3/B2-style visualization
- JRC water mask JPG
- Flood label/mask JPG
- NDVI JPG computed from Sentinel-2 red and NIR bands
- One combined comparison JPG showing the main preview panels together

## Index

The file `conversion_index.csv` records every preview, the source GeoTIFF path, output JPG path, source band count, image size, and conversion status.
