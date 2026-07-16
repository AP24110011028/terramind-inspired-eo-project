# Water JPG Preview Dataset

This folder contains JPG preview images derived from selected representative Sen1Floods11 water/flood GeoTIFF mask files.

Important:

- The original files remain GeoTIFF `.tif` files under `sen1floods11_v1.1/data/JRCWaterHand/`, `sen1floods11_v1.1/data/LabelHand/`, and `sen1floods11_v1.1/data/S1OtsuLabelHand/`.
- These JPG files are only preview copies for explanation/demo.
- Actual model processing should continue to use the original GeoTIFF files.
- The previews include JRC water masks, flood label masks, and Sentinel-1 Otsu water masks.
- Only representative tiles were converted; the full dataset was not converted.

Selected tiles:

- tile_01: Ghana_313799
- tile_02: Ghana_1078550
- tile_03: Ghana_97059
- tile_04: Ghana_359826
- tile_05: Ghana_319168

See `conversion_index.csv` for the original `.tif` source path, JPG output path, band count, size, and conversion status.
