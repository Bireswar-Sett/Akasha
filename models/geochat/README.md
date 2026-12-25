---
title: GeoChat
emoji: 🔥
colorFrom: pink
colorTo: blue
sdk: gradio
sdk_version: 6.26.0
python_version: '3.12'
app_file: app.py
pinned: false
license: gpl-3.0
short_description: Geochat inferencing for stattelite data
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

## Image inputs

The Gradio image input uses a filepath-based upload so TIFF and GeoTIFF files
bypass Gradio's generic PIL preprocessing. Rasterio converts supported
scientific rasters into a PIL RGB visualization before the existing GeoChat
processor and model run.

PNG and JPEG inputs are decoded as RGB with Pillow. Multiband GeoTIFFs must
have three bands or explicit RGB color interpretation; ambiguous band layouts
are rejected instead of being mapped silently.

SAR observations use two files, `VV.tiff` and `VH.tiff`. Rasterio reads both
arrays and creates the visual representation:

```text
R = normalized(VV)
G = normalized(VH)
B = normalized((VV + VH) / 2)
```

Percentile normalization is for visualization only; the pseudo-RGB is not the
authoritative scientific raster. The GeoChat model and GPU inference path are
unchanged.
