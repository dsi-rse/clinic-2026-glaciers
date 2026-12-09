# `boundary_box/`: where the bounding boxes come from

The pipeline works on the tiles inside a **bounding box**, a rectangle given in km with the option
`--region X_MIN Y_MIN X_MAX Y_MAX` (EPSG:3031, Antarctic polar stereographic). The box is not
calculated by the pipeline: it is an input. Each ice shelf has its own folder that explains how its
box was obtained. The two processes are separate.

| Ice shelf | Folder | How the box was obtained | `--region` (km) |
| --- | --- | --- | --- |
| Pine Island | [`pine_island/`](pine_island/README.md) | The outline of the ice shelf was drawn in QGIS, and the box is its extent (a script reproduces it). | `-1686.068 -362.187 -1561.229 -255.680` |
| Amery | [`amery/`](amery/README.md) | The box was drawn by eye in QGIS on a mosaic of the July 2026 frames (`scripts/make_mosaic.py` makes the mosaic). | `1989.355 644.7 2218.703 771.01` |

Each folder has its own README with the steps, the files and the result.
