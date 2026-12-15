# Architecture

![Data flow through the selectable inference routes](images/architecture.svg)

[Editable Mermaid diagram](images/architecture.mmd) · [Outlined vector rendering](images/architecture.svg)

The SVG lettering is outlined using DejaVu Sans so the diagram renders on systems without fonts installed. [Font attribution](https://dejavu-fonts.github.io/License.html).

The application and CLI invoke the same standalone Python engine. Streamlit supplies document input, page and region controls, workload estimates, and the result viewer. The inference package requires no Streamlit import. The three routes are selected independently for each analysis.

| Route | Proposal evidence | Candidate/reference evidence |
| --- | --- | --- |
| Vector | Native PDF geometry, bounded compact path proposals | Local high-resolution geometry matching, when a gallery is selected |
| Raster detection | A17 one-class YOLOv8n on overlapping source-grid tiles | Original candidate crops and geometric matching |
| Raster segmentation | B17 one-class YOLOv8n-seg, tile-local restoration and fractional mask projection | Feathered grayscale crops, optional DINOv2 retrieval, and geometric reranking |

PDF analysis uses unrotated crop-relative points and additionally exports native PDF user-space boxes. Raster sources use original pixels. Preview and analysis resolutions are separate. Fixed tile ownership and page-level suppression preserve original offsets. Mask patches are stored within selected candidate regions to bound memory.

Processing profiles control input dimensions, selected grid size, tile count, candidate count and native complexity. The opt-in Linux Large drawing worker adds a hard wall deadline, per-process limits, temporary storage and cancellation. The Standard path keeps its cooperative deadline. See [limitations](limitations.md).
