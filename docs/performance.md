# Application performance

This CPU workload is separate from the historical research metrics in [evaluation](evaluation.md). The standalone browser suite generates a **193.6 megapixel** synthetic page from repeated placements of the CC0 Innerscene apartment drawing. The Large worker used an AMD EPYC 9335 Linux x86-64 host with four Torch CPU threads and a 640-pixel tile size at 512-pixel stride.

Both native raster routes planned **759 tiles**. They processed **300** with the model and skipped **459** that were exactly uniform.

| Route | Engine time | Peak process RSS | Output |
| --- | ---: | ---: | --- |
| Detection | 18.38 s | 1,695 MiB | Capped at 300 candidates |
| Segmentation | 20.02 s | 1,799 MiB | 279 candidates |

Engine timings exclude some worker launch and transfer overhead. The workload describes compute and coverage. It has no detection ground truth, so complete tile coverage does not establish complete detection. [Standalone verification commands](verification.md).
