# Research evaluation

The results below summarize six milestones spanning the completed scientific work through Phase 16. These are historical research aggregates. The standalone app reuses selected methods and is evaluated separately for engineering behavior.

## 1. Small symbols and domain differences

Whole-page resizing can erase small symbols, and a synthetic training distribution can differ substantially from real electrical drawings. Native PDF paths offer complementary evidence where drawings contain usable geometry. Tiling and local crops preserve detail during raster processing.

## 2. Generic localization and foreground isolation

Historical ELINA benchmarking used IoU .50 and the same frozen comparison. The learned segmentation values below are means across three seeds.

| Method | Localization recall | False candidates per scene |
| --- | ---: | ---: |
| Classical | 32.63% | 36.74 |
| Learned segmentation | 84.04% | 1.92 |

Same-box foreground isolation gave mask IoUs of .331 for classical isolation, .596 for default learned projection, and .615 for the alternate native learned projection. These results measure generic symbol localization and foreground isolation.

## 3. Information-preserving recognition

Binary occupancy views can erase distinctive internal marks. Feathered grayscale crops retain source intensity within the foreground. Frozen MobileNetV3 and DINOv2 descriptors supply visual similarity, and geometric verification supplies additional evidence after retrieval. The historical 400-reference gallery measured **505/2,017** first-ranked localized targets for Phase 15 MobileNetV3 and **516/2,017** for Phase 16 DINOv2 on the same exposures. The paired difference remains uncertain. MobileNetV3 is part of the research comparison.

## 4. Selective recognition

The Phase 15 historical fixed-gallery segmentation hybrid yielded **12 true positives, 19 false positives, and 132 false negatives**, with **38.7% precision** and **8.3% recall** at the frozen validation policy. Retrieval measures how candidates rank once localized. End-to-end accepted recognition includes missed localizations and abstentions. The low end-to-end recall is a material limitation.

## 5. Electrical-domain development

The IPVBA-ELEC audit covered **51 byte-unique drawings**, **4,289 publisher polygons**, and **19 publisher labels**. With supplied symbol locations, the development diagnostic ranked **896/1,239** publisher labels first. Drawing groups were provisional and coordinates were supplied. This is a known-location recognition diagnostic. [IPVBA-ELEC deposit](https://ri.conicet.gov.ar/handle/11336/260283).

## 6. Standalone application engineering

The standalone release preserved archived paired prediction and fractional-mask controls, and verifies original-coordinate reconstruction, bounded high-resolution tiling, interactive regions, and local worker timeout and cancellation. Its CPU smoke, export parity and Chromium checks evaluate app behavior. [Verification commands](verification.md).

## Training summary

Two one-class YOLO arms used official YOLOv8n and YOLOv8n-seg stock initialization for generic symbol localization. The paired study used 600 ELINA training scenes with 6,000 placements, a frozen 40-scene validation split and an 80-scene historical test split. A separately reserved confirmation split stayed outside scoring. Each arm ran with seeds 17, 29 and 61, completing six main models with 1,500 optimizer updates each. Separate fitting gates preceded the main runs. Main settings included FP32 640 px inputs, batch eight, AdamW, fixed cosine scheduling, and paired sample order. The v0.1.0 uses the matched seed-17 pair as the first predeclared seed, with original-coordinate and mask parity already checked. This repository provides method provenance and can use the fixed checkpoints when supplied by authorized local users. Exact retraining additionally needs the restricted split manifests, data, training code and environment. [ELINA deposit](https://doi.org/10.5281/zenodo.16749425).

## Application performance

[Separate engineering benchmarks](performance.md) report measurements on a repeatable CC0-derived engineering workload.
