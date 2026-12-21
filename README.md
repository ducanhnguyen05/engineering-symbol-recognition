# Engineering Symbol Recognition

**Hybrid AI System for Engineering Drawing Recognition** is a CPU-first research prototype for locating and recognizing symbols in technical drawings. It combines native PDF geometry, learned detection and segmentation, and reference matching. It exports candidate boxes in the coordinates of the original drawing.

![Detailed instance segmentation on the Innerscene apartment drawing, with detected candidates, a mask preview and review-only reference evidence](docs/images/detailed-segmentation.png)

Segmentation on the Innerscene apartment sheet using an authorized B17 checkpoint. Try the checkpoint-free Vector demonstration locally. Detection and segmentation require separately authorized research checkpoints. [Model setup](docs/model_setup.md).

## What it does

- Accepts PDF, PNG and JPEG, and preserves source coordinates through adaptive previews, region selection and high-resolution tiled inference.
- Provides selectable native Vector, YOLOv8 detection and YOLOv8 instance segmentation routes, with adjustable PDF resolution and model confidence.
- Compares candidate geometry and, where available, DINOv2 embeddings against a selected reference library. It shows uncertainty and supports abstention.
- Inspects candidate crops, predicted masks and feathered grayscale views, and exports JSON and CSV.

## Architecture

![Independent Python inference engine with three selectable routes and Streamlit and JSON/CSV outputs](docs/images/architecture.svg)

[Architecture and editable diagram](docs/architecture.md).

## Research results

On the historical ELINA benchmark at IoU .50, classical localization reached **32.63% recall**, with **36.74 false candidates per scene**. Learned segmentation averaged **84.04% recall** and **1.92 false candidates per scene** across three seeds. In same-box foreground isolation, the classical, default learned and alternate native learned projections had mask IoUs of **.331**, **.596** and **.615**, respectively. These are historical aggregate results rather than application accuracy measurements. [Evaluation and benchmark context](docs/evaluation.md).

## Public demo branch

The default entrypoint runs live Vector analysis on the built-in PDF samples at 144 DPI. Select a region, inspect geometric reference evidence and download source coordinates. See **Research results** for the approved captures of local detection and segmentation. [Community Cloud settings and verification](STREAMLIT_CLOUD_DEPLOYMENT.md).

```bash
python3.12 -m venv .venv-cloud
. .venv-cloud/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
python -m streamlit run app.py --server.address=127.0.0.1
```

Open `http://127.0.0.1:8501`. Select **Sample A · Native vector drawing**, then **Run analysis**. The electrical samples use review-only reference suggestions.

## Full local application

Linux x86-64 and CPython 3.10 with venv support and the system libraries needed by OpenCV. Install the hash-pinned CPU environment and launch locally:

```bash
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r requirements-local-py310.txt
python -m pip install --no-deps --no-build-isolation .
python -m streamlit run app.py --server.address=127.0.0.1 --server.maxUploadSize=20 -- --local
```

Open `http://127.0.0.1:8501`. Select **Sample A · Native vector drawing**, then **Vector recognition** and **Run analysis**. For a realistic checkpoint-free example use **Electrical · Apartment plan**. The [guide](docs/user_guide.md) covers optional Large mode, unverified Windows and macOS instructions, and the [local Docker recipe](docs/user_guide.md#docker-recipe-for-local-evaluation). Docker runtime testing remains pending.

## Model availability

Vector relies on native drawing geometry and can inspect a supplied reference gallery. Raster detection requires **A17**. Raster segmentation requires **B17**, with official **DINOv2 ViT-S/14** for visual reference retrieval. Configure `ESR_MODEL_DIR` to an authorized directory outside this repository. [Exact files and hashes](docs/model_setup.md).

## Full local test suite

Run in the Python 3.10 environment above.

```bash
python -B -m unittest discover -s tests -v
```

The verified Linux CPU build passed **25 tests** with authorized checkpoints and **24 with one expected learned-test skip** without them. The loopback Chromium suite verifies uploads, regions, configuration, masks, exports and session isolation. See [verification commands](docs/verification.md).

## Limitations and future work

The current electrical gallery is review-only. The app can miss symbols or propose drawing geometry, and dense runs can hit output caps. Application results do not establish independently verified Finnish electrical accuracy or electrical quantities. Future research focuses on independent Finnish validation and better recognition of fine symbol details. [Limits](docs/limitations.md).

## Attribution and licensing

Application source is available under [AGPL-3.0](LICENSE). The Innerscene E-101 house plan, apartment sheet and reference artwork use CC0 1.0. Vendored DINOv2 uses Meta’s Apache-2.0 license. [Third-party notices](THIRD_PARTY_NOTICES.md) · [Asset attribution](docs/third_party_assets.md).
