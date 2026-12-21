# Streamlit Community Cloud deployment

Verified locally on 2026-12-21 UTC from the branch based on v0.1.0 at `eef37b2d94b0e80521c3fadff297cbff67739316`.

## Deployment settings

| Setting | Value |
| --- | --- |
| Repository | `ducanhnguyen05/engineering-symbol-recognition` |
| Branch | `streamlit-cloud` |
| Main file | `app.py` |
| Python | **3.12** in **Advanced settings** |
| Secrets | None required |
| Script arguments | Leave empty |
| App URL | Use an available subdomain. Reuse `engineering-symbol-recognition` once the existing app releases it. |

In Community Cloud, choose **Create app**, enter the repository, branch and file, then choose Python 3.12 before deploying. An existing app’s Python version is selected at creation and requires redeployment to change. You can verify the new branch on an available subdomain before deciding whether to reuse the existing address. [Deploy on Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Change a deployed app’s Python version](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python).

## Dependencies and runtime

| Direct dependency | Verified version | Use |
| --- | --- | --- |
| Streamlit | 1.68.0 | UI, session state, download handling and region component |
| NumPy | 2.5.5 | Image arrays and geometric operations |
| OpenCV Python Headless | 4.14.0.94 | Image operations and reference matching without desktop GUI libraries |
| Pillow | 13.0.0 | Drawing previews and candidate views |
| PyMuPDF Lite | 2.3, bundled MuPDF 1.28.7 | Native PDF geometry and rendering |

[The root requirements file](requirements.txt) supplies these five direct dependencies. PyMuPDF Lite provides the PDF APIs used by Vector without the full distribution’s ML layout stack. The OpenCV build reported `GUI: NONE`, and its shared library resolved without Qt, GTK or OpenGL on the verified Linux host. The environment had one OpenCV distribution. PyTorch, Torchvision, Ultralytics, THOP, ONNX Runtime and the DINOv2 runtime are absent. Raster and embedding imports are reached only through the learned paths, which the public entrypoint leaves unavailable. [Community Cloud dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies) · [OpenCV headless wheel](https://pypi.org/project/opencv-python-headless/4.14.0.94/) · [PyMuPDF Lite](https://github.com/pymupdf/PyMuPDF/blob/main/README-lite.md).

`app.py` loads the engine directly from the checkout’s `src` directory. Community Cloud only installs `requirements.txt`. The branch retains [the byte-identical Python 3.10 hash lock](requirements-local-py310.txt) and the original local package metadata for the full native application. The two environments use separate OpenCV and PDF distributions. The full local workflow uses explicitly supplied model files and the documented `--local` argument from a trusted process. [Local instructions](README.md#full-local-application).

## Public controls

The server runs Standard Vector at 144 DPI on the first-party diagnostic and two CC0 Innerscene samples. Visitors can choose a built-in drawing, drag or enter a region, inspect geometric reference evidence and download JSON and CSV. The processing path always selects a server-side sample and an included reference gallery. The public UI excludes the uploader, Large profile, higher DPI and color filter, and does not consult the model directory. Streamlit’s upload size is zero and its WebSocket message limit is 16 MB. CORS and XSRF protections stay enabled and telemetry is disabled. Streamlit manages the listener address and port in Community Cloud.

The research page includes the approved detection and segmentation captures and preserves the original review labels. The active UI links to the AGPL-3.0 source. The vendored Apache-2.0 DINOv2 source and the CC0 asset and upstream notices retain their terms. Model binaries are neither included nor provisioned by this branch. [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md).

## Verification

A fresh CPython 3.12.16 Linux x86-64 environment installed wheels from the branch’s requirements and passed `pip check`. A separate uv resolution passed as well. The Streamlit process ran under a Linux filesystem allowlist containing the checkout, the isolated runtime, system files and dedicated scratch. A read probe to the private research workspace was denied. Package inspection confirmed that the environment contained no installed copy of the project. The app launched directly from the checkout with no `PYTHONPATH` override.

- **Engine.** Thirteen applicable drawing and Vector regression tests passed. A17 and B17 raised their specific missing-checkpoint errors from the engine and DINOv2 availability was false without any learned imports. Raster algorithm tests and the invalid-checkpoint case use the full local stack. The Python 3.10 suite passed 24 cases with one expected learned integration skip.
- **Chromium.** Verified health and startup, fixed public controls even with the Large environment flag set, all three native drawings, interactive region drag, geometric references, both downloads, local model requirements, research results, both full-local captures, and zero external page requests. The Python 3.10 checkpoint-free browser check also passed when launched in the explicitly local mode.
- **Streamlit process memory.** The pip-installed environment recorded 53.7 MiB RSS at startup, 292.0 MiB peak and 278.3 MiB after the three-sample browser run. The same browser checks also passed from a fresh GitHub clone with a separately uv-installed environment, recording 59.7 MiB at startup, 379.3 MiB peak and 372.1 MiB after the run. The two environments resolved identical package versions. Linux `VmRSS` and `VmHWM` measured the app process only. Each run used one session on the verification host.

### Vector parity against v0.1.0

| Drawing | Full page candidates | Fixed region candidates |
| --- | ---: | ---: |
| Authored diagnostic | 20 | 20 |
| E-101 house plan | 15 | 13 |
| Apartment plan | 38 | 12 |

Compared JSON and CSV against the tagged application under the verified Python 3.10 lock. With identical regions, all six runs matched on candidate IDs, original PDF and native coordinate boxes, reference order and decisions. The authored diagnostic matched after removing elapsed fields. Electrical outputs also had small differences in normalized cross-correlation and score margins, up to `1.20 × 10⁻⁷`. The interactive drag comparison with the archived verified browser result shifted the rectangle and two clipped candidate edges by at most `0.00002` PDF points, with the same 20 candidates and the same decisions.

### Reproduce the local smoke

```bash
python3.12 -m venv .venv-cloud
. .venv-cloud/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8502
```

Open `http://127.0.0.1:8502`, select a sample and choose **Run analysis**. The browser harness uses Playwright and Chromium as test-only dependencies. Run it from a second shell with the environment active and the system Chromium libraries available.

```bash
python -m pip install playwright==1.55.0
python -m playwright install chromium
PYTHONPATH=src python -B tests/browser_streamlit_cloud.py --out "$(mktemp -d)"
```

## Remaining verification

Community Cloud build logs, startup, public URL access and service memory remain to be verified on the actual deployment. The public demo supports only bundled PDF samples and live Vector analysis. Electrical suggestions remain review-only. Learned inference and arbitrary drawing intake are available in the separately configured local workflow. Docker runtime was outside this verification.
