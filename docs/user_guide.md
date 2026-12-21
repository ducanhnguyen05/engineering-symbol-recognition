# Local demo guide

Run the app on loopback. Select **Sample A · Native vector drawing** or **Electrical · Apartment plan**, leave **Vector recognition** selected, then choose **Run analysis**. The inspector shows the candidate crop, applicable evidence and source coordinates. Download JSON or CSV from the result view. On a scan or an image-only PDF, choose a learned route if the required local model is available. [Model setup](model_setup.md).

On an upload, the overview displays the active file and selected page. The default gallery is **No reference recognition**. The electrical library provides graphical suggestions for review. Choose **Selected region** to draw a rectangle or enter source coordinates numerically. Clear the selection or return to **Entire page** to reset. For a PDF, higher DPI is offered only where the estimate fits the selected profile. On an image, native pixel dimensions determine the grid.

Keep confidence .05 to reproduce the historical learned operating point. Higher thresholds are exploratory and can discard genuine symbols. Saturation filtering can suppress gray geometry, with a separate preview for inspection. Adjusting analysis settings invalidates a prior result. Changing only display overlays leaves the current result available. Candidate decisions can be accepted, uncertain, unknown or unevaluated. Only the original abstract vector fixture has the fixed authored acceptance calibration.

## Expanded local mode on Linux

```bash
ESR_ENABLE_LARGE=1 python -m streamlit run app.py --server.address=127.0.0.1 --server.maxUploadSize=40 -- --local
```

Select **Large drawing** in the sidebar. It runs one bounded worker at a time and shows progress and a cancel action. For large input, begin with a small region. The Docker recipe uses Standard because the process binds to the container interface and Large checks the app's bind address.

## CPU installation on other platforms

The Linux x86-64 hash lock uses platform-specific wheels. Windows and macOS instructions below are recipes for Standard mode, with no clean-platform verification in this release. They keep the direct dependency versions pinned through the package extras. Their transitive dependencies do not use the Linux hash lock.

Windows PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install '.[app,raster]'
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.maxUploadSize=20 -- --local
```

macOS, when the platform has wheels for the pinned versions:

```bash
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install '.[app,raster]'
python -m streamlit run app.py --server.address=127.0.0.1 --server.maxUploadSize=20 -- --local
```

For a checkpoint-free install using only the app and vector dependencies, use `.[app]`. The full regression suite uses the raster dependency group for projection and tiling checks. On Linux use the pinned lock in the README. [Official PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/#v271).

## Docker recipe for local evaluation

From the repository root:

```bash
docker build --platform linux/amd64 -t engineering-symbol-recognition:0.1.0 .
docker run --rm --read-only --tmpfs /tmp:rw,size=512m,mode=1777 \
  -p 127.0.0.1:8501:8501 engineering-symbol-recognition:0.1.0
```

For authorized local learned inference, make the model files readable by container UID 10001 and mount only their directory:

```bash
docker run --rm --read-only --tmpfs /tmp:rw,size=512m,mode=1777 \
  --mount "type=bind,source=$ESR_MODEL_DIR,target=/models,readonly" -e ESR_MODEL_DIR=/models \
  -p 127.0.0.1:8501:8501 engineering-symbol-recognition:0.1.0
```

The example binds the host port to loopback. The image is a local recipe, pending a Docker build and smoke test.
