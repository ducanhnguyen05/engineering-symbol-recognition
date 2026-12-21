# Verification commands

Use Linux x86-64 with [the Python 3.10 CPU lock](../requirements-local-py310.txt) and a fresh environment. See the [deployment guide](../STREAMLIT_CLOUD_DEPLOYMENT.md) for the public demo checks. The full engine suite uses the pinned raster libraries even when private weights are absent. Run it twice:

```bash
env -u ESR_MODEL_DIR python -B -m unittest discover -s tests -v
ESR_MODEL_DIR=/path/to/authorized-models python -B -m unittest discover -s tests -v
```

For the browser tests, install the separate browser lock and Chromium. Start two local servers in separate terminals. The model-enabled one uses explicit Large mode on 8501, and the checkpoint-free one uses Standard on 8502.

```bash
python -m pip install --require-hashes -r requirements-browser.txt
python -m playwright install chromium
ESR_ENABLE_LARGE=1 ESR_MODEL_DIR=/path/to/authorized-models \
  python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501 --server.maxUploadSize=40 -- --local
env -u ESR_ENABLE_LARGE -u ESR_MODEL_DIR \
  python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8502 --server.maxUploadSize=20 -- --local
```

Run browser checks from the repository root and keep generated evidence out of the checkout:

```bash
out="$(mktemp -d)"
python -B tests/browser_check.py --out "$out/baseline"
python -B tests/browser_no_models_roi.py --out "$out/no-model-roi"
python -B tests/browser_electrical.py --out "$out/electrical"
python -B tests/browser_layout.py --out "$out/layout"
python -B tests/browser_cp32.py --out "$out/expanded"
```

The electrical and expanded tests create temporary controls from the included authored or CC0 drawings. Engine and browser tests do not require customer documents, research caches or a GPU.
