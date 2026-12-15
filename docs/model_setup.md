# Local model setup

Vector analysis works without trained checkpoints. Choose the native-vector sample for an installation check or an Innerscene sheet with the review-only electrical gallery. An image-only PDF or raster upload requires a learned route.

| Filename | Role | Expected SHA-256 |
| --- | --- | --- |
| `A17.pt` | Authorized one-class stock-initialized YOLOv8n detection snapshot, 12,200,042 bytes | `6958998992886ce5164679937d7370ed639760e89a76c7608d9bbe35cc0a438e` |
| `B17.pt` | Authorized one-class YOLOv8n-seg segmentation snapshot, 13,233,372 bytes | `b0c90b50258ecc1a2103f1ff985835408862d2f8c9e020329eead85f681b8131` |
| `dinov2_vits14_pretrain.pth` | Official DINOv2 ViT-S/14 LVD-142M with no registers, 88,283,115 bytes | `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9` |

A17 and B17 are private raw final checkpoint dictionaries with a compatible Ultralytics 8.4.21 YAML and one-class tensor state. Only authorized users may supply the exact original snapshots. The engine first checks size and SHA-256 and then loads the tensor state strictly, on CPU, using PyTorch `weights_only=True`. The app takes no model uploads and offers no automatic checkpoint substitution.

Set the directory outside this checkout:

```bash
export ESR_MODEL_DIR=/path/to/authorized-models
python -m engineering_symbol_recognition --availability
```

On PowerShell, use `$env:ESR_MODEL_DIR = 'C:\path\to\authorized-models'`. Availability probes file presence and expected size. Integrity is checked on actual load. Detection and segmentation enable independently. B17 masks are available without DINOv2. DINOv2 supplies the visual ranking for the segmentation/reference route. A17 uses geometric matching when a compatible reference library is selected.

## Explicit official encoder setup

```bash
python scripts/setup_dinov2.py /path/to/authorized-models
```

This opt-in command verifies the exact byte count and hash before moving the temporary download into place, or verifies a previously provisioned file. Normal analysis uses local files. The [official checkpoint](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) and [pinned Meta source revision](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) are Apache-2.0 upstream. The vendored source license is under `src/engineering_symbol_recognition/_dinov2/LICENSE`.

The demo uses feathered grayscale crops, 112 px square framing with a 4 px margin, RGB conversion and ImageNet mean and standard deviation. It extracts L2-normalized CLS embeddings and reranks the top visual references by geometric evidence. See [model manifest](../configs/model_manifest.json).

The validated Linux x86-64 runtime runs CPU FP32 with four Torch threads. Allow around 1 GiB for typical learned examples and at least 3 GiB available for the measured large-image workflow. System and concurrent-process requirements vary. The Linux Large worker separately caps address space, with 10 GiB available to its virtual mappings.
