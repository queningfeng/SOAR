# SOAR

**A Unified Generative Framework for Spatial Omics Atlases Through 3D and Spatiotemporal Reconstruction**

SOAR generates cell positions, molecular profiles and cell types along tissue depth or time.
The two tasks share a model design and learn separate parameters.

| Task | Observations at generation | Population size |
| --- | --- | --- |
| [3D reconstruction](spatial/generation.py) | Two sections bracketing a depth | Interpolated counts, uniform sampling within each side |
| [Temporal reconstruction and forecasting](temporal/generation.py) | One source population | Integrated mass, followed by residual resampling |

This repository presents the method as Python modules operating on in-memory arrays and tensors.
It includes the shared model, task-specific loss and generation functions, and configuration values.
Image features, fitted parameters, measurements and normalization statistics are external inputs.
The evaluation functions compare generated and measured populations.

## Python environment

Use Python 3.10. The modules were checked with Python 3.10.20 on CPU.
Install the [pinned dependencies](requirements.txt) in a virtual environment
and import the modules from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Source map

| Component | Implementation |
| --- | --- |
| Molecular trend groups and codec | [Group construction](shared/gene_modules.py) · [Module attention](shared/molecular_encoder.py) |
| Cross-modal alignment and pairing | [Contrastive projection](shared/contrastive.py) · [UOT](shared/uot.py) |
| Joint dynamics | [Radius graph](shared/radius_graph.py) · [Velocity and score](shared/dynamics.py) · [AdaLN-Zero](shared/conditioning.py) |
| Learning | [Stochastic bridge](shared/stochastic_bridge.py) · [Losses](shared/losses.py) · [Time-dependent mass](shared/mass_variation.py) |
| Generation | [SDE](shared/sde.py) · [Spatial correction](spatial/dmsc.py) |
| Evaluation | [Spatial metrics](evaluation/spatial.py) · [Temporal metrics](evaluation/temporal.py) |
| Parameters | [Shared](config.json) · [Spatial](spatial/config.json) · [Temporal](temporal/config.json) |

SOAR is distributed under [GPL-3.0-only](LICENSE).
