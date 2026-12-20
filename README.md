# SOAR: A Unified Generative Framework for 3D and Spatiotemporal Reconstruction of Spatial Omics

SOAR learns how cell positions and molecular states change with tissue depth or time.
Both tasks use a 26-dimensional joint state and separately fitted parameters.

| Task | Generation inputs | Cell count and expression |
| --- | --- | --- |
| [3D reconstruction](spatial/generation.py) | Two flanking sections | Interpolated counts, uniform sampling without replacement on each side, residual decoding |
| [Temporal interpolation](temporal/generation.py) | Preceding population and optional flanking image grids | Integrated mass, residual resampling, direct decoding |
| [Temporal extrapolation](temporal/generation.py) | Last observed population | Same mass and decoding rules, with morphology correction disabled |

## Python environment

Use Python 3.10. Install the [dependencies](requirements.txt) in a virtual environment
and import the modules from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Model interfaces

Use training observations alone for channel selection, normalization, molecular grouping and
the shared evaluation basis. Map knots and queries with [normalize_axis](shared/radius_graph.py).
For held-out interpolation, exclude 5 DPI in ARTISTA or E10.5 in MOSTA. For forecasting,
exclude 20 DPI or E13.5 respectively. The extrapolation query then exceeds 1.

- **DMM** clusters cell-type-specific rates of change into 32 modules for 2,000 genes or
  5 modules for the 25-channel IMC panel. Call the codec's `training_loss` on standardized
  profiles, then `freeze` it and standardize its 24 latent dimensions.
- **MGF** uses externally computed UNI or uniDINO features. The contrastive sampler receives
  a section, a random generator and the batch size. It returns descriptors, validity,
  molecular latents, image coordinates and the minimum separation for negatives.
- **Dynamics** use [training_batches](shared/losses.py) to sample adjacent observations.
  Pass the returned `itr_weight` to subsequent updates. Depth uses bidirectional count
  supervision. Time uses a forward count constraint and UOT row support as a proxy for relative mass.
- **DMC** uses reciprocal matches between two observed image grids. Supply the physical
  gap and length scale in µm for depth or days for time, and the maximum shift in µm.
  Grid centers and graph positions use the same physical XY frame. Pass the DMC object
  as `correction` for Open-ST and ARTISTA interpolation. Omit it for IMC, MOSTA and forecasts.
  No target image is required.

## Source map

| Component | Implementation |
| --- | --- |
| DMM | [Grouping](shared/gene_modules.py) · [Encoder and decoder](shared/molecular_encoder.py) |
| MGF and pairing | [Contrastive alignment](shared/contrastive.py) · [UOT](shared/uot.py) |
| Joint dynamics | [Neighborhoods and ITR pairs](shared/radius_graph.py) · [NMP and fields](shared/dynamics.py) · [AdaLN-Zero](shared/conditioning.py) |
| Learning | [Bridge](shared/stochastic_bridge.py) · [Losses and ITR](shared/losses.py) · [Mass](shared/mass_variation.py) · [Depth](spatial/training.py) · [Time](temporal/training.py) |
| Generation | [SDE](shared/sde.py) · [DMC](shared/dmc.py) |
| Evaluation | [Spatial metrics](evaluation/spatial.py) · [Temporal basis and metrics](evaluation/temporal.py) |
| Parameters | [Shared](config.json) · [Spatial](spatial/config.json) · [Temporal](temporal/config.json) |

SOAR is distributed under [GPL-3.0-only](LICENSE).
