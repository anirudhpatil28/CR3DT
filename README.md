# CR3DT — Camera–RADAR 3D Detection and Tracking

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-nuScenes-blue)

Reproduction and experimental enhancement of **CR3DT**, a camera–radar sensor fusion architecture for autonomous driving. This project investigates learnable alternatives to conventional feature concatenation in Bird’s-Eye-View (BEV) space, with the objective of improving multimodal 3D perception without relying on LiDAR.

Developed as part of **Internet of Things (EEE F411), BITS Pilani**.

## Results at a glance

| Model | mAP | NDS | Status |
| --- | ---: | ---: | --- |
| Original CR3DT (pretrained baseline) | 35.1% | 45.6% | Reproduced |
| Gated Fusion | 0.93% | — | Three-epoch training validation |
| Learnable Radar Adapter | — | — | 12-epoch fine-tuning configured; ongoing at report date |

Baseline inference throughput: approximately **11 FPS**, as reported in the project evaluation.

> The gated model's short training run validates implementation feasibility, not improved detection accuracy. The radar adapter has no final reported metrics. Tracking-specific metrics were not reported.

## Overview

Camera images provide rich semantic information but have limitations in depth estimation. Automotive radar provides range and velocity measurements and is robust to adverse weather, but its returns are sparse and noisy. CR3DT combines these complementary modalities in a shared BEV representation.

This project focuses on two limitations of direct concatenation:

- **Reliability variance:** sensor usefulness changes across spatial locations and environmental conditions.
- **Semantic gap:** learned camera representations and radar measurements have different feature characteristics.

## Architecture

```mermaid
flowchart TD
    A[Six surround-view camera images] --> B[ResNet-50 backbone]
    B --> C[Lift-Splat-Shoot]
    C --> D[Camera BEV: 64 channels]
    E[Radar points and past sweeps] --> F[Voxelization and pillar encoding]
    F --> G[Radar BEV: 18 channels]
    D --> H[Fusion module]
    G --> H
    H --> I[Fused BEV: 82 channels]
    I --> J[3D detection head]
```

The reference BEV grid is 128 × 128. The camera stream predicts depth distributions, projects image features into BEV space and pools them into pillars. The radar stream encodes spatial coordinates, velocity components and radar cross-section (RCS) into the same grid.

| Tensor | Reference shape |
| --- | --- |
| Camera BEV | `[B, 64, 128, 128]` |
| Radar BEV | `[B, 18, 128, 128]` |
| Fused BEV | `[B, 82, 128, 128]` |

The baseline concatenates both tensors along the channel dimension:

```python
fused_feats = torch.cat([fused_feats, radar_feats], dim=1)
```

## Proposed architectural improvements

Both experiments modify `mmdet3d/models/detectors/cr3dtnet.py`. They are separate alternatives to baseline fusion, rather than a jointly evaluated architecture.

### 1. Gated Fusion

A lightweight spatial gating module learns independent camera and radar weights at each BEV cell. A 1 × 1 convolution maps the combined 82-channel representation to two spatial weight maps. Sigmoid activation constrains each weight to the interval [0, 1].

**Initialization**

```python
self.fusion_gate = nn.Conv2d(82, 2, kernel_size=1)
```

**Forward pass** (applied in `forward_train` and `simple_test`)

```python
gate_input = torch.cat([fused_feats, radar_feats], dim=1)
gates = self.fusion_gate(gate_input)
cam_gate, radar_gate = torch.split(gates, 1, dim=1)

cam_gate = torch.sigmoid(cam_gate)
radar_gate = torch.sigmoid(radar_gate)

fused_feats = torch.cat([
    fused_feats * cam_gate,
    radar_feats * radar_gate
], dim=1)
```

The output retains the original 82-channel interface. Independent sigmoid gates allow both modalities to be emphasized or suppressed without forcing their weights to sum to one.

**Validation:** a three-epoch training cycle completed successfully, reaching 0.93% mAP. Full-scale training and comparative evaluation remain necessary.

### 2. Learnable Radar Adapter

The adapter transforms radar features before concatenation with camera features. Its purpose is to learn channel interactions, normalize feature distributions and introduce nonlinear filtering while preserving the original radar tensor dimensions.

```python
self.radar_adapter = nn.Sequential(
    nn.Conv2d(18, 18, kernel_size=1, stride=1,
              padding=0, bias=False),
    nn.BatchNorm2d(18),
    nn.ReLU(inplace=True)
)
```

**Forward pass**

```python
if self.radar_voxel_encoder:
    radar_feats = self.radar_adapter(radar_feats)
    fused_feats = torch.cat([fused_feats, radar_feats], dim=1)
```

The adapter is inserted after radar voxel encoding and before fusion. Its intended noise-filtering benefits remain to be verified experimentally.

### Fine-tuning strategy

- Initialize using the original `cr3dt.pth` pretrained checkpoint.
- Use a partial-freezing strategy for the pretrained ResNet backbone and LSS modules, as described in the report.
- Configure a 12-epoch fine-tuning cycle to learn the new adapter and adapt the fusion head.
- Evaluate on the full nuScenes dataset against the reproduced baseline.

## Environment and reproducibility

| Component | Project environment |
| --- | --- |
| Framework | PyTorch / MMDetection3D |
| Environment | Docker, CUDA |
| GPU | NVIDIA GeForce RTX 4090 (24 GB VRAM) |
| Dataset | nuScenes, approximately 300 GB |
| Baseline checkpoint | `cr3dt.pth` |
| Memory optimization | Automatic Mixed Precision (AMP) |

### Reproduction workflow

1. Obtain the original CR3DT source code and pretrained checkpoint from the authors.
2. Download the full [nuScenes dataset](https://www.nuscenes.org/) and prepare it using the upstream project's preprocessing instructions.
3. Build the Docker environment using compatible PyTorch, CUDA and MMDetection3D dependencies.
4. Configure dataset paths and evaluate the pretrained baseline.
5. Apply either architectural modification in `mmdet3d/models/detectors/cr3dtnet.py`.
6. Adjust `samples_per_gpu` and `workers_per_gpu` for available memory and enable AMP where supported.
7. Train or fine-tune the modified model and compare mAP and NDS using the same evaluation protocol.

Exact dependency versions, configuration filenames, freeze settings and executable training commands were not included in the project report. Follow the upstream repository instructions and the actual experiment configuration files for a fully reproducible run.

## Engineering challenges

| Challenge | Implemented solution |
| --- | --- |
| GPU out-of-memory errors | AMP and tuned per-GPU batch size and data-loader workers |
| Host RAM exhaustion during data loading | Reduced worker overhead and limited prefetching |
| Restricted network access to dependencies | Downloaded required wheels separately and installed them locally through Docker |
| Full training estimated at approximately 15 days | Pretrained initialization and a shorter adapter fine-tuning cycle |

## Future work

- [ ] Complete full-scale training and evaluate both fusion variants against the baseline.
- [ ] Extend spatial gating to temporal gating across consecutive frames.
- [ ] Investigate deeper residual radar adapters.
- [ ] Visualize learned camera and radar gate maps for interpretability.
- [ ] Evaluate tracking metrics and robustness under degraded sensor conditions.
- [ ] Measure the inference overhead introduced by each modification.

## Contributors

- Deepanshu Jain
- Yash Jindal
- Anirudh M Patil
- Devansh Mangal

## References and acknowledgements

This project builds upon the original CR3DT architecture and acknowledges its authors and the developers of the underlying frameworks and datasets.

1. **CR3DT: Camera–RADAR Fusion for 3D Detection and Tracking**, IEEE IROS, 2024.
2. [nuScenes: A Multimodal Dataset for Autonomous Driving](https://arxiv.org/abs/1903.11027), CVPR, 2020.
3. [Lift, Splat, Shoot: Encoding Images from Arbitrary Camera Rigs by Implicitly Unprojecting to 3D](https://arxiv.org/abs/2008.05711), ECCV, 2020.
4. [Center-based 3D Object Detection and Tracking (CenterPoint)](https://arxiv.org/abs/2006.11275), CVPR, 2021.

## License

Refer to the upstream CR3DT license and nuScenes dataset terms before redistributing code, checkpoints or data. No additional license is specified in the project report.
