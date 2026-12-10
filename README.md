# CR3DT
CR3DT: Camera-RADAR 3D Detection and Tracking |
 the reproduction and subsequent enhancement of the CR3DT (Camera-RADAR
3D Detection and Tracking) architecture, a state-of-the-art sensor fusion framework for au-
tonomous driving. While LiDAR-based systems currently set the benchmark for accuracy, they
remain prohibitively expensive for mass adoption. CR3DT offers a cost-effective alternative by
fusing camera data with automotive RADAR.
Our project had two primary phases: first, the faithful reproduction of the official CR3DT
baseline on the nuScenes dataset, achieving a mean Average Precision (mAP) of 35.1% and a
NuScenes Detection Score (NDS) of 45.6%. Second, we designed and implemented two novel ar-
chitectural interventions—Gated Fusion and a Learnable Radar Adapter—to address the lim-
itations of the original model’s “naive” concatenation strategy. This report provides an in-depth
analysis of these experiments, detailing the specific code modifications made to mmdet3d/models/detectors/
the mathematical intuition behind the changes, and the technical hurdles overcome during de-
ployment on university infrastructure.
2 Introduction
2.1 The Perception Dilemma
In the domain of autonomous driving, 3D perception—knowing where objects are in 3D space
and how they are moving—is the cornerstone of safety.
• Cameras provide dense semantic information (color, texture, class details) but struggle
with depth estimation and range.
1
• LiDAR provides perfect 3D geometry but is expensive, mechanically complex, and sparse
at range.
• RADAR has traditionally been a secondary sensor. It is cheap, robust to weather, and pro-
vides direct velocity measurements (Doppler effect), but its data is extremely sparse and
noisy compared to LiDAR.
2.2 The CR3DT Solution
CR3DT (Camera-RADAR 3D Detection and Tracking) proposes a powerful middle ground. By
fusing camera images with RADAR point clouds in a unified Bird’s-Eye-View (BEV) representation,
it leverages the semantic richness of cameras and the precise velocity/depth cues of RADAR.
However, the original CR3DT architecture relies on a relatively simple fusion mechanism:
concatenating the feature maps from both sensors. Our project investigates whether more
sophisticated fusion techniques can better handle the disparity between dense camera features
and sparse, noisy radar returns.
