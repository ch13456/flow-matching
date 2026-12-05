# LR-SFM + Function Prior (standalone project)

This folder is self-contained: model code, training/evaluation scripts, and the
ETH-UCY / SDD data are all inside it.

## Layout

```text
LR-SFM-Project/
  config/                         ETH-UCY / SDD / NBA configs
  lr_sfm/
    prior.py                      history denoiser + function prior (new)
    model.py                      flow matching starts from Gaussian noise
    trainer.py                    evaluation passes DCT normalisation
    encoder.py decoder.py dct.py data.py ema.py
  scripts/
    train.py evaluate.py
  data/trajectory_standard/
    datasets/                     eth/hotel/univ/zara1/zara2/sdd plists
    data/                         true_pos_.csv files
  requirements.txt
```

## Environment

```bash
python -m pip install -r requirements.txt
```

Requires Python >= 3.10 and PyTorch >= 2.0.

## Train

The default data root is `data/trajectory_standard`, already populated.

```bash
python scripts/train.py --config config/ethucy_eth.yaml
python scripts/train.py --config config/ethucy_hotel.yaml
python scripts/train.py --config config/ethucy_univ.yaml
python scripts/train.py --config config/ethucy_zara1.yaml
python scripts/train.py --config config/ethucy_zara2.yaml
python scripts/train.py --config config/sdd.yaml
```

## Evaluate

```bash
python scripts/evaluate.py \
  --config config/ethucy_eth.yaml \
  --ckpt ckpt/ethucy/eth.pt
```

## Default flow source: Gaussian noise

Training and inference now default to `--prior-mode noise`. Each of the K
hypotheses starts from independent standard Gaussian noise in the configured
prediction space:

```text
x0_k ~ N(0, I)
y_t = (1 - t) * x0 + t * x1
history -> existing encoder -> conditional flow -> predicted coefficients/trajectory
```

The noise path bypasses the function prior, anchor generation, and history
denoiser. Their reconstruction, smoothness, scoring, and physics auxiliary
losses do not contribute. `prior_noise` is not added to the Gaussian source.
The prediction space, WTA regression, classifier, and SDL remain unchanged.
Evaluation and visualization also use independent noise by default;
`--untied-noise` remains accepted, and `--tied-noise` explicitly enables shared
noise for evaluation ablations in the training/evaluation scripts.

Old function-source ablations remain available with `--prior-mode function`.
Use this flag explicitly when reproducing an old function-source checkpoint.
The selected function model still determines the existing ego-only gait
encoder configuration; changing the source does not enable neighbours or maps.

## Optional function-source ablation

With `--prior-mode function`, the default function model is the
single-pedestrian gait-biomechanics model:

```text
8 observed frames
  -> ego-only HistoryDenoiser
  -> estimate last heading, speed, and heading rate
  -> v(t) = baseline trend + periodic gait modulation
  -> omega(t), a_t(t) from the same gait parameters
  -> RK4 unicycle integration
  -> 12-frame base trajectory -> DCT
```

The continuous motion model is

```text
dx/dt = v(t) cos(phi(t))
dy/dt = v(t) sin(phi(t))
dphi/dt = omega(t)
dv/dt = a_t(t)
```

`v(t)` and `omega(t)` contain periodic gait terms, while `a_t(t)` is the
analytic derivative of the modulated speed. This prior ignores neighbours and
scene maps by design. `--function-model dspigcn` selects the polynomial PINN
prior, and `--function-model legacy` restores the previous ramp + sine family
bank.

The DCT of this base is the flow source (`x0`), and the flow learns the
residual to the ground-truth DCT (`x1`):

```text
y_t = (1 - t) * x0 + t * x1
```

In this optional function mode, sampling starts from the prior DCT plus a
small amount of noise. The prior is supervised by `prior_weight` (default 0.1).

## Data provenance

- Data files: V2-Net release (`cocoon2wong/Vertical`), copied into
  `data/trajectory_standard/`.
- Code base: LR-SFM (KDD 2026, https://github.com/renjianke-code/LR-SFM).

## Protocol notes

- `eth.plist` uses `train = [hotel, zara1, zara2, ...]` and
  `val = test = [eth]`. The LR-SFM loader reads only `train` and `test`, so
  model selection is effectively done on the test scene.
- ETH in this release uses the sampling interval of the V2-Net processed
  files; check `datasets/subsets/eth.plist` if comparing against papers that
  assume 0.4 s.


## Noise -> kinematic function -> trajectory

Noise-DCT is the comparison baseline (A). In B and C, conditional flow
matching starts from independent Gaussian noise and generates coefficients
for continuous longitudinal acceleration and yaw-rate functions. The decoder
integrates position, nonnegative speed, and heading from the final observed
position and velocity. This model supports one pedestrian at a time.

B uses cubic B-splines for both controls. C adds a small sine-series
correction to each control before the shared tanh bounds and RK4 integration.
The sine correction vanishes at the ends of the prediction window. The
training encoder learns from the ground-truth future and supplies detached
coefficient targets to flow matching. For C, a separate base-only
reconstruction term encourages the spline component to capture the main
motion. Trajectory WTA and SDL operate on decoded trajectories. The limits
apply to longitudinal acceleration and yaw rate. A decelerating pedestrian
can stop, and the heading continues to evolve according to yaw rate.

From the project directory, run these three Zara1 comparisons with the
same optimizer configuration, epoch budget, K, sampler, and seed:

    python scripts/train.py --config ../config/ethucy_zara1.yaml --space dct --prior-mode noise --function-model gait --epochs 30 --K 20 --steps 3 --seed 42 --ckpt-dir ckpt/zara1_a
    python scripts/train.py --config ../config/ethucy_zara1.yaml --space kinematic_function --prior-mode noise --epochs 30 --K 20 --steps 3 --seed 42 --ckpt-dir ckpt/zara1_b
    python scripts/train.py --config ../config/ethucy_zara1.yaml --space kinematic_function --prior-mode noise --function-residual-knots 3 --epochs 30 --K 20 --steps 3 --seed 42 --ckpt-dir ckpt/zara1_c

Replace ../config/ with config/ if the machine stores configs in the
project directory. Independent hypothesis noise is the default in all
three runs. The checkpoint records the function geometry and the
evaluation CLI automatically selects the function decoder for B and C.

    python scripts/evaluate.py --config ../config/ethucy_zara1.yaml --ckpt ckpt/zara1_b/ethucy/zara1.pt --K 20 --steps 3 --motion-metrics

Use the A, B, and C checkpoint paths with the same evaluation options.
Along with minADE, minFDE, APD, and CRPS, the optional motion metrics
report endpoint coverage within 0.5 coordinate units, finite-difference
longitudinal acceleration and yaw-rate exceedances, and pooled coefficient
quantiles for the base and residual components. Keep metric time step and
thresholds identical when comparing runs. The default metric controls
are --metric-dt 0.4 --metric-accel-limit 6.0 --metric-yaw-limit 1.5.

    python scripts/visualize_test.py --config ../config/ethucy_zara1.yaml --ckpt ckpt/zara1_b/ethucy/zara1.pt --out images/zara1_function.png

For programmatic sampling:

    model.eval()
    functions, logits = model.sample_function(obs, K=20, steps=3)
    positions = functions(times_in_seconds)
    longitudinal_acceleration_and_yaw_rate = functions.controls(times_in_seconds)

Function positions are relative to the last observation. Optional
evaluation times must be sorted within [0, pred_len * function_dt].
Older function checkpoints retain their original longitudinal/lateral
acceleration dynamics when loaded.

`--space sfm_function` uses the driving term of SFM. Each candidate generates
an x and y coefficient for each B-spline basis function of the desired velocity
`u(t)`. The decoder follows `p' = v` and `v' = (u(t) - v) / tau` with the last
observed position and the velocity estimated from the final two observations.
The fixed response time `tau` is stored with the decoder geometry. A linear
least-squares fit over every future frame produces the target spline coefficients
used by flow matching. The WTA winner receives coefficient-space supervision,
while trajectory WTA and SDL operate on the decoded paths. No endpoint value is
provided to the generator. Each endpoint follows from integrating the generated
desired-velocity function.

`--sfm-knots 4` gives eight coefficients for comparison with Noise-DCT.
`--sfm-tau 0.5` sets the fixed relaxation time in seconds.
The training summary reports the full-trajectory fit error, the condition
number of the coefficient fit, and coefficient statistics. Evaluation restores
the spline geometry and normalization from the checkpoint.

## Noise to social-force parameters

`--space dpsf_function` generates a local goal, desired speed and response time,
followed by a matrix of pairwise interaction strengths k_ij(t). Each candidate
has one bounded strength per neighbor and future step. The matrix is generated
by the flow in one sample and indexed at each dynamics step. The decoder
recomputes distances and the effective neighborhood from the candidate path.
Neighbors are sorted by their last-observed distance to the target pedestrian
and keep that order throughout target fitting and prediction.

With --dpsf-max-neighbors 15 and 12 future frames, the flow has 184 dimensions
(4 + 15 * 12). Fewer observed neighbors are padded with invalid slots. Valid
forces act within 2.1 m and a forward half-angle of 60 degrees. Neighbor paths
are extrapolated from their last observed velocities. Pair strengths remain
in [0, 8], and driving and pedestrian-repulsion forces determine the rollout.
Wall forces require explicit wall geometry.

Training fits effective bounded pair-time coefficients from future velocity
increments, using the same observation-only neighbor extrapolation. A small
zero-centered ridge term selects a solution when active forces are ambiguous.
Inactive pair-time entries are excluded from normalization and coefficient
supervision. Their flow inputs stay noisy instead of interpolating toward a
fabricated coefficient target. A sample with no effective neighbors has only
the four goal/speed/response-time targets. The previous pull toward k=0.5 is
removed. Multiple pair forces can explain the same motion, so these fitted
coefficients are effective model parameters rather than measured interactions.

The winning candidate receives masked parameter supervision and full-path
trajectory WTA supervision. During inference the flow generates both the goal
and the pair-time coefficients. Motion metrics report strength quantiles only
for active pair-time entries and count their support. Evaluation and
visualization restore the neighbor capacity from the checkpoint. Older
scalar-strength checkpoints retain their original parameter layout.

```bash
python scripts/train.py --config ../config/ethucy_zara1.yaml --data-root ../data/trajectory_standard --space dpsf_function --prior-mode noise --K 20 --steps 3 --ckpt-dir ckpt/dpsf_function
python scripts/evaluate.py --config ../config/ethucy_zara1.yaml --data-root ../data/trajectory_standard --ckpt ckpt/dpsf_function/ethucy/zara1.pt --motion-metrics
```

## Wall-conditioned social-force prediction

Provide --wall-geometry /path/to/walls.json to enable wall conditioning and
environmental repulsion for dpsf_function. The JSON contains a top-level
scenes object. Each key is an exact trajectory subset name from the split
metadata, and each value is an array of wall segments. Every segment has two
endpoints in the same world-coordinate axes and units as the loaded positions.
The following expresses the format with symbolic coordinates.

```text
{"scenes": {"<subset-name>": [[[x1, y1], [x2, y2]], ...]}}
```

The file must cover all training and test subsets used in the requested fold.
An empty array explicitly describes a scene with no walls. Actual wall
coordinates are external input. This repository supplies no fabricated scene
boundaries or automatic boundary extraction from pedestrian trajectories.

Each sample selects its own scene geometry, subtracts the last observed
position and applies the same history-based heading rotation as the trajectory.
Padded walls are masked. A shared segment encoder pools the closest-point,
direction, distance and length features into the flow conditioning vector.
During rollout the decoder recomputes the closest point to each wall and sums
exponentially decaying forces pointing away from it.

The shared environmental strength is positive via softplus, starts at 0.5 and
is learned through trajectory losses. The distance scale defaults to 0.3 in
trajectory units and can be set with --wall-decay. Parameter pseudo-targets are
fitted once using the initial wall coefficient. The coefficient subsequently
learns from rollout error. The flow dimension stays at 4 + max_neighbors *
pred_len, which is 184 under the default pairwise configuration. Repulsive
forces provide a soft environmental influence and do not guarantee collision
avoidance.

```bash
python scripts/train.py --config ../config/ethucy_zara1.yaml --data-root ../data/trajectory_standard --space dpsf_function --prior-mode noise --wall-geometry /path/to/walls.json --ckpt-dir ckpt/dpsf_walls
python scripts/evaluate.py --config ../config/ethucy_zara1.yaml --data-root ../data/trajectory_standard --ckpt ckpt/dpsf_walls/ethucy/zara1.pt --wall-geometry /path/to/walls.json --motion-metrics
python scripts/visualize_test.py --config ../config/ethucy_zara1.yaml --data-root ../data/trajectory_standard --ckpt ckpt/dpsf_walls/ethucy/zara1.pt --wall-geometry /path/to/walls.json --out images/zara1_walls.png
```

Wall-conditioned checkpoints save the encoder, shared strength and decay scale.
Their evaluation and visualization commands require the corresponding geometry
file. Runs omitting --wall-geometry keep environmental conditioning disabled,
and training prints that status explicitly.

## Spatial vision-language environment conditioning

The SFM image-based configuration uses --space sfm_function --vlm-features and leaves wall
geometry disabled. A frozen CLIP encoder processes a full scene image and a
6-by-6 grid of local crops. Each crop supplies an image embedding and relative
image-text similarity scores for sidewalk, roadway, pedestrian crossing,
vegetation, building, entrance, plaza and stairs/ramp prompts. These scores are
semantic evidence and do not supply exact segmentation boundaries.

Image-to-ground homographies place the crop centers in trajectory coordinates.
For every sample, the cached centers are expressed relative to the pedestrian's
last position and heading. With sfm_function, each flow candidate queries the
scene tokens at every flow evaluation, using history, its current noisy function
state, mode identity and flow time. The current spline path adds a soft proximity
bias to local crop attention, weighted by flow time so early noise has less
spatial influence. The full-image token remains available without that bias.
A learned tanh gate starts at zero before adding scene context to the motion
context. This is semantic conditioning, not a hard traversability constraint.
CLIP remains frozen; trajectory training updates the adapter and gate.
The training progress displays vlm_gate, the current effective scene multiplier.

The SFM flow still has 2 * sfm_knots dimensions (8 with four knots), generates
time-varying desired-velocity functions, and uses the original fixed-response
dynamics and training objectives. It does not generate pairwise force labels.
Omit --vlm-features for the original SFM path. Existing plain-SFM checkpoints
keep their layout. Existing DPSF checkpoints retain the history-pooled VLM
branch and their original flow dimensions; this change does not migrate them.

The supplied ../photo/scene_manifest.json maps ETH and Hotel to their original
images and matching H filenames. ETH uses [1, 0] for both pixel and world axis
order. Hotel uses pixel order [1, 0] and world order [0, 1]. These conventions
were checked on available matched trajectory/image-coordinate points. Source
images and H files keep their original names and values.
The other scenes use the default [0, 1] convention. University subsets share
univ.jpg with their corresponding H files, and zara3 uses the supplied zara2.jpg
with zara3_H.txt. The transforms use homogeneous image x/y coordinates and the
same world-coordinate axis order as the trajectory loader.

From the 2 directory, extract the image features once, then train from the cache.
The encoder command calls the pretrained vision-language model and may download
its weights. These commands use the actual supplied scene images and H files.

```bash
python -m pip install -r requirements-vlm.txt
python scripts/encode_environment.py --manifest ../photo/scene_manifest.json --output features/scene_clip.pt --device cuda
python scripts/train.py --config ../config/ethucy_zara1.yaml --data-root ../data/trajectory_standard --space sfm_function --prior-mode noise --sfm-knots 4 --sfm-tau 0.5 --vlm-features features/scene_clip.pt --K 20 --steps 3 --ckpt-dir ckpt/sfm_vlm
python scripts/evaluate.py --config ../config/ethucy_zara1.yaml --data-root ../data/trajectory_standard --ckpt ckpt/sfm_vlm/ethucy/zara1.pt --vlm-features features/scene_clip.pt
python scripts/visualize_test.py --config ../config/ethucy_zara1.yaml --data-root ../data/trajectory_standard --ckpt ckpt/sfm_vlm/ethucy/zara1.pt --vlm-features features/scene_clip.pt --out images/zara1_sfm_vlm.png
```

The model records the feature layout and encoder signature. Evaluation and
visualization require a cache from the same encoder, prompt and grid settings.
Scene features are stored once and gathered by scene for each minibatch.

After a homography or axis-order correction, update the cached positions from
the manifest while reusing the existing image embeddings. This command loads
the cache and images and does not load CLIP or download model weights.

```bash
python -u scripts/encode_environment.py --manifest ../photo/scene_manifest.json --reproject-cache features/scene_clip.pt --output features/scene_clip_xyfixed.pt --device cpu
```

Use the corrected cache path for subsequent training and evaluation. Coordinate
updates alone do not establish an accuracy improvement for an already-trained
model.
