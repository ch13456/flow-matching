"""Extract frozen CLIP image/text features for calibrated static scene images."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch


LABELS = (
    "a sidewalk or pedestrian walkway",
    "a road used by vehicles",
    "a marked pedestrian crossing",
    "a grass or planted area",
    "a wall or building facade",
    "a building entrance or exit",
    "an open pedestrian plaza",
    "stairs or a ramp",
)


def world_to_image_matrix(specification, manifest_directory):
    """Convert the supplied H and its explicit axis conventions to pixel x/y."""
    if "world_to_image" in specification:
        matrix = torch.as_tensor(specification["world_to_image"], dtype=torch.float64)
    else:
        matrix_path = Path(specification["image_to_world_file"])
        if not matrix_path.is_absolute():
            matrix_path = manifest_directory / matrix_path
        values = [float(value) for value in matrix_path.read_text(encoding="utf-8-sig").split()]
        if len(values) != 9:
            raise ValueError(f"Expected nine values in homography file {matrix_path}")
        image_to_world = torch.tensor(values, dtype=torch.float64).reshape(3, 3)
        pixel_order = specification.get("pixel_axis_order", [0, 1])
        world_order = specification.get("world_axis_order", [0, 1])
        if sorted(pixel_order) != [0, 1] or sorted(world_order) != [0, 1]:
            raise ValueError("Axis orders must be [0, 1] or [1, 0]")
        pixel_permutation = torch.eye(3, dtype=torch.float64)[[*pixel_order, 2]]
        world_permutation = torch.eye(3, dtype=torch.float64)[[*world_order, 2]]
        # H receives its original pixel order. Its result is reordered into
        # the same x/y convention used by the trajectory loader.
        image_to_world = world_permutation @ image_to_world @ pixel_permutation
        matrix = torch.linalg.inv(image_to_world)
    if matrix.shape != (3, 3) or not torch.isfinite(matrix).all():
        raise ValueError("Scene homography must be a finite, invertible 3x3 matrix")
    return matrix


def projected_crop_centers(centers, homography):
    inverse = torch.linalg.inv(homography)
    pixels = torch.tensor([[x, y, 1.0] for x, y in centers], dtype=torch.float64)
    homogeneous = pixels @ inverse.T
    valid = homogeneous[:, 2].abs() > 1e-8
    denominator = torch.where(valid, homogeneous[:, 2], torch.ones_like(homogeneous[:, 2]))
    positions = (homogeneous[:, :2] / denominator[:, None]).float()
    valid = valid & torch.isfinite(positions).all(dim=-1)
    positions = positions.masked_fill(~valid[:, None], 0.0)
    spatial = valid.clone()
    spatial[0] = False
    valid[0] = True
    positions[0] = 0.0
    return positions, valid, spatial


def save_cache(saved, output):
    destination = Path(output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save(saved, temporary_path)
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Saved VLM environment features to {destination}", flush=True)


def reproject_cache(cache_path, manifest, manifest_directory, output):
    from PIL import Image, ImageOps

    saved = torch.load(cache_path, map_location="cpu", weights_only=True)
    if saved.get("format_version") != 1 or int(saved.get("grid", 0)) < 1:
        raise ValueError("Unsupported VLM feature cache format")
    grid = int(saved["grid"])
    for name, scene in saved["scenes"].items():
        specification = manifest["scenes"][name]
        image_path = Path(specification["image"])
        if not image_path.is_absolute():
            image_path = manifest_directory / image_path
        with Image.open(image_path) as source:
            width, height = ImageOps.exif_transpose(source).size
        centers = [(width / 2, height / 2)]
        for row in range(grid):
            for column in range(grid):
                left, right = column * width // grid, (column + 1) * width // grid
                top, bottom = row * height // grid, (row + 1) * height // grid
                centers.append(((left + right) / 2, (top + bottom) / 2))
        if scene["features"].shape[0] != len(centers):
            raise ValueError(f"Cached crop count does not match the recorded grid for {name}")
        homography = world_to_image_matrix(specification, manifest_directory)
        positions, valid, spatial = projected_crop_centers(centers, homography)
        scene.update(world_positions=positions, mask=valid, spatial=spatial)
        print(f"Updated coordinates for {name}; reused cached image features", flush=True)
    save_cache(saved, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="JSON of scene images and world-to-image homographies")
    parser.add_argument("--output", required=True, help="output feature cache .pt file")
    parser.add_argument("--reproject-cache", default=None,
                        help="update coordinates in an existing cache without loading CLIP")
    parser.add_argument("--model", default="openai/clip-vit-base-patch16")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--grid", type=int, default=6, help="number of image crops along each axis")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.grid < 1 or args.batch_size < 1:
        parser.error("grid and batch-size must be positive")
    manifest_path = Path(args.manifest).resolve()
    with manifest_path.open(encoding="utf-8") as source:
        manifest = json.load(source)
    if not isinstance(manifest.get("scenes"), dict) or not manifest["scenes"]:
        raise ValueError("Manifest needs a non-empty 'scenes' mapping")
    if args.reproject_cache:
        reproject_cache(args.reproject_cache, manifest, manifest_path.parent, args.output)
        return
    try:
        from PIL import Image, ImageOps
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as error:
        raise SystemExit("Install optional dependencies with pip install -r requirements-vlm.txt") from error

    print(f"Loading CLIP model {args.model} on {args.device}", flush=True)
    model = CLIPModel.from_pretrained(args.model, revision=args.revision).to(args.device).eval()
    model.requires_grad_(False)
    processor = CLIPProcessor.from_pretrained(args.model, revision=args.revision)
    scenes = {}
    for name, specification in manifest["scenes"].items():
        image_path = Path(specification["image"])
        if not image_path.is_absolute():
            image_path = manifest_path.parent / image_path
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        if min(width, height) < args.grid:
            raise ValueError(f"Scene image {name} is too small for the requested grid")
        homography = world_to_image_matrix(specification, manifest_path.parent)
        crops, centers = [image], [(width / 2, height / 2)]
        for row in range(args.grid):
            for column in range(args.grid):
                box = (
                    column * width // args.grid, row * height // args.grid,
                    (column + 1) * width // args.grid, (row + 1) * height // args.grid,
                )
                crops.append(image.crop(box))
                centers.append(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
        features = []
        for start in range(0, len(crops), args.batch_size):
            inputs = processor(text=list(LABELS), images=crops[start:start + args.batch_size], return_tensors="pt", padding=True)
            inputs = {key: value.to(args.device) for key, value in inputs.items()}
            with torch.inference_mode():
                output = model(**inputs, return_dict=True)
                embedding = torch.nn.functional.normalize(output.image_embeds.float(), dim=-1)
                similarities = output.logits_per_image.float().softmax(dim=-1)
                features.append(torch.cat([embedding, similarities], dim=-1).cpu())
        positions, valid, spatial = projected_crop_centers(centers, homography)
        scenes[name] = {
            "features": torch.cat(features), "world_positions": positions,
            "mask": valid, "spatial": spatial,
        }
        print(f"Encoded {name}: {len(crops)} image regions", flush=True)

    feature_dim = next(iter(scenes.values()))["features"].shape[-1]
    configuration = {
        "format_version": 1, "model": args.model, "revision": args.revision,
        "grid": args.grid, "labels": LABELS, "feature_dim": feature_dim,
    }
    signature = list(hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).digest())
    saved = {**configuration, "signature": signature, "scenes": scenes}
    save_cache(saved, args.output)


if __name__ == "__main__":
    main()
