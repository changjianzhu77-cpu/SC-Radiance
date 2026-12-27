"""2DGH training on fixed local splits. See source/LICENSE.md and source/train.py."""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
REV = "76dc791737f468891e4598efc94353234239b1de"
sys.dont_write_bytecode = True
sys.path.insert(0,str(SOURCE))
os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = str(HERE / "tmp" / "mpl")

import numpy as np
from PIL import Image
import torch
from arguments import OptimizationParams, PipelineParams, ModelParams
from scene.dataset_readers import CameraInfo, getNerfppNorm
from scene.colmap_loader import read_intrinsics_binary, read_extrinsics_binary, read_points3D_binary
from utils.graphics_utils import BasicPointCloud, focal2fov
from utils.camera_utils import cameraList_from_camInfos
from gaussian_renderer import render
import diff_surfel_rasterization_original._C as original_module
import simple_knn._C as knn_module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def load_scene(root, opts, split):
    sparse = root / "sparse" / "0"
    intrinsics = read_intrinsics_binary(sparse / "cameras.bin")
    poses = read_extrinsics_binary(sparse / "images.bin")
    names = split["train"] + split["test"]
    if (split.get("purpose")!="inner_training_fold" and len(split["test"]) != len(split["train"]+split["test"]+split["validation"])//8 or not split["train"] or len(set(names)) != len(names)
            or set(names) != {p.name for p in poses.values()} or len(names) != len(poses)):
        raise ValueError("split.json must partition all COLMAP cameras with distinct test views")
    infos = {"train": [], "test": []}
    test = set(split["test"])
    for pose in sorted(poses.values(), key=lambda p: p.name):
        name = pose.name
        if Path(name).name != name or not name.endswith(".png"):
            raise ValueError(name)
        intr = intrinsics[pose.camera_id]
        w, h = intr.width, intr.height
        if intr.model != "PINHOLE" or not np.allclose(intr.params[2:], [w/2, h/2]):
            raise ValueError("2DGH requires centered PINHOLE cameras")
        fx, fy = intr.params[:2]
        file = root / "images" / name
        if name in test:
            # The official camera class takes an image even when only rendering.
            # Never read test RGB in this program.
            img = Image.new("RGB", (w, h))
            partition = "test"
        else:
            with Image.open(file) as im:
                if im.size != (w, h):
                    raise ValueError(f"Camera/image size mismatch at {name}")
                img = im.convert("RGB")
            partition = "train"
        infos[partition].append(CameraInfo(
            pose.id, pose.qvec2rotmat().T, pose.tvec, focal2fov(fy, h), focal2fov(fx, w),
            img, str(file), Path(name).stem, w, h))
    radius = float(getNerfppNorm(infos["train"])["radius"])
    xyz, rgb, _ = read_points3D_binary(sparse / "points3D.bin")
    if len(xyz) < 4 or not np.isfinite(xyz).all() or not radius > 0:
        raise ValueError("Invalid input point cloud or camera radius")
    pcd = BasicPointCloud(xyz.astype(np.float32), rgb / 255., np.zeros_like(xyz))
    # Match the Scene shuffles, then load each split at the supplied resolution.
    random.shuffle(infos["train"])
    random.shuffle(infos["test"])
    train, test = [cameraList_from_camInfos(infos[k], 1., opts) for k in ("train", "test")]
    return pcd, radius, train, test


class SharedScene:
    """Use the same split in both stages. Upstream training instantiates this class."""
    def __init__(self, dataset, model):
        self.model_path = dataset.model_path
        root = Path(dataset.source_path)
        split = json.loads((root / "split.json").read_text(encoding="utf-8-sig"))
        cloud, self.cameras_extent, self.train, self.test = load_scene(root, dataset, split)
        self.gaussians = model
        self.gaussians.create_from_pcd(cloud, self.cameras_extent)

    def getTrainCameras(self):
        return self.train

    def getTestCameras(self):
        return self.test


def configuration(root, out, iterations, gh):
    parser = argparse.ArgumentParser()
    model, opt, pipe = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
    args = parser.parse_args(["-s", str(root), "-m", str(out), "-r", "1",
                              "--eval", "--lambda_dist", "100", "--hg_opt_flag",
                              "--use_gh_rasterizer" if gh else "--use_original_rasterizer",
                              "--gh_lr", "0.001", "--iterations", str(iterations)])
    return model.extract(args), opt.extract(args), pipe.extract(args)

