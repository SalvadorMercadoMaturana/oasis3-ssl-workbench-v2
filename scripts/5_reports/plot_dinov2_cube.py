"""Explainer figure: how one hippocampal cube travels through DINOv2 and the probe (CPU).

    python scripts/5_reports/plot_dinov2_cube.py [--session 0] [--seed N]

Visual grammar: a cube is a 3D volume (its faces are real slices through its centre), a
square is a 2D slice, a strip is a 1D vector, a circle is a number. Everything comes from
real data, code and weights, except the DINOv2 head (not exported; drawn without values):

1. one cached session (``data/roi3d/hippo_s32``, the session of the poster's
   ``cubos.pdf``; ``data/roi3d40`` of the run is a subset of this cache): the MNI volume and
   its two ``38^3`` cubes;
2. the two global views of the poster's DINOv2 run (``A_geoph_s1``), replayed step by step
   with the transform's own random draws from the run's augmentation config; the script
   checks that the replay equals ``transform(cube)``. Without ``--seed`` the first seed
   whose two views show every step is used;
3. the ConvNeXt-T 3D architecture with the real tensor after every layer group (stem,
   stages, downsamplings, global pool) for view 1, one ConvNeXt block in detail, and the
   768-d vectors of both views and of the clean central cube (cosine centred by the mean
   ``split_simple40`` embedding, checked against ``split_simple40/emb_all``);
4. the DINOv2 head and loss (schematic);
5. the logistic probe: refit on the run's 240 labeled embeddings exactly as protocol v2
   (checked against the stored test probabilities), its weights, this subject's score,
   the 5 x 5 CV plan and the out-of-fold and test probabilities of
   ``protocol_v2_rep.json``.

Writes ``docs/figures_poster/dinov2_cubo_paso_a_paso.png`` (``docs/figures_*`` is
gitignored: the figure holds MRI slices).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "src", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))
import plot_cube_inflation as pci  # noqa: E402
import train as entry  # noqa: E402
from matplotlib.colors import ListedColormap, TwoSlopeNorm, to_rgb  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

from t5_ssl import reporting as base  # noqa: E402
from t5_ssl.data.views3d import (  # noqa: E402
    ROIEval3D,
    ROIView3DTransform,
    _gaussian_blur3d,
    _rotation_matrix,
    swap_hemispheres,
)
from t5_ssl.evaluation import protocol_v2 as pp  # noqa: E402
from t5_ssl.train import build_backbone  # noqa: E402

plt = base.plt
S40 = ROOT / "campaign_ssl3d_runpod/split_simple40"
RUN = S40 / "runs/A_geoph_s1/dinov2_b64_k256__geo_photo__bbconvnext_tiny__roi32_s1"
CACHE = ROOT / "data/roi3d/hippo_s32"
OUT = ROOT / "docs/figures_poster/dinov2_cubo_paso_a_paso.png"
INK, TXT, MUTED, SOFT, RULE = "#1D2433", "#22262C", "#5F6B73", "#F3F1EA", "#D5D8DD"
DINO, HIPPO, LEFT, RIGHT = "#1BAF7A", "#EDA100", pci.LEFT, pci.RIGHT
AD_C, HC_C, TENSOR = "#E34948", "#6250D6", "#ECEBE6"
W, H = 16.0, 30.65  # figure size, inches; the canvas is in inches, y measured from the top
DV = np.array([np.cos(np.radians(38)), np.sin(np.radians(38))])  # oblique depth axis
DEPTH = 0.62  # drawn depth of a half volume, per unit of its front side


# ---------------------------------------------------------------- data and views
def run_transform() -> ROIView3DTransform:
    """Rebuild the run's training transform, field by field from its config.yaml."""
    aug = yaml.safe_load((RUN / "config.yaml").read_text(encoding="utf-8"))["augmentation"]
    return ROIView3DTransform(
        size=32,
        side_range=tuple(aug["side_range"]),
        lr_swap_p=aug["lr_swap_p"],
        ap_flip_p=aug["ap_flip_p"],
        degrees=aug["affine_degrees"],
        blur_p=aug["blur_p"],
        blur_sigma=tuple(aug["blur_sigma"]),
        noise_std=aug["noise_std"],
        intensity_scale=tuple(aug["intensity_scale"]),
        torchio_transforms=aug["torchio"] or None,
        rotation_padding=aug["rotation_padding"],
        centered_crop=aug["centered_crop"],
    )


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def replay(t: ROIView3DTransform, cube: torch.Tensor) -> tuple[dict, dict]:
    """``t._make_view(cube)`` one step at a time, drawing the same random numbers."""
    steps = {"cubo": cube}
    view = t.torchio_transform(cube) if t.torchio_transform is not None else cube
    steps["sesgo"] = view
    e = view.shape[-1]
    side = random.randint(round(t.side_range[0] * e), round(t.side_range[1] * e))
    o = (
        [(e - side) // 2] * 3
        if t.centered_crop
        else [random.randint(0, e - side) for _ in range(3)]
    )
    crop = view[:, o[0] : o[0] + side, o[1] : o[1] + side, o[2] : o[2] + side]
    steps["crop"] = crop
    view = F.interpolate(crop[None], size=(t.size,) * 3, mode="trilinear", align_corners=False)[0]
    steps["a32"] = view
    swap = random.random() < t.lr_swap_p
    if swap:
        view = swap_hemispheres(view)
    if random.random() < t.ap_flip_p:
        view = view.flip(2)
    steps["swap"] = view
    angles = [0.0, 0.0, 0.0]
    if t.degrees > 0:
        state = random.getstate()
        angles = [random.uniform(-t.degrees, t.degrees) for _ in range(3)]
        random.setstate(state)
        theta = torch.zeros(1, 3, 4)
        theta[0, :, :3] = _rotation_matrix(t.degrees)
        grid = F.affine_grid(theta, [1, *view.shape], align_corners=False)
        view = F.grid_sample(
            view[None], grid, mode="bilinear", padding_mode=t.rotation_padding, align_corners=False
        )[0]
    steps["giro"] = view
    sigma = random.uniform(*t.blur_sigma) if random.random() < t.blur_p else None
    if sigma is not None:
        view = _gaussian_blur3d(view, sigma)
    steps["blur"] = view
    k = random.uniform(*t.intensity_scale)
    view = view * k
    if t.noise_std > 0:
        view = view + torch.randn_like(view) * t.noise_std
    steps["vista"] = view.clamp(0.0, 1.0)
    return steps, {"side": side, "o": o, "swap": swap, "angles": angles, "sigma": sigma, "k": k}


def views(t: ROIView3DTransform, cube: torch.Tensor, seed: int) -> list[tuple[dict, dict]]:
    seed_all(seed)
    pair = [replay(t, cube), replay(t, cube)]
    seed_all(seed)
    reference = t(cube)
    for (steps, _), want in zip(pair, reference, strict=True):
        if not torch.allclose(steps["vista"], want, atol=1e-6):
            raise RuntimeError("the step-by-step replay differs from transform(cube)")
    return pair


def pick_seed(t: ROIView3DTransform, cube: torch.Tensor) -> int:
    """First seed whose two views show every step (swap / no swap, blur / no blur)."""
    for seed in range(2000):
        seed_all(seed)
        (_, a), (_, b) = replay(t, cube), replay(t, cube)
        if (
            not a["swap"]
            and a["sigma"] is not None
            and a["sigma"] > 0.6
            and b["swap"]
            and b["sigma"] is None
            and abs(a["side"] - b["side"]) >= 2
            and min(max(abs(x) for x in a["angles"]), max(abs(x) for x in b["angles"])) > 3
        ):
            return seed
    raise RuntimeError("no seed shows every step")


# ---------------------------------------------------------------- encoder and probe
def load_teacher(path: Path):
    """Rebuild an exported encoder (``train.py --export-encoder``) in fp32, eval mode.

    Same steps as ``scripts/4_evaluate/reeval_deploy.py:load_encoder`` (not imported: stage
    folders do not import each other); ConvNeXt has no BatchNorm buffers to repair.
    """
    saved = torch.load(path, map_location="cpu", weights_only=False)
    cfg = entry.compose(
        [o for o in saved["overrides"] if not o.startswith(("++log_root", "++run_name"))]
    )
    cfg.model.backbone.pretrained = False
    encoder = build_backbone(cfg)
    encoder.load_state_dict(
        {k: v.float() if v.is_floating_point() else v for k, v in saved["state"].items()}
    )
    return encoder.eval()


def layer_outputs(encoder, x: torch.Tensor) -> tuple[list[np.ndarray], np.ndarray]:
    """Output of every entry of ``encoder.features`` (stem, stage, down, ...) and the 768-d."""
    if [len(encoder.features[i]) for i in (1, 3, 5, 7)] != [3, 3, 9, 3]:
        raise RuntimeError("not a ConvNeXt-T layout")
    outs, h = [], x[None]
    with torch.no_grad():
        for block in encoder.features:
            h = block(h)
            outs.append(h[0].numpy())
        emb = torch.flatten(encoder.avgpool(h), 1)
        if not torch.allclose(emb, encoder(x[None]), atol=1e-5):
            raise RuntimeError("layer replay differs from encoder(x)")
    return outs, emb[0].numpy()


def subject_of(idx: str) -> str:
    with (ROOT / "data/dementia/mni-dataset.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["idx"] == idx:
                return row["original_code"].split("ses")[0]
    raise KeyError(idx)


def similarities(embs: dict[str, np.ndarray], idx: str, subject: str) -> dict:
    """Cosine of the embeddings, centred by the mean split_simple40 embedding."""
    z = np.load(S40 / "emb_all/A_geoph_s1.npz")
    row = {str(k): i for i, k in enumerate(z["idx"])}
    with (S40 / "manifest.csv").open(encoding="utf-8") as stream:
        manifest = list(csv.DictReader(stream))
    central = embs["cubo central"]
    gap = float(np.abs(z["x"][row[idx]] - central).max())
    if gap > 1e-2:
        raise RuntimeError(f"central embedding differs from emb_all ({gap:.3g})")
    x = z["x"][[row[r["idx"]] for r in manifest]].astype(np.float64)
    mu = x.mean(axis=0)

    def unit(v: np.ndarray) -> np.ndarray:
        return (v - mu) / np.linalg.norm(v - mu)

    others = np.array(
        [unit(x[i]) @ unit(central) for i, r in enumerate(manifest) if r["subject"] != subject]
    )
    return {
        "v1_v2": float(unit(embs["vista 1"]) @ unit(embs["vista 2"])),
        "v1_c": float(unit(embs["vista 1"]) @ unit(central)),
        "v2_c": float(unit(embs["vista 2"]) @ unit(central)),
        "others": others,
    }


def probe_data(subject: str) -> dict:
    """Refit the run's test probe as protocol v2 and check it against its stored output."""
    z = np.load(RUN / "embeddings.npz", allow_pickle=True)
    doc = json.loads((RUN / "protocol_v2_rep.json").read_text(encoding="utf-8"))
    scores = doc["scores"]
    x, y = z["cv_x"].astype(np.float64), z["cv_y"].astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        probe = pp.make_probe().fit(x, y)
    stored = dict(zip(scores["test_subjects"], scores["test_p"], strict=True))
    p_test = probe.predict_proba(z["test_x"].astype(np.float64))[:, 1]
    gap = max(abs(p - stored[str(s)]) for s, p in zip(z["test_subjects"], p_test, strict=True))
    if gap > 1e-4 or abs(pp.chosen_c(probe) - doc["test_C"]) > 1e-12:
        raise RuntimeError(f"refit probe differs from the stored one ({gap:.2g})")
    scaler, model = probe[0], probe[-1]
    i = [str(s) for s in z["cv_subjects"]].index(subject)
    xs = scaler.transform(x[i : i + 1])[0]
    logit = float(model.decision_function(xs[None])[0])
    j = scores["cv_subjects"].index(subject)
    oof = np.array(scores["cv_oof"])
    return {
        "x": x[i],
        "xs": xs,
        "w": model.coef_[0],
        "b": float(model.intercept_[0]),
        "z": logit,
        "p": 1 / (1 + np.exp(-logit)),
        "p_oof": float(oof[:, j].mean()),
        "y": int(y[i]),
        "C": pp.chosen_c(probe),
        "cv_C": doc["cv_C"],
        "threshold": float(doc["threshold_rep"]),
        "plan": np.array(scores["plan"]),
        "oof": oof,
        "cv_y": np.array(scores["cv_y"]),
        "n_lab": int(scores["n_lab"]),
        "test_p": np.array(scores["test_p"]),
        "test_y": np.array(scores["test_y"]),
        "auc_cv": doc["cv_rep"]["auc"],
        "auc_test": doc["test"]["auc"],
        "gap": gap,
    }


# ---------------------------------------------------------------- canvas primitives
def ty(t: float) -> float:
    """Canvas y of a distance ``t`` (inches) from the top of the figure."""
    return H - t


def tx(ax, x, t, s, **kw) -> None:
    kw.setdefault("color", TXT)
    kw.setdefault("fontsize", 9)
    kw.setdefault("va", "top")
    kw.setdefault("ha", "left")
    kw.setdefault("linespacing", 1.22)
    kw.setdefault("zorder", 20)
    ax.text(x, ty(t), s, **kw)


def arr(ax, x0, t0, x1, t1, color=MUTED, lw=1.5, ls="-") -> None:
    ax.annotate(
        "",
        (x1, ty(t1)),
        (x0, ty(t0)),
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "lw": lw,
            "ls": ls,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 13,
        },
        zorder=15,
    )


def op(ax, x0, x1, t, title, body="", color=INK) -> None:
    """Arrow from x0 to x1 at height t: what it does above (bold), how below (muted)."""
    arr(ax, x0, t, x1, t)
    xm = (x0 + x1) / 2
    tx(ax, xm, t - 0.08, title, ha="center", va="bottom", fontsize=8.6, weight="bold", color=color)
    if body:
        tx(ax, xm, t + 0.09, body, ha="center", fontsize=7.8, color=MUTED, linespacing=1.15)


def face(ax, img, a, b, origin, z, **kw) -> None:
    """Draw ``img`` on the parallelogram ``origin + u*a + v*b`` (columns along a, rows along b)."""
    tr = Affine2D.from_values(a[0], a[1], b[0], b[1], origin[0], origin[1]) + ax.transData
    ax.imshow(
        img,
        origin="lower",
        extent=(0, 1, 0, 1),
        transform=tr,
        interpolation="nearest",
        zorder=z,
        **kw,
    )


def outline(ax, x, yb, w, h, d, edge, lw, z, ls="-") -> None:
    p = [
        (x, yb),
        (x + w, yb),
        (x + w + d[0], yb + d[1]),
        (x + w + d[0], yb + h + d[1]),
        (x + d[0], yb + h + d[1]),
        (x, yb + h),
    ]
    ax.add_patch(Polygon(p, closed=True, fill=False, ec=edge, lw=lw, zorder=z, ls=ls))
    ax.plot([x + w, x + w, x], [yb, yb + h, yb + h], color=edge, lw=lw * 0.6, zorder=z, ls=ls)
    ax.plot(
        [x + w, x + w + d[0]], [yb + h, yb + h + d[1]], color=edge, lw=lw * 0.6, zorder=z, ls=ls
    )


def cube(ax, vol, x, yb, s, edge, *, cut=None, lw=1.5, z=3, **kw) -> tuple:
    """Draw a volume (X left-right, Y back-front, Z up) from plane ``cut`` (default: centre) on.

    Front face = the real slice at ``cut`` (Y across, Z up) at (x, yb), longer side s; top
    and right faces = the volume's own top and front faces behind it. Returns (w, h, depth).
    """
    nx, ny, nz = vol.shape
    cut = nx // 2 if cut is None else cut
    u = s / max(ny, nz)
    w, h = ny * u, nz * u
    d = DV * (nx - cut) * u * DEPTH
    kw.setdefault("cmap", "gray")
    if "norm" not in kw:
        kw.setdefault("vmin", 0.0)
        kw.setdefault("vmax", 1.0)
    face(ax, vol[cut].T, (w, 0), (0, h), (x, yb), z, **kw)
    face(ax, vol[cut:, :, -1], (w, 0), d, (x, yb + h), z, **kw)
    face(ax, vol[cut:, -1, :].T, d, (0, h), (x + w, yb), z, **kw)
    outline(ax, x, yb, w, h, d, edge, lw, z + 0.5)
    return w, h, d


def pair(ax, vol2, x, yb, s, edges, z=3, **kw) -> None:
    """Draw a 2-channel volume: channel 1 behind (up the depth axis), channel 0 in front."""
    o = DV * 0.52 * s
    cube(ax, vol2[1], x + o[0], yb + o[1], s, edges[1], z=z, **kw)
    cube(ax, vol2[0], x, yb, s, edges[0], z=z + 2, **kw)


def stack(ax, maps: np.ndarray, chans, x, yb, s, shared: float | None = None) -> None:
    """Draw some channels of a (C, n, n, n) tensor, one cube each, front to back."""
    for i in reversed(range(len(chans))):
        a = maps[chans[i]]
        vm = shared or float(np.abs(a).max()) or 1.0
        o = DV * 0.52 * s * i
        cube(
            ax,
            a,
            x + o[0],
            yb + o[1],
            s,
            INK,
            z=3 + 2 * (len(chans) - i),
            lw=1.1,
            cmap="RdBu_r",
            vmin=-vm,
            vmax=vm,
        )


def box3(ax, x, yb, w, h, color, *, depth=None, z=3, ls="-", edge=None) -> None:
    """Flat oblique box (schematic tensor without values)."""
    rgb = np.array(to_rgb(color))
    d = DV * (depth if depth is not None else h * DEPTH / 2)
    edge = edge or tuple(rgb * 0.55)
    ax.add_patch(
        Polygon(
            [
                (x, yb + h),
                (x + w, yb + h),
                (x + w + d[0], yb + h + d[1]),
                (x + d[0], yb + h + d[1]),
            ],
            fc=rgb + (1 - rgb) * 0.4,
            ec=edge,
            lw=1.0,
            zorder=z,
            ls=ls,
        )
    )
    ax.add_patch(
        Polygon(
            [
                (x + w, yb),
                (x + w + d[0], yb + d[1]),
                (x + w + d[0], yb + h + d[1]),
                (x + w, yb + h),
            ],
            fc=rgb * 0.8,
            ec=edge,
            lw=1.0,
            zorder=z,
            ls=ls,
        )
    )
    ax.add_patch(Rectangle((x, yb), w, h, fc=rgb, ec=edge, lw=1.0, zorder=z + 0.1, ls=ls))


def strip(ax, vec, x, yb, w, h, *, vmax=None, edge=INK, z=4) -> None:
    """Draw a 1D vector as a vertical strip (first element at the top)."""
    v = np.asarray(vec, dtype=float)
    vm = vmax or float(np.abs(v).max()) or 1.0
    ax.imshow(
        v[:, None],
        cmap="RdBu_r",
        vmin=-vm,
        vmax=vm,
        extent=(x, x + w, yb, yb + h),
        origin="upper",
        interpolation="nearest",
        zorder=z,
    )
    ax.add_patch(Rectangle((x, yb), w, h, fill=False, ec=edge, lw=1.2, zorder=z + 1))


def ghost_strip(ax, x, yb, w, h, z=4) -> None:
    """Draw a 1D vector without values (schematic)."""
    ax.add_patch(Rectangle((x, yb), w, h, fc="#ECEBE6", ec=MUTED, lw=1.1, ls="--", zorder=z))
    for k in range(1, int(h / 0.09)):
        ax.plot([x, x + w], [yb + k * 0.09] * 2, color="#D8D6CE", lw=0.6, zorder=z + 0.1)


def rbox(ax, x, t, w, h, text, *, fc="white", ec=INK, tc=TXT, fs=8.4, weight="normal", ls="-"):
    ax.add_patch(
        FancyBboxPatch(
            (x, ty(t + h)),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.07",
            fc=fc,
            ec=ec,
            lw=1.3,
            ls=ls,
            zorder=10,
        )
    )
    ax.text(
        x + w / 2,
        ty(t + h / 2),
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color=tc,
        weight=weight,
        linespacing=1.18,
        zorder=11,
    )


def section(ax, t, number, title, sub="") -> None:
    ax.add_patch(Circle((0.56, ty(t + 0.17)), 0.17, color=INK, zorder=10))
    ax.text(
        0.56,
        ty(t + 0.175),
        number,
        ha="center",
        va="center",
        color="white",
        fontsize=13,
        weight="bold",
        zorder=11,
    )
    tx(ax, 0.88, t + 0.02, title, fontsize=15.5, weight="bold", color=INK)
    if sub:
        tx(ax, 0.88, t + 0.37, sub, fontsize=9.4, color=MUTED)
    ax.plot([0.35, W - 0.35], [ty(t + 0.7)] * 2, color=RULE, lw=1.2, zorder=1)


def axes2d(fig, x, t, w, h):
    """Add a regular 2D axes at (x, t) inches from the top-left corner."""
    return fig.add_axes((x / W, (H - t - h) / H, w / W, h / H))


# ---------------------------------------------------------------- sections
def draw_header(ax, session: int, seed: int) -> None:
    ax.add_patch(Rectangle((0, ty(1.05)), W, 1.05, color=INK, zorder=1))
    ax.add_patch(Rectangle((0, ty(1.1)), W, 0.05, color=DINO, zorder=1))
    tx(
        ax,
        0.4,
        0.2,
        "Cómo va quedando un cubo de hipocampo: de la RM a P(AD), pasando por DINOv2",
        fontsize=20,
        weight="bold",
        color="white",
    )
    tx(
        ax,
        0.4,
        0.68,
        f"Una sesión de OASIS-3 (fila {session} del caché data/roi3d/hippo_s32) · receta geo_photo "
        f"de la corrida A_geoph_s1 · encoder: su profesor EMA (pesos reales, época 100) · sonda "
        f"de esa corrida · semilla de las vistas {seed}",
        fontsize=9.3,
        color="#C9D5E3",
    )
    # legend of the visual grammar
    t0 = 1.32
    tx(ax, 0.4, t0 + 0.03, "Cómo leerla:", fontsize=9.5, weight="bold", color=INK)
    lx = 1.55
    vol = np.linspace(0, 1, 8 * 8 * 8).reshape(8, 8, 8)
    cube(ax, vol * 0.0 + 0.55, lx, ty(t0 + 0.32), 0.27, INK, lw=1)
    tx(ax, lx + 0.42, t0 + 0.03, "cubo = volumen 3D (sus caras son cortes reales)", fontsize=9)
    lx += 4.25
    ax.add_patch(Rectangle((lx, ty(t0 + 0.3)), 0.27, 0.27, fc="#9AA3AD", ec=INK, lw=1, zorder=5))
    tx(ax, lx + 0.38, t0 + 0.03, "cuadrado = corte 2D", fontsize=9)
    lx += 2.0
    strip(ax, np.sin(np.arange(12)), lx, ty(t0 + 0.33), 0.1, 0.33)
    tx(ax, lx + 0.22, t0 + 0.03, "tira = vector 1D", fontsize=9)
    lx += 1.75
    ax.add_patch(Circle((lx + 0.13, ty(t0 + 0.15)), 0.13, fc="white", ec=INK, lw=1.2, zorder=5))
    tx(ax, lx + 0.36, t0 + 0.03, "círculo = un número", fontsize=9)
    lx += 2.05
    ghost_strip(ax, lx, ty(t0 + 0.33), 0.1, 0.33)
    tx(ax, lx + 0.22, t0 + 0.03, "gris punteado = esquema sin valores", fontsize=9)


def draw_ingest(ax, fig, t: float, d: dict, cube38: np.ndarray) -> None:
    section(
        ax,
        t,
        "1",
        "De la RM al cubo del caché",
        "La RM llega registrada a MNI (2 mm) y normalizada a [0, 1] con sus percentiles 1–99 "
        "(solo cerebro); el cubo se corta siempre en la misma posición.",
    )
    c = t + 0.95
    vol, roi, m, size = d["vol"], d["roi"], d["margin"], d["size"]
    cx, cy, _ = d["center"]["left"]
    (x0, y0, z0), (x1, y1, z1) = d["box"]
    sub = vol[x0:x1, y0:y1, z0:z1]
    # the MNI volume as a block cut through the left hippocampus
    bx, byb = 0.6, ty(c + 2.8)
    w, h, _ = cube(ax, sub, bx, byb, 2.25, INK, cut=cx - x0, lw=1.6)
    u = 2.25 / max(sub.shape[1], sub.shape[2])
    st = d["starts"]["left"]
    ax.contour(
        (roi[cx, y0:y1, z0:z1] == 17).T.astype(float),
        levels=[0.5],
        colors=[HIPPO],
        linewidths=1.0,
        extent=(bx, bx + w, byb, byb + h),
        zorder=9,
    )
    ax.add_patch(
        Rectangle(
            (bx + (st[1] - y0) * u, byb + (st[2] - z0) * u),
            size * u,
            size * u,
            fill=False,
            ec=LEFT,
            lw=1.8,
            zorder=9,
        )
    )
    ax.add_patch(
        Rectangle(
            (bx + (st[1] - m - y0) * u, byb + (st[2] - m - z0) * u),
            (size + 2 * m) * u,
            (size + 2 * m) * u,
            fill=False,
            ec=LEFT,
            lw=0.9,
            ls=":",
            zorder=9,
        )
    )
    tx(ax, 0.6, c, "RM T1 3D · 97 × 115 × 97 vóxeles de 2 mm", fontsize=9.5, weight="bold")
    tx(
        ax,
        0.6,
        c + 2.88,
        "cara frontal = corte sagital por el hipocampo izq.",
        fontsize=8,
        color=MUTED,
    )
    # a coronal slice (2D) with both cubes
    a2 = axes2d(fig, 4.15, c + 0.3, 2.25, 2.25)
    a2.imshow(vol[:, cy, :].T, cmap="gray", vmin=0, vmax=1, origin="lower")
    for label in (17, 53):
        a2.contour(
            (roi[:, cy, :] == label).T.astype(float), levels=[0.5], colors=[HIPPO], linewidths=0.9
        )
    for side, color in (("left", LEFT), ("right", RIGHT)):
        sx, _, sz = d["starts"][side]
        a2.add_patch(Rectangle((sx - 0.5, sz - 0.5), size, size, fill=False, ec=color, lw=1.8))
        a2.add_patch(
            Rectangle(
                (sx - m - 0.5, sz - m - 0.5),
                size + 2 * m,
                size + 2 * m,
                fill=False,
                ec=color,
                lw=0.9,
                ls=":",
            )
        )
    a2.set_xlim(x0, x1)
    a2.set_ylim(z0, z1)
    a2.set_xticks([])
    a2.set_yticks([])
    tx(ax, 4.15, c, "corte coronal (2D) con los dos cubos", fontsize=9.5, weight="bold")
    tx(ax, 4.15, c + 2.62, "caja llena = 32³ (64 mm) · punteada = 38³", fontsize=8, color=MUTED)
    op(ax, 6.55, 7.25, c + 1.45, "cortar", "38³ en la posición\nfija; el derecho\nse espeja")
    # the two cached cubes
    mask = d["roi38"]
    for ch, (x, color, name) in enumerate(
        ((7.45, LEFT, "canal 0 · hipocampo izq."), (9.5, RIGHT, "canal 1 · hipoc. der. espejado"))
    ):
        yb = ty(c + 2.45)
        cube(ax, cube38[ch], x, yb, 1.45, color, lw=2)
        half = cube38.shape[1] // 2
        ax.contour(
            mask[ch][half].T,
            levels=[0.5],
            colors=[HIPPO],
            linewidths=0.9,
            extent=(x, x + 1.45, yb, yb + 1.45),
            zorder=9,
        )
        s32 = 1.45 * size / cube38.shape[-1]
        ax.add_patch(
            Rectangle(
                (x + 1.45 * m / cube38.shape[-1], yb + 1.45 * m / cube38.shape[-1]),
                s32,
                s32,
                fill=False,
                ec="white",
                lw=0.9,
                ls="--",
                zorder=9,
            )
        )
        tx(ax, x, c + 0.22, name, fontsize=9, weight="bold", color=color)
        tx(ax, x, c + 2.52, "38 × 38 × 38", fontsize=8.4, color=MUTED)
    tx(
        ax,
        7.45,
        c + 2.75,
        "= un tensor 2 × 38³ por sesión (float16), guardado en el caché",
        fontsize=8.6,
        weight="bold",
        color=INK,
    )
    tx(
        ax,
        11.85,
        c + 0.2,
        "• 38 ≈ 32 × 1.2: margen para recortar\n  y girar sin salirse.\n"
        "• Discontinua blanca = los 32³ centrales\n  que lee la sonda.\n"
        "• Ámbar = contorno del hipocampo\n  (FreeSurfer, solo para mostrarlo:\n  la red no lo recibe).\n"
        "• El derecho se espeja: los dos canales\n  quedan con la misma orientación.\n"
        "• La posición es el centroide del\n  hipocampo promediado en train.",
        fontsize=8.8,
    )


STEP_TITLES = (
    ("cubo", "cubo del caché"),
    ("sesgo", "1 · campo de sesgo"),
    ("crop", "2 · recorte al azar"),
    ("a32", "3 · llevado a 32³"),
    ("swap", "4 · intercambio izq./der."),
    ("giro", "5 · giro 3D"),
    ("blur", "6 · desenfoque"),
    ("vista", "7 · intensidad = vista"),
)


def draw_views(ax, t: float, pairs: list[tuple[dict, dict]]) -> None:
    section(
        ax,
        t,
        "2",
        "Dos vistas al azar del mismo cubo (receta geo_photo)",
        "Código real de entrenamiento (ROIView3DTransform), paso a paso con sus mismos "
        "sorteos. Cada paso transforma el tensor 2 × n³ entero (atrás, el canal 1).",
    )
    fields = []
    for steps, _ in pairs:
        clean, biased = steps["cubo"].numpy(), steps["sesgo"].numpy()
        fields.append(np.where(clean > 0.05, biased / np.maximum(clean, 1e-6), np.nan))
    norm = TwoSlopeNorm(
        vcenter=1.0,
        vmin=min(float(np.nanmin(f)) for f in fields),
        vmax=max(float(np.nanmax(f)) for f in fields),
    )
    fcmap = plt.get_cmap("RdBu_r").copy()
    fcmap.set_bad("#E9E7E0")
    s, step = 0.9, 1.8
    for r, (steps, p) in enumerate(pairs):
        top = t + 0.95 + r * 2.55
        tx(ax, 0.4, top + 0.6, f"vista {r + 1}", fontsize=13, weight="bold", color=DINO)
        tx(ax, 0.4, top + 0.92, "→ alumno y\n    profesor", fontsize=8.4, color=MUTED)
        o, side = p["o"], p["side"]
        rx, ry, rz = p["angles"]
        lo, hi = np.nanmin(fields[r]), np.nanmax(fields[r])
        captions = {
            "cubo": "2 × 38³",
            "sesgo": f"v × exp(polinomio de\ngrado 2): ×{lo:.2f} a ×{hi:.2f}\n(rojo > 1 > azul)",
            "crop": f"sub-cubo de {side}³ en\n({o[0]}, {o[1]}, {o[2]}); lado al\nazar entre 32 y 35",
            "a32": f"{side}³ → 32³ trilineal:\ncada vóxel nuevo mezcla\nsus 8 vecinos (×{32 / side:.2f})",
            "swap": "sí: canal 0 ↔ canal 1\n(= voltear la cabeza)"
            if p["swap"]
            else "no (pasa con p = 0.5)",
            "giro": f"{rx:+.1f}°, {ry:+.1f}°, {rz:+.1f}°".replace("-", "−")
            + "\nen x, y, z alrededor\ndel centro (≤ ±5°)",
            "blur": f"gaussiano 3D,\nσ = {p['sigma']:.2f} vóxeles"
            if p["sigma"] is not None
            else "no (pasa con p = 0.3)",
            "vista": f"× {p['k']:.3f} y recorte\na [0, 1] → vista {r + 1}:\n2 × 32³",
        }
        for j, (key, title) in enumerate(STEP_TITLES):
            x = 1.45 + j * step
            yb = ty(top + 1.62)
            swapped = p["swap"] and j >= 4
            edges = (RIGHT, LEFT) if swapped else (LEFT, RIGHT)
            if key == "sesgo":
                pair(ax, fields[r], x, yb, s, edges, cmap=fcmap, norm=norm)
            elif key == "crop":
                vol = steps["crop"].numpy()
                full = DV * s * DEPTH / 2
                for ch, z in ((1, 3), (0, 6)):
                    shift = DV * 0.52 * s if ch == 1 else np.zeros(2)
                    ox, oy = x + shift[0], yb + shift[1]
                    outline(ax, ox, oy, s, s, full, edges[ch], 0.9, z + 0.5, ls=(0, (2, 2)))
                    k = s / 38
                    dz = full * ((o[0] + side / 2 - 19) / 19)
                    cube(
                        ax,
                        vol[ch],
                        ox + o[1] * k + dz[0],
                        oy + o[2] * k + dz[1],
                        side * k,
                        edges[ch],
                        z=z + 1,
                        lw=1.4,
                    )
            else:
                pair(ax, steps[key].numpy(), x, yb, s, edges)
            tx(ax, x, top, title, fontsize=8.8, weight="bold")
            tx(ax, x, top + 1.72, captions[key], fontsize=7.9, color=MUTED, linespacing=1.15)
            if j:
                arr(ax, x - step + 1.5, top + 1.05, x - 0.06, top + 1.05)


def draw_encoder(
    ax,
    t: float,
    view1: np.ndarray,
    outs: list,
    embs: dict,
    sims: dict,
    n_other: int,
    n_params: float,
) -> None:
    section(
        ax,
        t,
        "3",
        "El encoder ConvNeXt-T 3D: arquitectura y cómo va quedando el cubo",
        "Tensor real tras cada grupo de capas para la vista 1 (pesos finales del profesor EMA). "
        "Cada cubo es un canal; se dibujan 3 (los de más contraste). Rojo / azul = activación "
        "+ / −.",
    )
    xs = [0.6, 3.72, 6.84, 9.96, 13.08]
    rows = [t + 0.95, t + 3.3]
    sizes = {32: 1.0, 8: 0.8, 4: 0.64, 2: 0.56, 1: 0.42}

    def picks(a: np.ndarray) -> list[int]:
        spread = a.reshape(a.shape[0], -1)
        score = spread.std(axis=1) if spread.shape[1] > 1 else np.abs(spread[:, 0])
        return list(np.argsort(score)[::-1][:3])

    tensors = [
        ("input", None, "2 × 32³", "vista 1"),
        ("t", 0, "96 × 8³", "tras el stem"),
        ("t", 1, "96 × 8³", "tras la etapa 1"),
        ("t", 2, "192 × 4³", "tras la bajada 1"),
        ("t", 3, "192 × 4³", "tras la etapa 2"),
        ("t", 4, "384 × 2³", "tras la bajada 2"),
        ("t", 5, "384 × 2³", "tras la etapa 3"),
        ("t", 6, "768 × 1³", "tras la bajada 3"),
        ("t", 7, "768 × 1³", "tras la etapa 4"),
        ("vec", None, "768", "vector 1D: el embedding"),
    ]
    ops = [
        (
            "stem",
            "conv 4×4×4, paso 4\n2 → 96 canales + LN:\n4³ × 2 = 128 valores\n→ 1 vóxel de 96",
        ),
        ("etapa 1 · 3 bloques", "ConvNeXt (ver abajo);\nel tamaño no cambia"),
        ("bajada 1", "LN + conv 2×2×2,\npaso 2: 96 → 192;\ncada 2³ vóxeles → 1"),
        ("etapa 2 · 3 bloques", "el tamaño no cambia"),
        None,
        ("etapa 3 · 9 bloques", "el tamaño no cambia"),
        ("bajada 3", "LN + conv 2×2×2,\npaso 2: 384 → 768;\n2³ → 1³"),
        ("etapa 4 · 3 bloques", "el tamaño no cambia"),
        ("promedio global", "por canal sobre sus\nvóxeles (con 1³ queda\nel mismo valor)"),
    ]
    for i, (kind, k, shape, sub) in enumerate(tensors):
        top, x = rows[i // 5], xs[i % 5]
        yb = ty(top + 1.75)
        if kind == "input":
            pair(ax, view1, x, yb, sizes[32], (LEFT, RIGHT))
            lab = "(sus 2 canales)"
        elif kind == "t":
            a = outs[k]
            n = a.shape[-1]
            shared = float(np.abs(a).max()) if n == 1 else None
            stack(ax, a, picks(a), x, yb, sizes[n], shared)
            lab = f"(3 de {a.shape[0]} canales)"
        else:
            strip(ax, embs["vista 1"], x + 0.35, yb, 0.26, 1.55, edge=DINO)
            lab = ""
        tx(ax, x, top + 1.85, shape, fontsize=10, weight="bold", color=INK)
        tx(ax, x, top + 2.08, f"{sub} {lab}".strip(), fontsize=8, color=MUTED)
        if i % 5 and ops[i - 1] is not None:
            title, body = ops[i - 1]
            op(ax, xs[i % 5 - 1] + 1.8, x - 0.12, top + 1.0, title, body)
    # snake connector from row A to row B: the second downsampling
    ya, yb_ = rows[0] + 2.47, rows[1] + 0.72
    xa, xb = xs[4] + 0.75, xs[0] + 0.55
    ax.plot([xa, xa, xb], [ty(rows[0] + 2.3), ty(ya), ty(ya)], color=MUTED, lw=1.5, zorder=15)
    arr(ax, xb, ya, xb, yb_)
    tx(
        ax,
        (xa + xb) / 2,
        ya - 0.06,
        "bajada 2",
        ha="center",
        va="bottom",
        fontsize=8.6,
        weight="bold",
        color=INK,
    )
    tx(
        ax,
        (xa + xb) / 2,
        ya + 0.08,
        "LN + conv 2×2×2, paso 2: 192 → 384 canales; 4³ → 2³",
        ha="center",
        fontsize=7.8,
        color=MUTED,
    )
    draw_block(ax, t + 5.85, n_params)
    draw_vectors(ax, t + 5.8, embs, sims, n_other)


def draw_block(ax, t: float, n_params: float) -> None:
    tx(
        ax,
        0.6,
        t,
        "Un bloque ConvNeXt por dentro (ejemplo: etapa 1, C = 96 canales, n = 8)",
        fontsize=10.5,
        weight="bold",
        color=INK,
    )
    mid = t + 1.05
    yb = ty(t + 1.4)

    def tensor(x, w, label):
        box3(ax, x, yb, w, 0.7, TENSOR, ls="--", edge=MUTED)
        tx(ax, x, t + 1.5, label, fontsize=8, color=MUTED)

    tensor(0.6, 0.7, "x: 96 × 8³")
    rbox(
        ax,
        1.62,
        mid - 0.42,
        1.3,
        0.84,
        "conv 7×7×7\npor canal (cada uno\nsu filtro): mezcla\nvecinos",
        fs=7.6,
    )
    arr(ax, 1.5, mid, 1.62, mid)
    tensor(3.12, 0.7, "96 × 8³")
    arr(ax, 2.92, mid, 3.1, mid)
    rbox(
        ax, 4.1, mid - 0.42, 1.05, 0.84, "LayerNorm\nen cada vóxel,\nsobre los\n96 canales", fs=7.6
    )
    arr(ax, 3.98, mid, 4.1, mid)
    rbox(ax, 5.3, mid - 0.42, 1.05, 0.84, "lineal\n96 → 384\n+ GELU\n(conv 1×1×1)", fs=7.6)
    arr(ax, 5.15, mid, 5.3, mid)
    tensor(6.5, 1.25, "384 × 8³")
    arr(ax, 6.35, mid, 6.5, mid)
    rbox(ax, 8.15, mid - 0.42, 1.0, 0.84, "lineal\n384 → 96\n(conv 1×1×1)", fs=7.6)
    arr(ax, 8.02, mid, 8.15, mid)
    rbox(ax, 9.3, mid - 0.42, 0.9, 0.84, "× γ\n(escala\naprendida\npor canal)", fs=7.6)
    arr(ax, 9.15, mid, 9.3, mid)
    ax.add_patch(Circle((10.55, ty(mid)), 0.17, fc="white", ec=INK, lw=1.4, zorder=12))
    ax.text(10.55, ty(mid), "+", ha="center", va="center", fontsize=13, weight="bold", zorder=13)
    arr(ax, 10.2, mid, 10.38, mid)
    arr(ax, 10.72, mid, 10.95, mid)
    tensor(11.0, 0.7, "salida: 96 × 8³")
    ax.plot(
        [0.95, 0.95, 10.55],
        [ty(t + 0.62) - 0.05, ty(t + 0.42), ty(t + 0.42)],
        color=DINO,
        lw=1.5,
        zorder=15,
    )
    arr(ax, 10.55, t + 0.42, 10.55, mid - 0.18, color=DINO)
    tx(
        ax,
        5.6,
        t + 0.37,
        "suma residual: la entrada x se suma tal cual a la salida",
        ha="center",
        va="bottom",
        fontsize=7.9,
        color=DINO,
    )
    tx(
        ax,
        0.6,
        t + 1.82,
        "Se repite 3 + 3 + 9 + 3 = 18 veces. La conv 7×7×7 (relleno 3) mira los 7³ vecinos de "
        "cada vóxel: en 8³ casi todo el cubo, en 2³ y 1³ todo. El lineal → GELU → lineal mezcla "
        "los canales\nde cada vóxel por separado. Pesos de partida: ConvNeXt-T 2D de ImageNet-1k "
        "inflada a 3D (cada filtro k×k se copia k veces en profundidad y se divide por k; la "
        "primera capa suma R, G y B\ny lo reparte entre los 2 canales); DINOv2 los ajusta 100 "
        f"épocas. {n_params / 1e6:.1f} M parámetros.",
        fontsize=8.4,
        color=TXT,
    )


def draw_vectors(ax, t: float, embs: dict, sims: dict, n_other: int) -> None:
    x0 = 12.25
    ax.add_patch(
        FancyBboxPatch(
            (x0, ty(t + 2.45)),
            W - 0.35 - x0,
            2.45,
            boxstyle="round,pad=0,rounding_size=0.06",
            fc=SOFT,
            ec="none",
            zorder=1,
        )
    )
    tx(ax, x0 + 0.15, t + 0.1, "Los 768-d de cada entrada", fontsize=9.6, weight="bold")
    vm = float(np.percentile(np.abs(np.concatenate(list(embs.values()))), 99))
    for i, (name, color) in enumerate(
        (("vista 1", DINO), ("vista 2", DINO), ("cubo central", INK))
    ):
        x = x0 + 0.2 + i * 0.5
        strip(ax, embs[name], x, ty(t + 2.05), 0.2, 1.6, vmax=vm, edge=color)
        tx(ax, x + 0.1, t + 2.1, name.replace("cubo ", ""), fontsize=7.4, ha="center", color=color)
    others = sims["others"]
    beaten = 100 * float(np.mean(others < min(sims["v1_c"], sims["v2_c"])))
    median = f"{np.median(others):.2f}".replace("-", "−")
    tx(
        ax,
        x0 + 1.72,
        t + 0.45,
        f"coseno (centrado):\nvista 1 ↔ vista 2: {sims['v1_v2']:.2f}\n"
        f"vista 1 ↔ central: {sims['v1_c']:.2f}\nvista 2 ↔ central: {sims['v2_c']:.2f}\n\n"
        f"central ↔ {n_other} sesiones\nde otros sujetos: mediana\n{median}. Las 2 vistas se\n"
        f"parecen al central más\nque el {beaten:.0f} % de ellas.",
        fontsize=7.9,
        color=TXT,
    )


def draw_head(ax, t: float) -> None:
    section(
        ax,
        t,
        "4",
        "Cabeza DINOv2 y pérdida (solo para pre-entrenar)",
        "Esquema: la cabeza no se exportó, así que no hay valores. Después se descarta y la "
        "sonda lee el 768-d del encoder congelado.",
    )
    c = t + 0.95
    mid = c + 0.95

    def vec(x, n, label, h):
        ghost_strip(ax, x, ty(mid + h / 2), 0.2, h)
        tx(ax, x + 0.1, mid + h / 2 + 0.06, label, ha="center", fontsize=7.8, color=MUTED)

    vec(0.7, 768, "768\n(encoder)", 1.1)
    op(ax, 1.0, 1.95, mid, "lineal", "768 → 2048\n+ BN + GELU")
    vec(2.05, 2048, "2048", 1.6)
    op(ax, 2.35, 3.3, mid, "lineal", "2048 → 2048\n+ BN + GELU")
    vec(3.4, 2048, "2048", 1.6)
    op(ax, 3.7, 4.55, mid, "lineal", "2048 → 256")
    vec(4.65, 256, "256", 0.65)
    op(ax, 4.95, 5.85, mid, "÷ su largo", "(norma L2 = 1)")
    vec(5.95, 256, "256\nlargo 1", 0.65)
    op(ax, 6.25, 6.95, mid, "contra", "")
    mx = 7.05
    ax.add_patch(
        Rectangle(
            (mx, ty(mid + 0.45)), 0.9, 0.9, fc="#ECEBE6", ec=MUTED, lw=1.1, ls="--", zorder=4
        )
    )
    for k in range(1, 8):
        ax.plot(
            [mx, mx + 0.9], [ty(mid + 0.45) + k * 0.1125] * 2, color="#D8D6CE", lw=0.6, zorder=5
        )
        ax.plot(
            [mx + k * 0.1125] * 2,
            [ty(mid + 0.45), ty(mid - 0.45)],
            color="#D8D6CE",
            lw=0.6,
            zorder=5,
        )
    tx(
        ax,
        mx + 0.45,
        mid + 0.51,
        "256 prototipos\n× 256 (matriz 2D,\nfilas de largo 1)",
        ha="center",
        fontsize=7.8,
        color=MUTED,
    )
    op(ax, 8.05, 8.95, mid, "= cosenos", "producto punto\ncon cada fila")
    vec(9.05, 256, "s: 256\npuntajes", 0.65)
    # student and teacher read the scores differently
    arr(ax, 9.35, mid - 0.15, 10.75, c + 0.35)
    arr(ax, 9.35, mid + 0.15, 10.75, c + 1.55)
    tx(
        ax,
        9.95,
        c + 0.1,
        "alumno: softmax(s / 0.1)",
        ha="center",
        fontsize=8.2,
        weight="bold",
        color=INK,
    )
    tx(
        ax,
        9.95,
        c + 1.78,
        "profesor: Sinkhorn-Knopp\n(s / 0.01), 3 iteraciones",
        ha="center",
        fontsize=8.2,
        weight="bold",
        color=INK,
    )
    ghost_strip(ax, 10.85, ty(c + 0.68), 0.2, 0.65)
    tx(ax, 11.15, c + 0.1, "p: probabilidades\n(suman 1)", fontsize=7.8, color=MUTED)
    ghost_strip(ax, 10.85, ty(c + 1.88), 0.2, 0.65)
    tx(
        ax,
        11.15,
        c + 1.3,
        "q: casi un solo\nprototipo por cubo;\nmasa pareja entre\nprototipos en el lote",
        fontsize=7.8,
        color=MUTED,
    )
    arr(ax, 12.45, c + 0.45, 12.75, c + 0.75)
    arr(ax, 12.45, c + 1.55, 12.75, c + 1.25)
    rbox(
        ax,
        12.8,
        c + 0.3,
        2.85,
        1.4,
        "pérdida\n−Σₖ qₖ · log pₖ\n(q de una vista contra p de la\notra, en los dos sentidos)\n"
        "+ 0.1 · KoLeo",
        fc=DINO,
        ec=DINO,
        tc="white",
        fs=8.4,
    )
    tx(
        ax,
        0.6,
        c + 2.25,
        "El profesor es una copia del alumno (encoder + cabeza) que no recibe gradiente: "
        "θ_prof ← m · θ_prof + (1 − m) · θ_alumno, con m de 0.99 a 1 (coseno). KoLeo = − promedio "
        "de log(distancia al vecino más cercano)\nde los 768-d normalizados del alumno en el lote: "
        "los separa para que no colapsen. Lote de 64 cubos, AdamW lr 2·10⁻⁴, 100 épocas.",
        fontsize=8.4,
    )


def draw_probe(ax, fig, t: float, central: np.ndarray, pr: dict) -> None:
    section(
        ax,
        t,
        "5",
        "La sonda logística: de un cubo a P(AD)",
        "Evaluación con el encoder congelado. Es la sonda real de esta corrida (semilla 1): "
        "ajustada como el protocolo v2 y comprobada contra sus probabilidades guardadas.",
    )
    c = t + 0.95
    mid = c + 0.95
    pair(ax, central, 0.6, ty(c + 1.6), 0.85, (LEFT, RIGHT))
    tx(
        ax,
        0.6,
        c + 1.72,
        "cubo central 2 × 32³\nsin aumentos (sesión\nprimaria del sujeto)",
        fontsize=7.9,
        color=MUTED,
    )
    op(ax, 2.05, 2.95, mid, "encoder", "congelado\n(sección 3)")
    vm = float(np.abs(pr["x"]).max())
    strip(ax, pr["x"], 3.05, ty(c + 1.7), 0.22, 1.5, vmax=vm)
    tx(ax, 3.16, c + 1.77, "x\n768", ha="center", fontsize=8, color=MUTED)
    op(
        ax,
        3.37,
        4.6,
        mid,
        "estandarizar",
        "x′ = (x − μ) / σ\nμ, σ: de los 240\nsujetos de la sonda",
    )
    strip(ax, pr["xs"], 4.7, ty(c + 1.7), 0.22, 1.5, vmax=3.0)
    tx(ax, 4.81, c + 1.77, "x′\n768", ha="center", fontsize=8, color=MUTED)
    tx(ax, 5.13, mid - 0.2, "×", fontsize=15, ha="center", color=INK)
    tx(ax, 5.13, mid + 0.12, "uno a\nuno", fontsize=7, ha="center", color=MUTED)
    strip(ax, pr["w"], 5.35, ty(c + 1.7), 0.22, 1.5, edge=AD_C)
    tx(ax, 5.46, c + 1.77, "w: 768\npesos", ha="center", fontsize=8, color=AD_C)
    b = f"{pr['b']:+.2f}".replace("-", "−")
    tx(ax, 5.75, mid - 0.1, f"+ b\n({b})", fontsize=8.4, color=INK)
    op(ax, 6.4, 7.15, mid, "sumar", "los 768\nproductos\n+ b = z")
    ax.add_patch(Circle((7.5, ty(mid)), 0.32, fc="white", ec=INK, lw=1.5, zorder=12))
    ax.text(
        7.5,
        ty(mid),
        f"{pr['z']:.2f}",
        ha="center",
        va="center",
        fontsize=9.5,
        weight="bold",
        zorder=13,
    )
    arr(ax, 7.84, mid, 8.25, mid)
    sg = axes2d(fig, 8.85, c + 0.15, 1.8, 1.45)
    zz = np.linspace(-6, 6, 200)
    sg.plot(zz, 1 / (1 + np.exp(-zz)), color=INK, lw=1.6)
    sg.axhline(pr["threshold"], color=MUTED, lw=1, ls="--")
    sg.scatter(
        [pr["z"]],
        [pr["p"]],
        s=40,
        color=AD_C if pr["p"] >= pr["threshold"] else HC_C,
        zorder=5,
        edgecolor="white",
    )
    sg.set_xlabel("z", fontsize=8, labelpad=1)
    sg.set_ylabel("P(AD)", fontsize=8, labelpad=1)
    sg.tick_params(labelsize=7)
    sg.set_ylim(0, 1)
    sg.set_title("P(AD) = 1 / (1 + e⁻ᶻ)", fontsize=8.6, pad=3)
    for spine in ("top", "right"):
        sg.spines[spine].set_visible(False)
    op(ax, 10.78, 11.5, mid, "umbral", f"{pr['threshold']:.3f}: máx.\nF1-macro en\nla CV")
    verdict = "AD" if pr["p"] >= pr["threshold"] else "HC"
    rbox(
        ax,
        11.6,
        mid - 0.32,
        0.95,
        0.64,
        verdict,
        fc=AD_C if verdict == "AD" else HC_C,
        ec="none",
        tc="white",
        fs=13,
        weight="bold",
    )
    truth = "AD" if pr["y"] == 1 else "HC"
    tx(
        ax,
        12.75,
        c + 0.25,
        f"Este sujeto es {truth} y está entre los\n240 que ajustaron la sonda:\n"
        f"• sonda final (lo vio): P = {pr['p']:.2f}\n"
        f"• fuera de pliegue (los 5 modelos\n  que no lo vieron): P = {pr['p_oof']:.2f}\n"
        f"• umbral {pr['threshold']:.3f} → {verdict}",
        fontsize=8.6,
    )
    # how w and b are learned, the CV plan, and the scores it produces
    c2 = c + 2.5
    tx(ax, 0.6, c2, "Cómo se aprenden w y b", fontsize=10.5, weight="bold", color=INK)
    counts = ", ".join(
        f"{k} ({v})" for k, v in sorted(pr["cv_C"].items(), key=lambda kv: float(kv[0]))
    )
    tx(
        ax,
        0.6,
        c2 + 0.35,
        f"• 240 sujetos etiquetados (120 AD + 120 HC),\n  una sesión por sujeto (la primaria).\n"
        f"• Minimiza  Σᵢ log-loss(yᵢ, Pᵢ) + ‖w‖² / (2C),\n  con clases balanceadas.\n"
        f"• C entre 10⁻⁵ y 1 (10 valores), elegido por una\n  CV interna de 3 pliegues con "
        f"log-loss. Aquí\n  C = {pr['C']:g} (pesos chicos: sonda simple);\n  en los 25 pliegues: {counts}.\n"
        f"• Test: una sola sonda con los 240 → 350\n  sujetos, una vez, con el umbral de la CV.\n"
        f"• Lo único que se aprende: 768 pesos + b.",
        fontsize=8.5,
    )
    plan, n_lab = pr["plan"], pr["n_lab"]
    order = np.concatenate(
        [
            np.argsort(plan[0, :n_lab], kind="stable"),
            n_lab + np.argsort(plan[0, n_lab:], kind="stable"),
        ]
    )
    gp = axes2d(fig, 5.0, c2 + 0.45, 4.9, 1.4)
    colors = ListedColormap(["#3D5A80", "#7D97B8", "#EDA100", "#1BAF7A", "#EB6834"])
    gp.imshow(
        plan[:, order], aspect="auto", cmap=colors, vmin=-0.5, vmax=4.5, interpolation="nearest"
    )
    gp.axvline(n_lab - 0.5, color="white", lw=3)
    gp.set_yticks(
        range(plan.shape[0]), [f"rep. {i + 1}" for i in range(plan.shape[0])], fontsize=7.5
    )
    gp.set_xticks(
        [n_lab / 2, n_lab + (plan.shape[1] - n_lab) / 2],
        [
            f"{n_lab} etiquetados: ajustan y se predicen",
            f"{plan.shape[1] - n_lab} HC del pool: solo se predicen",
        ],
        fontsize=7.5,
    )
    gp.tick_params(length=0)
    tx(
        ax,
        5.0,
        c2 + 0.05,
        "La CV: 5 pliegues × 5 repeticiones (color = pliegue; cada columna, un sujeto)",
        fontsize=8.8,
        weight="bold",
    )
    tx(
        ax,
        5.0,
        c2 + 2.3,
        "En cada repetición, el pliegue k se predice con una sonda ajustada en los etiquetados de "
        "los\notros 4 (192). Cada sujeto recibe 5 predicciones, siempre de modelos que no lo "
        "vieron.\nColumnas ordenadas por su pliegue en la rep. 1; las demás repeticiones barajan "
        "de nuevo.",
        fontsize=7.9,
        color=MUTED,
    )
    dp = axes2d(fig, 10.55, c2 + 0.45, 5.05, 1.4)
    rng = np.random.default_rng(0)
    cv_p = pr["oof"].mean(axis=0)
    groups = [
        ("CV · HC", cv_p[pr["cv_y"] == 0], HC_C),
        ("CV · AD", cv_p[pr["cv_y"] == 1], AD_C),
        ("test · HC", pr["test_p"][pr["test_y"] == 0], HC_C),
        ("test · AD", pr["test_p"][pr["test_y"] == 1], AD_C),
    ]
    for i, (_, vals, color) in enumerate(groups):
        dp.scatter(
            vals, i + rng.uniform(-0.28, 0.28, len(vals)), s=5, color=color, alpha=0.55, lw=0
        )
    dp.axvline(pr["threshold"], color=INK, lw=1, ls="--")
    dp.set_yticks(range(4), [g[0] for g in groups], fontsize=7.5)
    dp.set_xlim(0, 1)
    dp.set_xlabel("P(AD)", fontsize=8, labelpad=1)
    dp.tick_params(labelsize=7)
    for spine in ("top", "right"):
        dp.spines[spine].set_visible(False)
    tx(
        ax,
        10.55,
        c2 + 0.05,
        f"P(AD) que produce: AUROC CV {pr['auc_cv']:.3f} · test {pr['auc_test']:.3f}",
        fontsize=8.8,
        weight="bold",
    )
    tx(
        ax,
        10.55,
        c2 + 2.3,
        f"CV: n = {len(cv_p)} (promedio de las 5 repeticiones por sujeto); test: n = "
        f"{len(pr['test_p'])}.\nLínea = umbral {pr['threshold']:.3f}. Semilla 1 (el póster usa "
        "el ensamble de 3).",
        fontsize=7.9,
        color=MUTED,
    )


# ---------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--session", type=int, default=0, help="row of the cube cache")
    parser.add_argument("--seed", type=int, default=None, help="random seed of the two views")
    args = parser.parse_args()

    meta = json.loads(CACHE.with_suffix(".json").read_text(encoding="utf-8"))
    idx = meta["idx"][args.session]
    subject = subject_of(idx)
    cache = np.load(CACHE.with_suffix(".npy"), mmap_mode="r")
    cube38 = np.asarray(cache[args.session], dtype=np.float32)
    d = pci.load(args.session)
    e = d["extract"]
    st = {s: d["starts"][s] - d["margin"] for s in ("left", "right")}
    sl = {s: tuple(slice(a, a + e) for a in st[s]) for s in st}
    d["roi38"] = np.stack(
        [d["roi"][sl["left"]] == 17, np.flip(d["roi"][sl["right"]] == 53, axis=0)]
    ).astype(float)

    t = run_transform()
    cube = torch.from_numpy(cube38)
    seed = pick_seed(t, cube) if args.seed is None else args.seed
    pairs = views(t, cube, seed)
    print("seed", seed, "draws", [p for _, p in pairs])

    encoder = load_teacher(RUN / "encoder.pt")
    n_params = sum(p.numel() for p in encoder.parameters())
    central = ROIEval3D(32)(cube)
    embs, outs = {}, None
    for name, x in (
        ("vista 1", pairs[0][0]["vista"]),
        ("vista 2", pairs[1][0]["vista"]),
        ("cubo central", central),
    ):
        layers, embs[name] = layer_outputs(encoder, x)
        if name == "vista 1":
            outs = layers
    sims = similarities(embs, idx, subject)
    pr = probe_data(subject)
    print(
        "params",
        n_params,
        "cos",
        {k: v for k, v in sims.items() if k != "others"},
        "probe C",
        pr["C"],
        "test gap",
        pr["gap"],
        "x gap",
        float(np.abs(pr["x"] - embs["cubo central"]).max()),
        "p",
        pr["p"],
        "p_oof",
        pr["p_oof"],
    )

    fig = plt.figure(figsize=(W, H))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_autoscale_on(False)
    draw_header(ax, args.session, seed)
    draw_ingest(ax, fig, 1.95, d, cube38)
    draw_views(ax, 6.2, pairs)
    draw_encoder(
        ax, 12.05, pairs[0][0]["vista"].numpy(), outs, embs, sims, len(sims["others"]), n_params
    )
    draw_head(ax, 20.55)
    draw_probe(ax, fig, 24.3, central.numpy(), pr)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
