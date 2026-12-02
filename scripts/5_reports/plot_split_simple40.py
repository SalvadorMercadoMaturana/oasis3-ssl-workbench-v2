"""Figure of the split of the final champion: split_simple40E + the representative-CV pool.

    python scripts/5_reports/plot_split_simple40.py  ->  docs/figures_final/split_simple40.png

One bar of disjoint subject blocks (test | CV pool | val | labeled train | SSL-only | out of
SSL) and, below it, which blocks each step uses (SSL, final probe, CV, test). Every count
comes from ``campaign_ssl3d_runpod/split_simple40E/manifest.csv`` (labeled, val and test are
those of ``split_simple40``) and from the pool of ``split_simple40L`` (protocol v2). Only
aggregate counts and ages are drawn. Same style as ``present_final.py``'s split figure.
"""

from __future__ import annotations

import csv
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from t5_ssl import reporting as base  # noqa: E402
from t5_ssl.evaluation import protocol_v2 as pp  # noqa: E402

plt = base.plt
INK, INK2 = base.INK, base.INK2
AD_C, HC_C, OTHER_C, OUT_C = "#e34948", "#6250d6", "#c3c2b7", "#e6e4dc"  # as present_final.py
STEP_C, GUIDE_C = "#5f6b73", "#e1e0d9"
CAMPAIGN = ROOT / "campaign_ssl3d_runpod"
OUT = ROOT / "docs" / "figures_final" / "split_simple40.png"


def load() -> dict:
    rows = list(csv.DictReader(open(CAMPAIGN / "split_simple40E/manifest.csv", encoding="utf-8")))
    age = {
        r["idx"]: float(r["age"])
        for r in csv.DictReader(open(ROOT / "data/dementia/mni-dataset.csv", encoding="utf-8"))
        if r["age"] not in ("", "nan")
    }
    pool = pp.pool_records(CAMPAIGN / "split_simple40L/manifest.csv")

    def subjects(pred) -> set[str]:
        return {r["subject"] for r in rows if pred(r)}

    def labeled(split: str, group: str) -> set[str]:
        return subjects(
            lambda r: r["split"] == split and r["labeled"] == "1" and r["group"] == group
        )

    ssl_rows = [r for r in rows if r["split"] == "train" and r.get("ssl_skip", "0") == "0"]
    only = subjects(
        lambda r: r["split"] == "train" and r["labeled"] == "0" and r["ssl_skip"] == "0"
    )
    only_ad = {r["subject"] for r in ssl_rows if r["subject"] in only and r["group"] == "AD"}
    # subjects with no session left in SSL (6 SSL-only AD keep their AD sessions, lose the UNK ones)
    excl = subjects(lambda r: r["ssl_skip"] == "1") - only
    blocks = {
        "test": (labeled("test", "AD"), labeled("test", "HC"), set()),
        "pool": (set(), {r["subject"] for r in pool}, set()),
        "val": (labeled("val", "AD"), labeled("val", "HC"), set()),
        "lab": (labeled("train", "AD"), labeled("train", "HC"), set()),
        "only": (only_ad, set(), only - only_ad),
        "excl": (set(), set(), excl),
    }
    seen: set[str] = set()
    for parts in blocks.values():  # the blocks must be disjoint subject sets
        block = set().union(*parts)
        assert not block & seen
        seen |= block
    primary_age = {
        g: [
            age[r["idx"]]
            for r in rows
            if r["primary"] == "1" and r["labeled"] == "1" and r["group"] == g and r["idx"] in age
        ]
        for g in ("AD", "HC")
    }
    ssl_subjects = {r["subject"]: r["group"] for r in ssl_rows}
    return {
        "n": {k: tuple(len(p) for p in v) for k, v in blocks.items()},
        "ssl_subjects": len(ssl_subjects),
        "ssl_sessions": len(ssl_rows),
        "ssl_ad": sum(g == "AD" for g in ssl_subjects.values()) / len(ssl_subjects),
        "excl_sessions": sum(r["ssl_skip"] == "1" for r in rows),
        "age": {g: (st.mean(v), st.stdev(v)) for g, v in primary_age.items()},
    }


def draw(d: dict) -> plt.Figure:
    n = d["n"]
    order = ["test", "pool", "val", "lab", "only", "excl"]
    fig = plt.figure(figsize=(13.0, 6.7))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(7, 74)
    ax.axis("off")
    test_ad, test_hc, _ = n["test"]
    cv_ad = n["val"][0] + n["lab"][0]
    cv_hc = n["val"][1] + n["lab"][1]
    ax.text(
        2,
        71.0,
        "Split simple 40 (OASIS-3) del modelo champion",
        fontsize=16,
        fontweight="bold",
        color=INK,
        va="center",
    )
    ax.text(
        2,
        67.2,
        f"Un solo split por sujeto. Test representativo: {test_ad} AD + {test_hc} HC "
        f"({test_ad / (test_ad + test_hc):.0%} AD), sorteado por tercil de edad × tercil de volumen "
        f"hipocampal dentro de cada clase.\nCV de la sonda 1:1 ({cv_ad} AD + {cv_hc} HC, sin emparejar por "
        f"edad), leída a la prevalencia real sumando {n['pool'][1]} HC sobrantes que nunca se entrenan.",
        fontsize=9.6,
        color=INK2,
        va="center",
        linespacing=1.45,
    )

    x0, x1, bgap = 24.0, 98.0, 1.0
    total = sum(sum(n[k]) for k in order)
    scale = (x1 - x0 - bgap * (len(order) - 1)) / total
    edges, x = {}, x0
    for key in order:
        edges[key] = (x, x + sum(n[key]) * scale)
        x = edges[key][1] + bgap

    ybar = 56.0
    only_ad, _, only_other = n["only"]
    heads = [
        (("test", "test"), f"Test\n{test_ad + test_hc} sujetos", True),
        (("pool", "pool"), f"HC sobrantes del sorteo 1:1\n{n['pool'][1]} (pool de la CV)", False),
        (
            ("val", "lab"),
            f"Etiquetados (CV 1:1)\n{cv_ad + cv_hc} = {sum(n['lab'])} train + {sum(n['val'])} val",
            False,
        ),
        (("only", "excl"), f"Solo SSL · fuera\n{only_ad + only_other} · {n['excl'][2]}", False),
    ]
    for (a, b), text, bold in heads:
        xa, xb = edges[a][0], edges[b][1]
        ax.text(
            (xa + xb) / 2,
            ybar + 4.6,
            text,
            fontsize=8.8,
            ha="center",
            va="center",
            color=INK,
            linespacing=1.35,
            fontweight="bold" if bold else "normal",
        )
    ax.text(2, ybar + 0.7, "Sujetos", fontsize=10.5, fontweight="bold", color=INK, va="center")
    ax.text(2, ybar - 1.3, f"{total} sujetos OASIS-3", fontsize=8.2, color=INK2, va="center")
    for key in order:
        x = edges[key][0]
        for count, color in zip(
            n[key], (AD_C, HC_C, OUT_C if key == "excl" else OTHER_C), strict=True
        ):
            if not count:
                continue
            w = count * scale
            ax.add_patch(
                FancyBboxPatch(
                    (x, ybar - 1.9),
                    w,
                    3.8,
                    boxstyle="round,pad=0,rounding_size=0.3",
                    fc=color,
                    ec="white",
                    lw=1.0,
                )
            )
            if w >= 2.0:
                ax.text(
                    x + w / 2,
                    ybar,
                    str(count),
                    fontsize=8.4,
                    ha="center",
                    va="center",
                    fontweight="bold",
                    color="white" if color in (AD_C, HC_C) else INK,
                )
            x += w
    # (x, ha): the two narrow blocks on the right put their labels outward so they do not collide
    small = {
        "val": ("val", sum(edges["val"]) / 2, "center"),
        "lab": ("train", sum(edges["lab"]) / 2, "center"),
        "only": (f"{only_ad} AD +\n{only_other} otros dx", edges["only"][1], "right"),
        "excl": ("UNK y HC\nsin etiqueta", edges["excl"][0], "left"),
    }
    for text, xt, ha in small.values():
        ax.text(xt, ybar - 2.5, text, fontsize=7.2, color=INK2, ha=ha, va="top", linespacing=1.2)

    steps = [
        (
            "Preentrenamiento SSL",
            f"DINOv2 sin etiquetas · {d['ssl_subjects']} sujetos, "
            f"{d['ssl_sessions']} sesiones, {d['ssl_ad']:.0%} AD",
            [
                (("lab", "only"), "fill", "entrena el encoder"),
                (("excl", "excl"), "out", "no entran"),
            ],
        ),
        (
            "Sonda final",
            "regresión logística, encoder congelado",
            [(("val", "lab"), "fill", f"entrena la sonda · {cv_ad + cv_hc}")],
        ),
        (
            "Validación (CV)",
            "elegir modelos · 5 particiones × 5 rep.",
            [
                (
                    ("pool", "pool"),
                    "eval",
                    "solo se predicen\n(llevan la CV a la prevalencia real)",
                ),
                (("val", "lab"), "turns", "por turnos: 4/5 entrenan,\n1/5 se predice"),
            ],
        ),
        (
            "Test",
            "nota final, se mira una vez",
            [(("test", "test"), "eval", "la sonda final los predice")],
        ),
    ]
    y = ybar - 3.0
    for head, sub, spans in steps:
        y -= 7.0
        ax.text(2, y + 0.8, head, fontsize=10.5, fontweight="bold", color=INK, va="center")
        ax.text(2, y - 1.3, sub, fontsize=8.2, color=INK2, va="center")
        for (a, b), style, text in spans:
            xa, xb = edges[a][0], edges[b][1]
            kw = {
                "fill": dict(fc=STEP_C, ec=STEP_C, lw=1.2),
                "turns": dict(fc="white", ec=STEP_C, lw=1.2, hatch="////"),
                "eval": dict(fc="white", ec=STEP_C, lw=1.4),
                "out": dict(fc="white", ec="#9c9a92", lw=1.1, ls=(0, (3, 2))),
            }[style]
            ax.add_patch(
                FancyBboxPatch(
                    (xa, y - 2.3), xb - xa, 4.6, boxstyle="round,pad=0,rounding_size=0.5", **kw
                )
            )
            ax.text(
                (xa + xb) / 2,
                y,
                text,
                fontsize=7.6 if style == "out" else 8.4,
                ha="center",
                va="center",
                linespacing=1.25,
                zorder=5,
                color="white" if style == "fill" else (INK2 if style == "out" else INK),
                bbox=None
                if style != "turns"
                else {"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none"},
            )
    for key in order:
        for xe in edges[key]:
            ax.plot(
                [xe, xe], [ybar - 2.0, y - 2.4], color=GUIDE_C, lw=0.8, ls=(0, (2, 2)), zorder=0
            )

    y -= 6.0
    items = [
        ("swatch", AD_C, "AD"),
        ("swatch", HC_C, "HC"),
        ("swatch", OTHER_C, "otros diagnósticos"),
        ("swatch", OUT_C, "fuera del SSL"),
        ("fill", STEP_C, "entrena con ellos"),
        ("turns", STEP_C, "por turnos (entrena 4/5, predice 1/5)"),
        ("eval", STEP_C, "solo se predicen"),
    ]
    lx = 2.0
    for kind, color, text in items:
        patch = (
            dict(fc=color, ec="none")
            if kind == "swatch"
            else {
                "fill": dict(fc=color, ec=color),
                "turns": dict(fc="white", ec=color, hatch="////"),
                "eval": dict(fc="white", ec=color, lw=1.3),
            }[kind]
        )
        ax.add_patch(
            FancyBboxPatch(
                (lx, y - 0.9),
                2.6 if kind != "swatch" else 1.8,
                1.8,
                boxstyle="round,pad=0,rounding_size=0.3",
                **patch,
            )
        )
        t = ax.text(
            lx + (3.3 if kind != "swatch" else 2.5), y, text, fontsize=8.8, color=INK, va="center"
        )
        fig.canvas.draw()
        box = t.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
        lx = box.x1 + 2.2
    (ad_m, ad_s), (hc_m, hc_s) = d["age"]["AD"], d["age"]["HC"]
    ax.text(
        2,
        y - 4.6,
        f"Edad (sesión primaria): AD {ad_m:.1f} ± {ad_s:.1f} años, HC {hc_m:.1f} ± {hc_s:.1f}. La sonda usa "
        "la sesión primaria; el SSL, todas las sesiones de sus sujetos (una por sujeto en cada época).\n"
        "Ningún sujeto de test ni del pool de la CV entra en el SSL o en la sonda.\n"
        f"Champion = pool SSL enriquecido en AD (split_simple40E): quedan fuera {d['excl_sessions']} "
        "sesiones UNK y HC sin etiqueta, que en split_simple40 sí entran al SSL.",
        fontsize=8.2,
        color=INK2,
        va="center",
        style="italic",
        linespacing=1.5,
    )
    return fig


def main() -> None:
    fig = draw(load())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
