"""Figure 6: adoption, training rules, feedback and acceptance."""
from __future__ import annotations

from pathlib import Path
import glob
import json
import matplotlib.transforms as transforms

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SUM = ROOT.parent / "results_and_logs" / "paper"
RAW = ROOT / "results_raw"
OUT = SUM / "studies"
TABLES = ["adult", "beers", "breast_cancer", "flights", "hospitals", "tax"]
CODES = {"adult": "Ad", "beers": "Be", "breast_cancer": "BC", "flights": "Fl", "hospitals": "Ho", "tax": "Tax"}
FONT = {"tick": 7.1, "label": 7.5, "title": 7.6, "legend": 6.5, "note": 6.5}
RED, BLUE, GREEN, GRAY, ORANGE, PURPLE, DARK = "#D62728", "#1F77B4", "#59A14F", "#9A9A9A", "#E69F00", "#7B4EA3", "#333333"
ACTION = {"repair": GREEN, "downweight": ORANGE, "delete": RED}
ACTION_HATCH = {"repair": "///", "downweight": "\\\\", "delete": "xx"}
DELTA = 0.05  # Divide the number of tested candidates by this value for the threshold.


def pick(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """The run with the highest reference accuracy per key, ties to the smallest training seed."""
    f = frame.copy()
    for c in ("ref_acc", "test_acc", "train_seed"):
        f[c] = pd.to_numeric(f[c], errors="coerce")
    f = f.sort_values(["ref_acc", "train_seed"], ascending=[False, True])
    return f.groupby(keys, as_index=False).head(1)


def read_raw(pattern: str) -> pd.DataFrame:
    frames = [pd.read_csv(p, dtype=str) for p in glob.glob(str(RAW / pattern))]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def style(ax, xlabel: str = "", ylabel: str = ""):
    ax.grid(alpha=0.22, lw=0.45)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=FONT["tick"], length=2, pad=1.5)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#222222")
        spine.set_linewidth(0.8)
    ax.tick_params(top=True, right=True, direction="in")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FONT["label"], labelpad=1.5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FONT["label"], labelpad=2)


def legend(ax, handles, **kw):
    # Position the legend after measuring the plotted elements.
    ax._handles = handles
    return None


def signed(x: float, d: int = 1) -> str:
    return f"{x:+.{d}f}".replace("-", "−")


def panel_seed_ranges(ax):
    """(a) Range over the three training seeds, as accuracy minus the selected NoFix run."""
    f2 = pd.read_csv(SUM / "f2_merged.csv")
    f2 = f2[f2.dataset.isin(TABLES)]
    nofix = f2[f2.method.eq("nofix")].set_index("dataset").test_acc
    arms = [("carveprep", "CARVEPrep", RED, "*", 9.6), ("jellyfish", "Jellyfish", BLUE, "o", 5.3),
            ("nofix", "NoFix", GRAY, "s", 4.8)]
    for i, (arm, _name, color, marker, ms) in enumerate(arms):
        sub = f2[f2.method.eq(arm)].set_index("dataset")
        for j, t in enumerate(TABLES):
            y = j + (i - 1) * 0.26
            lo = 100 * (float(sub.loc[t, "test_acc_min"]) - nofix[t])
            hi = 100 * (float(sub.loc[t, "test_acc_max"]) - nofix[t])
            sel = 100 * (float(sub.loc[t, "test_acc"]) - nofix[t])
            ax.hlines(y, lo, hi, color=color, lw=2.0, alpha=0.9)
            ax.plot(sel, y, marker=marker, ms=ms, color=color, mec="white" if arm == "carveprep" else color,
                    mew=0.4, zorder=3, ls="none")
    ax.axvline(0, color=DARK, lw=0.6)
    ax.set_yticks(range(len(TABLES)))
    ax.set_yticklabels([CODES[t] for t in TABLES])
    ax.invert_yaxis()
    style(ax, "Gain vs NoFix (pp)")
    handles = [Line2D([], [], color=c, marker=m, ms=ms * 0.8, lw=2.0, label=n) for _a, n, c, m, ms in arms]
    legend(ax, handles, loc="lower right", ncol=1)


def panel_envelope_winner(ax):
    """Plot the composition of the highest-scoring four-action candidate at feature error rate 0.4."""
    cand = pd.read_csv(SUM / "e7_candidates.csv")
    cand = cand[cand.error_type.eq("feature_mixture") & np.isclose(cand.rho, 0.4) & cand.status.eq("ok")]
    env = pd.read_csv(SUM / "e7_envelope.csv")
    env = env[env.error_type.eq("feature_mixture")].set_index("dataset")
    for j, t in enumerate(TABLES):
        g = cand[cand.dataset.eq(t)].sort_values("test_acc", ascending=False)
        best = g.iloc[0]
        n = float(best.n_rows)
        shares = [100 * float(best.n_repaired) / n, 100 * float(best.n_downweighted) / n, 100 * float(best.n_deleted) / n]
        left = 0.0
        for share, key in zip(shares, ("repair", "downweight", "delete")):
            ax.barh(j, share, left=left, color=ACTION[key], height=0.62,
                    edgecolor=DARK, lw=.45, hatch=ACTION_HATCH[key])
            left += share
        gap = 100 * float(env.loc[t, "gap_delete_only"])
        ax.text(min(left, 100) + 2.0, j, f"{signed(gap)}", va="center", ha="left", fontsize=FONT["note"], color=DARK)
    ax.set_xlim(0, 80)
    ax.set_xticks([0, 25, 50, 75])
    ax.set_yticks(range(len(TABLES)))
    ax.set_yticklabels([CODES[t] for t in TABLES])
    ax.invert_yaxis()
    style(ax, "Acted records (%)")
    handles = [Patch(facecolor=ACTION[k], edgecolor=DARK, linewidth=.45, hatch=ACTION_HATCH[k], label=n) for k, n in (("repair", "Repair"), ("downweight", "Downweight"),
                                                             ("delete", "Delete"))]
    legend(ax, handles, loc="center left", bbox_to_anchor=(0.50, 0.40), ncol=1)


def panel_threshold(ax):
    """Plot the largest measured reference gain and the adoption outcome for each comparison."""
    thr = pd.read_csv(SUM / "adoption_threshold.csv")
    rows = [("feature_mixture", "Feat."), ("mixture", "Mix."), ("label_noise", "Lab.")]
    rng = np.random.default_rng(0)
    adopted, declined = thr[thr.adopted.eq(1)], thr[thr.adopted.eq(0)]
    lo, hi = adopted.best_gain_pp.min(), declined.best_gain_pp.max()
    ax.axvspan(min(lo, hi), max(lo, hi), color=GRAY, alpha=0.28, lw=0)
    for j, (regime, _label) in enumerate(rows):
        g = thr[thr.error_type.eq(regime)]
        y = j + rng.uniform(-0.28, 0.28, len(g))
        a = g.adopted.eq(1).to_numpy()
        ax.plot(g.best_gain_pp[a], y[a], ls="none", marker="o", ms=3.9, color=RED, alpha=0.75, mew=0)
        ax.plot(g.best_gain_pp[~a], y[~a], ls="none", marker="o", ms=3.9, mfc="white", mec=DARK, mew=0.5, alpha=0.9)
    ax.set_xscale("symlog", linthresh=2.0, linscale=0.8)
    ax.set_xlim(-3, 60)
    ax.set_xticks([-2, 0, 2, 10, 50])
    ax.set_xticklabels(["−2", "0", "2", "10", "50"])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for _r, label in rows])
    ax.set_ylim(3.6, -0.5)
    style(ax, "Best ref. gain (pp)")
    handles = [Line2D([], [], ls="none", marker="o", ms=4.9, color=RED, label=f"Adopted ({len(adopted)})"),
               Line2D([], [], ls="none", marker="o", ms=4.9, mfc="white", mec=DARK, label=f"Declined ({len(declined)})"),
               Patch(color=GRAY, alpha=0.4, label=f"{min(lo, hi):.2f}–{max(lo, hi):.2f} pp")]
    legend(ax, handles, loc="lower left", ncol=2, fontsize=5.2)


def panel_variants(ax):
    """(d) Variants of the deployed configuration, as accuracy minus the deployed run per table."""
    raw = read_raw("runs/e6/*/f2/raw.csv")
    raw = raw[raw.method.eq("carveprep") & raw.consumer.eq("train_set") & raw.status.isin(["ok", "degenerate"])
              & raw.tag.isin(["main", "main_top5", "main_lar", "main_absorb"])]
    raw = raw[pd.to_numeric(raw.train_seed, errors="coerce").isin([0, 1, 2])]
    sel = pick(raw, ["dataset", "tag"]).set_index(["tag", "dataset"]).test_acc
    variants = [("main_top5", "Top 5", PURPLE, "^"), ("main_lar", "Late label", GREEN, "s"),
                ("main_absorb", "Jellyfish", BLUE, "D")]
    x = np.arange(len(TABLES))
    ax.axhline(0, color=RED, lw=1.4, zorder=1)
    handles = []
    for i, (tag, name, color, marker) in enumerate(variants):
        deltas = [100 * (sel.get((tag, t), np.nan) - sel[("main", t)]) for t in TABLES]
        ax.plot(x + (i - 1) * 0.22, deltas, ls="none", marker=marker, ms=5.5, color=color, mew=0, zorder=3)
        mean = np.nanmean(deltas)
        handles.append(Line2D([], [], ls="none", marker=marker, ms=5.3, color=color, label=f"{name} ({signed(mean, 2)})"))
    handles.insert(0, Line2D([], [], color=RED, lw=1.4, label="Deployed"))
    ax.set_xticks(x)
    ax.set_xticklabels([CODES[t] for t in TABLES])
    ax.set_ylim(-11, 11)
    style(ax, "Gain vs deployed (pp)", "")
    legend(ax, handles, loc="lower left", ncol=1, fontsize=5.0)


def panel_rule_selection(ax):
    """Compare reference-selected rules with the highest test scores on the grid."""
    rs = pd.read_csv(SUM / "e2_rule_selection.csv")
    sides = [("nofix", "NoFix", GRAY), ("carveprep", "Prepared", RED)]
    x = np.arange(len(TABLES))
    w = 0.36
    handles = []
    for i, (side, name, color) in enumerate(sides):
        g = rs[rs.data_side.eq(side)].set_index("dataset")
        oracle = [float(g.loc[t, "oracle_gain_pp"]) if t in g.index else np.nan for t in TABLES]
        picked = [float(g.loc[t, "selection_gain_pp"]) if t in g.index else np.nan for t in TABLES]
        ax.bar(x + (i - 0.5) * w, oracle, width=w, color="none", edgecolor=color, lw=0.7, zorder=2)
        hatch = "///" if side == "carveprep" else "\\\\"
        ax.bar(x + (i - 0.5) * w, picked, width=w, color=color, edgecolor=DARK,
               hatch=hatch, lw=.45, zorder=3, alpha=0.9)
        share = 100 * np.nansum(picked) / np.nansum(oracle) if np.nansum(oracle) > 0 else np.nan
        handles.append(Patch(facecolor=color, edgecolor=DARK, linewidth=.45, hatch=hatch, label=f"{name} ({share:.0f}%)"))
    handles = [handles[1], handles[0]]
    handles.append(Patch(facecolor="none", edgecolor=DARK, lw=0.7, label="Test-best rule"))
    ax.axhline(0, color=DARK, lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([CODES[t] for t in TABLES])
    top = float(np.nanmax(rs.oracle_gain_pp))
    ax.set_ylim(min(-0.5, float(np.nanmin(rs.selection_gain_pp)) - 0.3), top * 1.1)
    ax.set_yticks([0, 5, 10])
    style(ax, "Gain vs deployed (pp)", "")
    legend(ax, handles, loc="upper left", ncol=1)


def panel_loop_rounds(ax):
    """Plot reference accuracy and prior AUC over three Hospitals rounds at a record cap of 0.3."""
    rounds = pd.read_csv(RAW / "runs" / "e3" / "hospitals_union" / "f4" / "raw.csv")
    rounds = rounds.sort_values("round")
    single = pd.read_csv(RAW / "runs" / "e3" / "hospitals_single" / "f4" / "raw.csv").iloc[0]
    finals = {tag: pick(pd.read_csv(RAW / "runs" / "e3" / f"hospitals_{tag}" / "f4" / "final.csv"), ["tag"]).iloc[0]
              for tag in ("single", "union")}
    r = rounds["round"].to_numpy() + 1
    ax.plot(r, 100 * rounds.ref_acc, marker="o", ms=5.5, color=RED, lw=2.0, label="Loop, reference accuracy")
    ax.axhline(100 * float(single.ref_acc), color=GRAY, lw=1.4, ls="--", label="One prep., reference accuracy")
    for k, (acc, auc) in enumerate(zip(rounds.ref_acc, rounds.auc_prior_used)):
        offset, align, vert = [((-5.5, 11.5), "left", "bottom"), ((5, -1), "left", "top"), ((-5, 1), "right", "bottom")][k]
        ax.annotate(f"AUC {auc:.2f}", (r[k], 100 * acc), xytext=offset, textcoords="offset points", ha=align,
                    va=vert, fontsize=FONT["note"], color=BLUE)
    ax.set_xticks(r)
    ax.set_xticklabels([f"{int(k)}" for k in r])
    ax.set_xlim(0.7, 3.3)
    ax.set_ylim(82, 99)
    style(ax, "Iteration", "Ref. acc. (%)")
    note = (f"Test {100 * float(finals['single'].test_acc):.1f} → {100 * float(finals['union'].test_acc):.1f}")
    ax.text(0.04, 0.05, note, transform=ax.transAxes, ha="left", va="bottom", fontsize=FONT["note"], color=DARK)
    handles = [Line2D([], [], marker="o", ms=4.9, color=RED, lw=2.0, label="Feedback"),
               Line2D([], [], color=GRAY, lw=1.4, ls="--", label="One prep.")]
    legend(ax, handles, loc="upper left", ncol=1)


def tested_counts(pattern: str) -> dict[str, dict]:
    """Read the number of tested candidates and their peak betting statistics for each table."""
    out = {}
    for path in glob.glob(str(RAW / pattern)):
        info = json.loads(Path(path).read_text())
        scores = info.get("candidate_scores") or {}
        evalues = {k.split("|")[0]: float(v) for k, v in scores.items() if k.endswith("|evalue|finetune")}
        if evalues:
            out[info["dataset"]] = {"n": len(evalues), "evalues": evalues, "chosen": info.get("chosen_policy", "nofix")}
    return out


def panel_betting_peaks(ax):
    """Compare the selected candidate's peak betting statistic, or the largest peak, with the cutoff."""
    arms = [("runs/e5b/*cert*/f2/artifacts/*/*/*/carveprep/info.json", "Cert.", RED, "o", -0.16),
            ("runs/e13abs/*_cert/f2/artifacts/*/*/*/carveprep/info.json", "Cert.+JF", BLUE, "D", 0.16)]
    x = np.arange(len(TABLES))
    handles = []
    for pattern, name, color, marker, dx in arms:
        cells = tested_counts(pattern)
        for j, t in enumerate(TABLES):
            if t not in cells:
                continue
            c = cells[t]
            threshold = c["n"] / DELTA
            adopted = c["chosen"] != "nofix"
            e = c["evalues"].get(c["chosen"], max(c["evalues"].values()))
            ax.hlines(np.log10(threshold), j + dx - 0.14, j + dx + 0.14, color=DARK, lw=1.3, zorder=2)
            ax.plot(j + dx, np.log10(e), ls="none", marker=marker, ms=5.6, color=color, mfc=color if adopted else "white",
                    mec=color, mew=0.7, zorder=3)
        handles.append(Line2D([], [], ls="none", marker=marker, ms=5.5, color=color, label=name))
    handles.append(Line2D([], [], color=DARK, lw=1.3, label="Cutoff"))
    handles.append(Line2D([], [], ls="none", marker="o", ms=5.5, mfc="white", mec=DARK, label="Rejected"))
    ax.set_xticks(x)
    ax.set_xticklabels([CODES[t] for t in TABLES])
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.set_yticklabels(["1", "$10^2$", "$10^4$", "$10^6$", "$10^8$", "$10^{10}$"])
    ax.set_ylim(-0.6, 11.4)
    style(ax)
    legend(ax, handles, loc="upper left", ncol=1)


def panel_certified_gain(ax):
    """(h) Accuracy minus NoFix for the deployed run, the certified run and the certified run with the operator."""
    f2 = pd.read_csv(SUM / "f2_merged.csv")
    nofix = f2[f2.method.eq("nofix")].set_index("dataset").test_acc
    deployed = f2[f2.method.eq("carveprep")].set_index("dataset").test_acc
    cert = pd.read_csv(SUM / "e5_certified.csv")
    cert = cert[cert.tag.eq("cert_split")].set_index("dataset").test_acc
    absorb = pd.read_csv(SUM / "certified_tabular.csv").set_index("dataset").test_acc
    arms = [("Deployed", RED, "*", 9.2, deployed), ("Cert.", GRAY, "o", 5.5, cert),
            ("Cert.+JF", BLUE, "D", 5.3, absorb)]
    x = np.arange(len(TABLES))
    handles = []
    for i, (name, color, marker, ms, series) in enumerate(arms):
        vals = [100 * (float(series.get(t, np.nan)) - nofix[t]) for t in TABLES]
        ax.plot(x + (i - 1) * 0.2, vals, ls="none", marker=marker, ms=ms, color=color, mew=0.4,
                mec="white" if marker == "*" else color, zorder=4 - i)
        handles.append(Line2D([], [], ls="none", marker=marker, ms=ms * 0.85, color=color, label=f"{name} ({np.nanmean(vals):+.1f})"))
    ax.axhline(0, color=DARK, lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([CODES[t] for t in TABLES])
    ax.set_ylim(-3, 36)
    ax.set_yticks([0, 10, 20, 30])
    style(ax, "Gain vs NoFix (pp)", "")
    legend(ax, handles, loc="upper left", ncol=1)


PANELS = [
    ("(a) Training runs", panel_seed_ranges),
    ("(b) Best candidate", panel_envelope_winner),
    ("(c) Acceptance", panel_threshold),
    ("(d) Variant gain (pp)", panel_variants),
    ("(e) Rule gain (pp)", panel_rule_selection),
    ("(f) Ref. accuracy (%)", panel_loop_rounds),
    ("(g) Betting statistic", panel_betting_peaks),
    ("(h) Gain vs NoFix (pp)", panel_certified_gain),
]


def main() -> None:
    plt.rcdefaults()
    plt.rcParams.update({"font.size": FONT["label"], "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.linewidth": 0.7, "xtick.direction": "in", "ytick.direction": "in"})
    width, height = 5.5, 4.25
    fig = plt.figure(figsize=(width, height))
    side = 1.06
    xs = (.35, 1.69, 3.03, 4.37)
    ys = (2.12, .54)
    axes = []
    numerical = []
    for k, (title, draw) in enumerate(PANELS):
        row, col = divmod(k, 4)
        ax = fig.add_axes([xs[col]/width, ys[row]/height, side/width, side/height])
        draw(ax)
        if k in (3, 4, 6, 7):
            ax.set_xlabel("Dataset", fontsize=FONT["label"], labelpad=1.5)
        if k == 5:
            ax.set_ylabel("")
        axes.append(ax)
        numerical.append({
            "lines": [{"x": np.asarray(x.get_xdata()).tolist(), "y": np.asarray(x.get_ydata()).tolist()} for x in ax.lines],
            "collections": [x.get_segments() if hasattr(x, "get_segments") else x.get_offsets() for x in ax.collections],
            "patches": [x.get_path().vertices for x in ax.patches],
            "rectangles": [[x.get_x(), x.get_y(), x.get_width(), x.get_height()] for x in ax.patches if isinstance(x, matplotlib.patches.Rectangle)],
            "limits": [ax.get_xlim(), ax.get_ylim()]})
        handles = ax._handles
        # Arrange each panel's legend in a single row.
        compact = {
            0: ([0, 1, 2], ["Full", "JF", "NF"]),
            1: ([0, 1, 2], ["R", "W", "D"]),
            2: ([0, 1], ["Adopt", "Decline"]),
            3: ([0, 1, 2, 3], ["Full", "Top5", "Label", "+JF"]),
            4: ([0, 1, 2], ["Prep", "NF", "Best"]),
            5: ([0, 1], ["Feedback", "One"]),
            6: ([0, 1], ["Cert.", "+JF"]),
            7: ([0, 1, 2], ["Full", "Cert.", "+JF"]),
        }
        indices, names = compact[k]
        selected_handles = [handles[i] for i in indices]
        for handle, name in zip(selected_handles, names):
            handle.set_label(name)
        ax.legend(handles=selected_handles, loc="lower center", bbox_to_anchor=(.5, 1.04),
                  ncol=len(selected_handles), fontsize=6.3, frameon=False, borderaxespad=0,
                  borderpad=0, handlelength=.70, handletextpad=.22, columnspacing=.45,
                  labelspacing=0)
    # Align titles two points below the lowest axis decoration in each row.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Align the tops of the legends within each row.
    for row in range(2):
        block = axes[row*4:(row+1)*4]
        tops = [ax.get_legend().get_window_extent(renderer).y1 for ax in block]
        common_top = max(tops)
        for ax, old_top in zip(block, tops):
            leg = ax.get_legend()
            anchor = leg.get_bbox_to_anchor().transformed(ax.transAxes.inverted())
            shift = (common_top-old_top)/(ax.get_position().height*height*fig.dpi)
            leg.set_bbox_to_anchor((anchor.x0, anchor.y0+shift), transform=ax.transAxes)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    title_records = []
    for row in range(2):
        block = axes[row*4:(row+1)*4]
        bottom = min(ax.get_tightbbox(renderer).y0 for ax in block)
        y = (bottom - 2*fig.dpi/72)/(height*fig.dpi)
        for j, ax in enumerate(block):
            pos = ax.get_position()
            artist = fig.text((pos.x0+pos.x1)/2, y, PANELS[row*4+j][0],
                             ha="center", va="top", fontsize=FONT["title"])
            title_records.append(artist)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    upper_caption_bottom=min(t.get_window_extent(renderer).y0 for t in title_records[:4])
    lower_key_top=max(ax.get_legend().get_window_extent(renderer).y1 for ax in axes[4:])
    shift=(upper_caption_bottom-lower_key_top-4*fig.dpi/72)/(height*fig.dpi)
    for ax in axes[4:]:
        pos=ax.get_position();ax.set_position([pos.x0,pos.y0+shift,pos.width,pos.height])
    for title in title_records[4:]:
        x,y=title.get_position();title.set_position((x,y+shift))
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    bb = fig.get_tightbbox(renderer)
    if bb.x0 < -.04 or bb.x1 > width+.04:
        raise ValueError(f"Figure exceeds fixed width: {bb.bounds}")
    crop = transforms.Bbox.from_extents(0, bb.y0-.022, width, bb.y1+.022)
    OUT.parent.mkdir(exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT.with_suffix("."+ext), dpi=450, bbox_inches=crop, pad_inches=0)
    OUT.with_suffix(".json").write_text(json.dumps(numerical, default=lambda value: value.tolist()) + "\n")
    print("wrote", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
