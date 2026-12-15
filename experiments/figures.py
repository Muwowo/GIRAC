"""Vector figures for the paper, computed from the archived simulation records."""

from experiments import NNS, STEAM, RUNS
from experiments.sintering.ranges import coordinates
from string import ascii_lowercase

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, MaxNLocator
import numpy as np
import pandas as pd

FIG = RUNS / "figures"
FIGURES = (
    "scale",
    "coverage",
    "gain_pulses",
    "nns_deviation",
    "pulse_response",
    "feedback",
    "forecasts",
    "steam_tracking",
    "steam",
    "starting_histories",
    "sintering",
)
GAINS = [0.70, 0.85, 1.15, 1.30]
STEPS = np.arange(1, 201)
RED, BLUE, GREEN, GOLD = "#D62728", "#1F77B4", "#2CA02C", "#F17C10"
PURPLE, TEAL, BROWN, INK = "#9467BD", "#128D9B", "#8C564B", "#494D56"
COLORS = dict(
    GIRAC=RED,
    TD3=BLUE,
    DDPG=GREEN,
    PPO=GOLD,
    A2C=PURPLE,
    GRAM=TEAL,
    QARL=BROWN,
    **{"SWTD3": INK, "VI-TD3": "#C45199"},
)
MARKS = dict(zip(COLORS, ["o", "s", "^", "D", "v", "P", "X", "h", "*"]))
DASH = dict(
    zip(
        COLORS,
        [
            "-",
            (0, (5.3, 1.7)),
            "-",
            (0, (3, 1.5)),
            (0, (1.1, 1.6)),
            (0, (5, 1.6, 1.2, 1.6)),
            "-",
            (0, (4, 1.8, 1, 1.8)),
            (0, (2.5, 1.25)),
        ],
    )
)
THERMAL = ["GIRAC", "TD3", "DDPG", "PPO", "A2C", "SWTD3", "VI-TD3"]
DISPLAY_ORDER = ("GIRAC", "TD3", "SWTD3", "VI-TD3", "DDPG", "PPO", "A2C", "GRAM", "QARL")
TICKS = "DejaVu Sans"

# Width, height, margins (left, right, bottom, top) and panel gaps in points.
LAYOUT = {
    "scale": (501, 148, 37, 5, 32, 19, 30, 0),
    "coverage": (498, 155, 34, 10, 33, 18, 49, 0),
    "gain_pulses": (513, 183, 42, 13, 52, 19, 59, 0),
    "nns_deviation": (512, 325, 43, 12, 52, 20, 42, 39),
    "pulse_response": (507, 412, 42, 12, 51, 19, 32, 38),
    "feedback": (512, 288, 40, 6, 50, 20, 0, 0),
    "forecasts": (507, 300, 39, 12, 52, 19, 37, 39),
    "steam": (510, 310, 47, 7, 52, 19, 59, 40),
    "starting_histories": (501, 187, 44, 11, 32, 19, 55, 0),
    "sintering": (500, 248, 39, 6, 33, 19, 28, 39),
}


def style():
    plt.rcParams.update(
        {
            "font.family": TICKS,
            "mathtext.fontset": "stix",
            "font.size": 10.3,
            "axes.labelsize": 10.3,
            "axes.labelweight": "bold",
            "axes.labelpad": 3.0,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.titlepad": 5.0,
            "xtick.labelsize": 9.35,
            "ytick.labelsize": 9.35,
            "legend.fontsize": 10.1,
            "text.color": "black",
            "axes.labelcolor": "black",
            "axes.linewidth": 0.56,
            "axes.edgecolor": "#54565A",
            "xtick.color": "black",
            "ytick.color": "black",
            "xtick.major.size": 2.0,
            "ytick.major.size": 2.0,
            "xtick.major.width": 0.56,
            "ytick.major.width": 0.56,
            "xtick.major.pad": 2.5,
            "ytick.major.pad": 2.5,
            "axes.grid": True,
            "axes.grid.axis": "both",
            "axes.axisbelow": True,
            "grid.linewidth": 0.40,
            "grid.color": "#DFE1E4",
            "grid.linestyle": "-",
            "legend.frameon": False,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "butt",
            "hatch.linewidth": 0.56,
            "path.simplify": False,
            "axes.unicode_minus": True,
        }
    )


def save(fig, name):
    for ax in fig.axes:
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            if tick.get_text() in COLORS:
                tick.set_fontweight("bold")
            else:
                tick.set_fontfamily(TICKS)
    filename = f"Fig{FIGURES.index(name) + 4:02d}_{name}.pdf"
    fig.savefig(
        FIG / filename,
        bbox_inches="tight",
        pad_inches=0.06,
        metadata={"Creator": None, "Producer": None, "CreationDate": None},
    )
    if name == "feedback":
        fig.savefig(FIG / "feedback.png", dpi=196, bbox_inches="tight", pad_inches=0.09)
    plt.close(fig)


def panel(ax, i, name):
    ax.set_title(f"({ascii_lowercase[i]})  {name}")


def grid(name, rows=2, cols=2):
    width, height, left, right, bottom, top, dx, dy = LAYOUT[name]
    aw = (width - left - right - dx * (cols - 1)) / cols
    ah = (height - top - bottom - dy * (rows - 1)) / rows
    fig = plt.figure(figsize=(width / 72, height / 72))
    axes = []
    for row in range(rows):
        for col in range(cols):
            x = left + col * (aw + dx)
            y = height - top - (row + 1) * ah - row * dy
            axes.append(fig.add_axes([x / width, y / height, aw / width, ah / height]))
    return fig, np.array(axes)


def legend(fig, handles, patches=None):
    from matplotlib.legend_handler import HandlerTuple

    # Keep legend order independent of line layering and marker placement.
    if not patches and all(h.get_label() in DISPLAY_ORDER for h in handles):
        handles = sorted(handles, key=lambda h: DISPLAY_ORDER.index(h.get_label()))
    n = len(handles)
    extra = {}
    if patches:
        extra["labels"] = [line.get_label() for line in handles]
        extra["handler_map"] = {tuple: HandlerTuple(ndivide=None, pad=0.45)}
        handles = list(zip(handles, patches))
    fig.legend(
        handles=handles,
        ncols=n,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.001),
        columnspacing=1.40 if n < 5 else 1.35 if n < 7 else (1.0 if n < 9 else 0.70),
        handlelength=4.55 if patches else (2.35 if n < 5 else 2.28 if n < 8 else 1.65),
        handletextpad=0.47,
        borderaxespad=0.04,
        borderpad=0.24,
        prop={"weight": "bold", "size": 10.2 if n < 7 else (9.8 if n < 9 else 9.1)},
        **extra,
    )


def line(ax, x, y, name, discrete=False):
    main = name == "GIRAC"
    width = (1.75 if main else 1.23) if discrete else (1.56 if main else 1.08)
    return ax.plot(
        x,
        y,
        label=name,
        color=COLORS[name],
        ls=DASH[name],
        lw=width,
        marker=MARKS[name],
        ms=(5.3 if main else 4.5) if discrete else (4.0 if main else 3.45),
        markevery=1 if discrete else (12 + list(COLORS).index(name) * 4, 42),
        mfc=COLORS[name],
        mec="white",
        mew=0.50 if discrete else 0.38,
        zorder=6 if main else 3,
    )[0]


def time_axis(ax, bottom=True, pulse=True):
    if pulse:
        for loc in (50.5, 150.5):
            ax.axvline(loc, color="#7A818C", ls=(0, (3.6, 2.8)), lw=0.76, zorder=1.3)
    ax.set(xlim=(0, 200), xticks=[0, 50, 100, 150, 200])
    if bottom:
        ax.set_xlabel(("Sample" if pulse else "Forecast horizon (samples)"))


def gain_axis(ax, gains, label):
    ax.set_xticks(gains, [f"{g:.2f}" for g in gains])
    ax.set_xlim(0.66, 1.34)
    if label:
        ax.set_xlabel(label, fontfamily=TICKS)


def scale():
    x = pd.read_csv(NNS / "representation_diagnostics.csv").query("case==1")
    assert x.windows.eq(128).all()
    fig, axes = grid("scale", 1, 3)
    names = ["Observation scale", "Output gain, fixed target", "Output coordinate and target"]
    for i, (ax, key, title, color, multiplier) in enumerate(
        zip(
            axes,
            names,
            ["Observations", "Output only", "Output and target"],
            ["#3D8B8B", RED, BLUE],
            [1e5, 1, 1e3],
        )
    ):
        a = x[x["transform"] == key].pivot(index="gain", columns="run", values="action_rms")
        assert a.shape == (5, 5) and a.loc[1].eq(0).all()
        a *= multiplier
        mean = a.mean(axis=1)
        ax.errorbar(
            a.index,
            mean,
            yerr=[mean - a.min(axis=1), a.max(axis=1) - mean],
            c=color,
            lw=1.43,
            elinewidth=0.89,
            capsize=3.3,
            capthick=0.97,
            marker="o",
            ms=5.0,
            markerfacecolor=color,
            markeredgecolor=color,
        )

        panel(ax, i, title)
        gain_axis(ax, a.index, "Scale factor")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_ylim(bottom=-0.035 * a.max().max())
        if i == 0:
            ax.set_ylabel("RMS action change")
        if multiplier != 1:
            power = int(np.log10(multiplier))
            ax.text(
                0.96,
                0.88,
                r"$\times 10^{-" + str(power) + "}$",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=9.3,
            )
    save(fig, "scale")


def coverage():
    x = pd.read_csv(NNS / "windows.csv.gz")
    vals = np.sort((x.physical_min - x.pgd).to_numpy())
    fig, (ax, bx) = grid("coverage", 1, 2)
    ax.hist(
        x.max_physical_shift,
        bins=25,
        weights=np.full(len(x), 100 / len(x)),
        color="#4C70B0",
        edgecolor="white",
        linewidth=0.56,
    )
    panel(ax, 0, "Physical displacement")
    ax.set(xlabel="Maximum scaled shift", ylabel="Windows (%)", xlim=(0.030, 0.095), ylim=(0, 8))
    ax.grid(False)
    for side in ["right", "top"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set(linewidth=0.87, edgecolor="black")
    ax.axvline(x.max_physical_shift.max(), color=RED, ls="--", lw=1.05)
    ax.text(0.0845, 6.80, f"{x.max_physical_shift.max():.4f}", ha="right", color=RED, weight="bold")
    bx.plot(np.arange(1, len(vals) + 1) / len(vals) * 100, vals, color="#3D8B8B", lw=1.57)
    bx.set_yscale("symlog", linthresh=2)
    bx.set_yticks([-50, -10, -2, 0, 2, 5], ["−50", "−10", "−2", "0", "2", "5"])
    bx.yaxis.set_minor_locator(NullLocator())
    panel(bx, 1, "Continuation value gap")
    bx.set(
        xlabel="Window percentile",
        ylabel="Grid minimum − PGD value",
        xlim=(-1, 101),
        xticks=[0, 25, 50, 75, 100],
    )
    bx.axhline(0, color=INK, ls=":", lw=0.9)
    bx.text(
        95,
        -3,
        f"{(vals > 0).mean():.1%} above zero",
        ha="right",
        color="#216D6D",
        weight="bold",
    )
    save(fig, "coverage")


def gain_pulses():
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    df = pd.read_csv(NNS / "trials.csv", dtype={"run": str})
    pulse = df.query("window=='pulse' and cohort!='matched' and gain!=1")
    cells = pulse.groupby(["method", "gain", "start"]).deviation.mean()
    means = cells.groupby(["method", "gain"]).mean().unstack().loc[list(COLORS), GAINS]
    assert cells.groupby("method").size().eq(20).all()
    assert not cells.unstack("method").isna().any().any()
    fig, (a, b) = grid("gain_pulses", 1, 2)
    handles = []
    for name in COLORS:
        handles.append(line(a, GAINS, means.loc[name], name, True))
        values = np.sort(cells.loc[name].to_numpy())
        assert values.min() > 0 and values.max() < 0.12
        b.step(
            np.r_[0, values, 0.12],
            np.r_[0, 5 * np.arange(1, 21), 100],
            where="post",
            ls=DASH[name],
            color=COLORS[name],
            lw=1.55 if name == "GIRAC" else 1.04,
            zorder=6 if name == "GIRAC" else 3,
            marker=MARKS[name],
            ms=4.2,
            markevery=[4, 10, 16],
            mec="white",
            mfc=COLORS[name],
            mew=0.36,
        )
    a.set(ylabel="Mean deviation", ylim=(-0.003, 0.12), yticks=[0, 0.03, 0.06, 0.09, 0.12])
    b.set(
        xlim=(-0.002, 0.12),
        ylim=(-3, 104),
        xticks=[0, 0.03, 0.06, 0.09, 0.12],
        yticks=[0, 25, 50, 75, 100],
        xlabel="Deviation threshold",
        ylabel="Cases within threshold (%)",
    )
    panel(a, 0, "Response to gain")
    panel(b, 1, "Cumulative distribution")
    gain_axis(a, GAINS, r"Input gain $\rho$")
    legend(fig, handles)
    save(fig, "gain_pulses")


def smooth_deviation(values):
    """Smooth Figure 7 within each gain phase, keeping the phase endpoints fixed."""
    sigma = 20
    radius = 3 * sigma
    offset = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * (offset / sigma) ** 2)
    weights /= weights.sum()
    out = np.empty(200)
    for start, stop in ((0, 50), (50, 150), (150, 200)):
        phase = values[start:stop]
        padded = np.pad(phase, radius, mode="reflect", reflect_type="odd")
        out[start:stop] = np.convolve(padded, weights, mode="valid")
        out[start], out[stop - 1] = phase[0], phase[-1]
    return out


def nns():
    raw = pd.read_csv(NNS / "traces.csv.gz", dtype={"run": str}).query("cohort!='matched'")
    keys = ["method", "run", "start", "step"]
    ref = raw.query("gain==1")[keys + ["u1", "u2", "output"]]
    data = raw.query("gain!=1").merge(ref, on=keys, suffixes=("", "_ref"), validate="many_to_one")
    np.testing.assert_allclose(abs(data.output - data.output_ref), data.deviation, atol=1e-7)
    data["shift"] = data.u2 - data.u2_ref
    data["ae"] = data.error.abs()
    pulse = data.query("51<=step<=150")
    g = pulse.groupby(["method", "gain"])[["ae", "deviation"]].mean()
    previous = (
        pd.read_csv(NNS / "summary.csv")
        .query("window=='pulse' and cohort!='matched' and gain!=1")
        .set_index(["method", "gain"])
    )
    np.testing.assert_allclose(g, previous.loc[g.index, ["mae_mean", "deviation_mean"]], atol=1e-7)
    gp = pulse[pulse.method == "GIRAC"]
    shift = gp.groupby(["run", "gain"])["shift"].mean().unstack()
    assert gp.u1.min() > 0.99978 and ((1 - shift.columns.values) * shift > 0).all().all()
    avg = data.groupby(["method", "gain", "step"])[["ae", "deviation", "shift", "movement"]].mean()
    fig, axes = grid("nns_deviation")
    for i, (ax, gain) in enumerate(zip(axes, GAINS)):
        handles = []
        for method in COLORS:
            series = avg.loc[(method, gain), "deviation"].loc[STEPS].to_numpy()
            handles.append(line(ax, STEPS, smooth_deviation(series), method))
        panel(ax, i, rf"$\rho$ = {gain:.2f}")
        time_axis(ax, i >= 2)
        ax.set(ylim=(-0.003, 0.126), yticks=[0, 0.03, 0.06, 0.09, 0.12])
        if i % 2 == 0:
            ax.set_ylabel("Mean deviation")
    legend(fig, handles)
    save(fig, "nns_deviation")

    cumulative(data)
    replay(data)


def cumulative(data):
    # Integrate the recorded samples over the same pulse for every controller.
    use = ["GIRAC", "TD3", "DDPG", "GRAM", "QARL", "SWTD3", "VI-TD3"]
    fields = ["ae", "shift", "movement"]
    raw = data.query("51<=step<=150 and gain in [0.70,1.30]").copy()
    by_step = raw.groupby(["method", "gain", "step"])[fields].mean()
    sums = (
        raw.groupby(["method", "gain", "run", "start"])[fields]
        .sum()
        .groupby(["method", "gain"])
        .mean()
    )
    fig, axes = grid("pulse_response", 3, 2)
    for i, ax in enumerate(axes):
        gain = [0.70, 1.30][i % 2]
        field, title, label = [
            ("ae", "Tracking error", r"$\sum |y_i^\rho-y^\ast|$"),
            ("shift", "Second command", r"$\sum (u_{i,2}^\rho-u_{i,2}^{1})$"),
            ("movement", "Command travel", r"$\sum \Vert \Delta \mathbf{u}_i^\rho\Vert_1$"),
        ][i // 2]
        handles = []
        for name in use:
            y = np.r_[0, by_step.loc[(name, gain), field].cumsum().to_numpy()]
            assert len(y) == 101
            np.testing.assert_allclose(y[-1], sums.loc[(name, gain), field], atol=1e-8)
            h = line(ax, np.arange(50, 151), y, name)
            h.set_markevery((6 + use.index(name) * 3, 27))
            handles.append(h)
        ax.set(xlim=(50, 151), xticks=[50, 75, 100, 125, 150])
        if field == "shift":
            ax.axhline(0, lw=0.75, color=INK, zorder=1.1)
        if i >= 4:
            ax.set_xlabel("Sample")
        if i % 2 == 0:
            ax.set_ylabel(label)
        panel(ax, i, title + rf", $\rho$ = {gain:.2f}")
        ax.yaxis.set_major_locator(MaxNLocator(4))
    for left, right in axes.reshape(3, 2):
        bounds = np.array([left.get_ylim(), right.get_ylim()])
        for ax in (left, right):
            ax.set_ylim(bounds[:, 0].min(), bounds[:, 1].max())
    legend(fig, handles)
    save(fig, "pulse_response")


def replay(data):
    trials = pd.read_csv(NNS / "trajectories.csv.gz").rename(columns={"checkpoint": "run"})
    trials["step"] += 1
    ix = ["run", "gain", "start", "step"]
    own = data.query("method=='GIRAC'").set_index(ix).sort_index()
    for control, fields in [
        ("feedback", ["output", "u1", "u2"]),
        ("replay", ["output_ref", "u1_ref", "u2_ref"]),
    ]:
        check = trials[trials.control == control].set_index(ix).sort_index()
        assert check.index.equals(own.index) and len(check) == 20000
        np.testing.assert_array_equal(check.nominal_output, own.output_ref)
        np.testing.assert_array_equal(check[["command_1", "command_2"]], own[fields[1:]])
        if control == "feedback":
            np.testing.assert_array_equal(check.output, own.output)
    trials["dev"] = abs(trials.output - trials.nominal_output)
    mu = trials.groupby(["control", "gain", "step"]).dev.mean()
    # Pair every trace with the mean over exactly the same pulse window.
    scores = trials.query("51<=step<=150").groupby(["gain", "control"]).dev.mean().unstack()
    width, height = LAYOUT["feedback"][:2]
    fig = plt.figure(figsize=(width / 72, height / 72))
    axes = []
    for x, y in [(40, 178), (211, 178), (40, 51), (211, 51)]:
        axes.append(fig.add_axes([x / width, y / height, 133 / width, 90 / height]))
    comparison = fig.add_axes([386 / width, 51 / height, 120 / width, 217 / height])
    series = [
        ("feedback", "GIRAC feedback", RED, "-"),
        ("replay", "Nominal command replay", BLUE, (0, (4.6, 1.8))),
    ]
    for i, (ax, gain) in enumerate(zip(axes, GAINS)):
        lines = []
        for control, label, color, dash in series:
            y = mu.loc[(control, gain)]
            np.testing.assert_allclose(y.loc[51:150].mean(), scores.loc[gain, control], atol=1e-10)
            lines += ax.plot(STEPS, y, color=color, label=label, lw=1.43, ls=dash)
        time_axis(ax, i >= 2)
        panel(ax, i, rf"$\rho$ = {gain:.2f}")
        ax.set(ylim=(-0.003, 0.104), yticks=[0, 0.03, 0.06, 0.09])
        if i % 2 == 0:
            ax.set_ylabel("Mean deviation")
    panel(comparison, 4, "Pulse means")
    patches = []
    for j, (control, label, color, _) in enumerate(series):
        bars = comparison.barh(
            np.arange(4) + (j - 0.5) * 0.305,
            scores.loc[GAINS, control],
            height=0.265,
            facecolor=color,
            edgecolor="white",
            linewidth=0,
            hatch="////" if j else None,
        )
        patches.append(bars[0])
        comparison.bar_label(bars, fmt="%.4f", padding=2.3, fontsize=8.55, weight="bold")
    comparison.set_yticks(range(4), [rf"$\rho={g:.2f}$" for g in GAINS])
    comparison.set(
        xlim=(0, 0.116), xticks=[0, 0.05, 0.10], ylim=(3.5, -0.5), xlabel="Mean deviation"
    )
    comparison.grid(False)
    comparison.tick_params(axis="y", length=0, pad=3.3)
    for side in ["top", "right"]:
        comparison.spines[side].set_visible(False)
    for side in ["bottom", "left"]:
        comparison.spines[side].set(linewidth=0.85, edgecolor="black")
    legend(fig, lines, patches)
    save(fig, "feedback")


def forecasts():
    x = pd.read_csv(STEAM / "surrogate_long_rollouts.csv").query("case==2")
    assert x.n_test.eq(20).all()
    fig, axes = grid("forecasts")
    for i, ax in enumerate(axes):
        wc, channel = i % 2 + 1, ["output", "observation"][i // 2]
        curves = x[(x.wc == wc) & (x.channel == channel)].pivot(
            index="horizon", columns="model", values="rmse"
        )
        np.testing.assert_array_equal(curves.index, STEPS)
        lines = []
        for key, label, color, ls in [
            ("GRU ensemble", "GRU ensemble", BLUE, "-"),
            ("Damped linear", "Linear", "#D18C16", "--"),
            ("Persistence", "Persistence", "#808080", "-."),
        ]:
            lines += ax.plot(STEPS, curves[key], lw=1.24, ls=ls, c=color, label=label)
        panel(ax, i, ["Drum level", "Process measurements"][i // 2] + f", WC{wc}")
        time_axis(ax, i >= 2, False)
        ax.set_ylim(0, 0.255 if i < 2 else 0.445)
        if i % 2 == 0:
            ax.set_ylabel("RMSE")
    legend(fig, lines)
    save(fig, "forecasts")


def steam():
    data = pd.read_csv(STEAM / "runs.csv")
    obs = np.empty((len(data), 200))
    for wc, group in data.groupby("wc"):
        obs[group.index] = np.load(STEAM / f"wc{wc}_outputs.npz")["level"]
    error = abs(obs - 0.5)
    np.testing.assert_allclose(data.mae, error[:, 50:150].mean(1), atol=1e-6)
    np.testing.assert_allclose(data.recovery, error[:, 150:].mean(1), atol=1e-6)
    data["peak"] = error[:, 50:150].max(1)
    data["late"] = error[:, 125:150].mean(1)
    metrics = ["mae", "rmse", "travel", "return", "recovery", "deviation", "peak", "late"]
    means = data.groupby(["wc", "model", "gain", "method", "seed"])[metrics].mean().reset_index()
    shifted = means.query("gain!=1")
    per_seed = shifted.groupby(["method", "seed"])[metrics].mean()
    summary = per_seed.groupby("method").mean()
    pooled = shifted.groupby(["method", "gain"])[metrics].mean()
    separate = (
        data.query("gain!=1 and (wc!=1 or fit!=17)")
        .groupby(["wc", "model", "method", "gain"])
        .mae.mean()
        .groupby(["method", "gain"])
        .mean()
    )
    ref = pd.read_csv(STEAM / "independent_fits.csv", index_col="method")
    np.testing.assert_allclose(separate.unstack().loc[ref.index], ref)
    assert not pooled.isna().any().any()
    fig, axes = grid("steam")
    for i, (ax, curves, title, label) in enumerate(
        zip(
            axes,
            [pooled.mae, pooled.peak, pooled.recovery, separate],
            ["During the pulse", "Peak error", "After the pulse", "Separate models"],
            ["Drum level MAE", "Mean peak error", "Drum level MAE", "Drum level MAE"],
        )
    ):
        handles = [line(ax, GAINS, curves.loc[m], m, True) for m in THERMAL]
        panel(ax, i, title)
        gain_axis(ax, GAINS, r"Input gain $\rho$" if i >= 2 else "")
        ax.set_ylabel(label)
        ax.margins(y=0.13)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    legend(fig, handles)
    save(fig, "steam")

    # Running MAE from the first pulse sample, with equal weights across the four cells.
    steps = STEPS[50:150]
    traces = pd.DataFrame(error[:, 50:150], columns=steps)
    keys = [data[k] for k in ["wc", "model", "gain", "method"]]
    cells = traces.groupby(keys).mean()
    curves = cells.groupby(["gain", "method"]).mean()
    curves = curves.loc[pd.MultiIndex.from_product([GAINS, THERMAL], names=curves.index.names)]
    curves = curves.cumsum(axis=1).div(steps - 50, axis=1)
    np.testing.assert_allclose(
        curves[150].unstack().loc[GAINS, THERMAL],
        pooled.mae.unstack().loc[THERMAL, GAINS].T,
        atol=1e-7,
    )

    LAYOUT["steam_tracking"] = (512, 330, 44, 12, 52, 20, 38, 38)
    fig, axes = grid("steam_tracking")
    lo = np.floor(100 * curves.to_numpy().min() - 0.20) / 100
    hi = np.ceil(100 * curves.to_numpy().max() + 0.20) / 100
    for i, (ax, gain) in enumerate(zip(axes, GAINS)):
        handles = []
        for j, name in enumerate(THERMAL):
            artist = line(ax, steps, curves.loc[(gain, name)].to_numpy(), name)
            artist.set_markevery((3 + 3 * j, 25))
            if MARKS[name] == "*":
                artist.set_markersize(5.5)
            handles.append(artist)
        panel(ax, i, rf"$\rho$ = {gain:.2f}")
        ax.set(
            xlim=(50, 151),
            xticks=[51, 75, 100, 125, 150],
            ylim=(lo, hi),
            yticks=np.arange(lo, hi + 0.005, 0.01),
        )
        if i % 2 == 0:
            ax.set_ylabel("Running MAE")
        if i >= 2:
            ax.set_xlabel("Sample")
    legend(fig, handles)
    save(fig, "steam_tracking")

    curves.columns.name = "sample"
    methods = [m for m in DISPLAY_ORDER if m in THERMAL]
    ordered = curves.reindex(pd.MultiIndex.from_product([GAINS, methods], names=curves.index.names))
    ordered.stack().rename("mae").to_csv(FIG / "drum_tracking_mae.csv")
    breakdown = shifted.groupby(["wc", "model", "method"]).mae.mean().unstack()[THERMAL]
    np.testing.assert_allclose(breakdown.mean(), summary.mae[THERMAL])
    breakdown[methods].to_csv(FIG / "drum_tracking_cells.csv")


def paired_starts():
    raw = pd.read_csv(NNS / "traces.csv.gz", dtype={"run": str})
    nns_scores = (
        raw.query("51<=step<=150 and gain!=1 and cohort!='matched'")
        .groupby(["gain", "start", "method"])
        .deviation.mean()
        .unstack()
    )
    steam_scores = (
        pd.read_csv(STEAM / "runs.csv")
        .query("gain!=1")
        .groupby(["wc", "model", "gain", "start", "method"])
        .mae.mean()
        .groupby(["gain", "start", "method"])
        .mean()
        .unstack()
    )
    assert nns_scores.shape == (20, 9) and steam_scores.shape == (20, 7)
    assert not any(m.isna().any().any() for m in (nns_scores, steam_scores))
    draw_starts(nns_scores, steam_scores)


def draw_starts(nns_scores, steam_scores):
    fig, axes = grid("starting_histories", 1, 2)
    for i, (ax, mat, title, label) in enumerate(
        zip(
            axes,
            [nns_scores, steam_scores],
            ["Nonlinear process", "Steam drum"],
            ["Mean deviation", "Drum level MAE"],
        )
    ):
        panel(ax, i, title)
        ax.grid(False)
        ax.grid(axis="x", color="#D0D5D8", lw=0.46)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        names = [m for m in DISPLAY_ORDER if m in mat]
        ax.set_yticks(range(len(names)), names)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_xlabel(label)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        for j, name in enumerate(names):
            y = mat[name].unstack("start")
            ax.hlines(j, y.min().min(), y.max().max(), color=COLORS[name], lw=0.92, zorder=1)
            for pos, vals in zip(np.linspace(-0.274, 0.274, 4), y.to_numpy()):
                ax.scatter(
                    vals,
                    np.full(5, j + pos),
                    facecolors="white",
                    edgecolors=COLORS[name],
                    s=9.1,
                    linewidth=0.81,
                    zorder=2,
                )
            ax.scatter(
                y.to_numpy().mean(),
                j,
                marker="D",
                s=37,
                lw=0.62,
                edgecolor="white",
                color=COLORS[name],
                zorder=4,
            )
        if i == 0:
            ax.set(xlim=(-0.002, 0.121), xticks=[0, 0.03, 0.06, 0.09, 0.12])
        else:
            ax.set(xlim=(0.018, 0.222), xticks=[0.04, 0.08, 0.12, 0.16, 0.20])
        assert mat.min().min() >= ax.get_xlim()[0] and mat.max().max() <= ax.get_xlim()[1]
    save(fig, "starting_histories")


def sintering():
    _, local, _, _ = coordinates()
    ok = (local >= 0) & (local <= 1)
    assert ok.sum().sum() == 951 and ok.iloc[:154].all().all()
    steps = np.arange(1, 168)
    fig, axes = grid("sintering", 2, 3)
    for i, (ax, title) in enumerate(
        zip(axes, ["Trolley speed", "Flue flow"] + [f"Windbox {j}" for j in range(20, 24)])
    ):
        panel(ax, i, title)
        ax.axhline(1, c=INK, lw=0.86, ls="--")
        y = local.iloc[:, i].to_numpy()
        ax.plot(steps, y, c="#4C70B0" if i < 2 else "#3D8B8B", lw=1.27)
        outside = ~ok.iloc[:, i].to_numpy()
        ax.scatter(
            steps[outside], y[outside], s=11, color=RED, edgecolor="white", linewidth=0.28, zorder=5
        )
        ax.set(ylim=(0, 1.29), yticks=[0, 0.5, 1], xticks=[1, 50, 100, 150], xlim=(1, 170))
        if i % 3 == 0:
            ax.set_ylabel("Local coordinate")
        if i >= 3:
            ax.set_xlabel("Sample")
        assert y.max() < 1.25 and y.min() > 0
    save(fig, "sintering")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    scale()
    coverage()
    gain_pulses()
    nns()
    forecasts()
    steam()
    paired_starts()
    sintering()
    print(f"Saved {len(FIGURES)} figures in {FIG}")
