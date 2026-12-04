from pathlib import Path
import numpy as np
from matplotlib.figure import Figure

DEFAULT = (10, 0.01, 1.0, 0.01)
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FIGURES_DIR = RESULTS_DIR / "figures_q7_q8_q9"
COLORS = ["#183c77", "#bb4916", "#00816c", "#804398", "#765310"]
GROUPS = {
    "step_size": ("PGD step size", [
        ("Default · 1/L", DEFAULT),
        ("Smaller · 0.25/L", (10, .01, .25, .01)),
        ("Larger · 1.8/L", (10, .01, 1.8, .01))]),
    "horizon": ("Prediction horizon", [
        ("Default · T = 10", DEFAULT),
        *((f"T = {t}", (t, .01, 1., .01)) for t in (1, 2, 5, 50))]),
    "engine": ("Engine strength", [
        ("Default · 0.01", DEFAULT),
        ("Weaker · 0.005", (10, .005, 1., .01)),
        ("Stronger · 0.05", (10, .05, 1., .01))]),
    "noise": ("Process noise", [
        ("Default · σ = 0.01", DEFAULT),
        ("σ = 0", (10, .01, 1., 0)),
        ("σ = 0.05", (10, .01, 1., .05))]),
}


def simulate(case, disturbances):
    """Run both axes together; bound=None selects the free least-squares controller."""
    horizon, bound, factor, sigma = case
    t = np.arange(horizon)
    lag = t[:, None] - t[None, :]
    a = np.empty((2 * horizon, horizon))
    a[::2] = np.maximum(lag, 0)
    a[1::2] = lag >= 0
    c = np.zeros((2 * horizon, 2))
    c[::2, 0] = 1
    c[::2, 1] = t + 1
    c[1::2, 1] = 1

    if bound is None:
        # Least squares is linear in the state; only the first row is applied
        first_control = np.linalg.lstsq(a, -c, rcond=None)[0][0]
    else:
        # Expand the Q7 gradient step once for this horizon.
        alpha = factor / np.linalg.norm(a, 2)**2
        transition = np.eye(horizon) - alpha * (a.T @ a)
        offset = -alpha * (a.T @ c)

    steps = len(disturbances)
    states = np.empty((steps + 1, 2, 2))  # position, velocity
    controls = np.empty((steps, 2))
    states[0] = [[1, 0], [0, 0.25]]
    for k, disturbance in enumerate(disturbances):
        if bound is None:
            controls[k] = first_control @ states[k]
        else:
            u = np.zeros((horizon, 2))
            bias = offset @ states[k]
            for _ in range(10_000):
                next_u = np.clip(transition @ u + bias, -bound, bound)
                if np.linalg.norm(next_u - u) <= alpha * 1e-6:
                    break
                u = next_u
            controls[k] = u[0]

        pos, vel = states[k]
        states[k + 1] = np.array([pos + vel, vel + controls[k]]) + sigma * disturbance

    return states.reshape(steps + 1, 4), controls


def rink_view(entries, paths):
    points = np.vstack([np.zeros((1, 2)), *(paths[case] for _, case in entries)])
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2
    side = 1.12 * max((high - low).max(), 0.1)
    return center, side


def export(key, title, entries, paths, output_dir):
    fig = Figure(figsize=(8.4, 6.8))
    ax = fig.add_axes([.10, .15, .64, .78])
    center, side = rink_view(entries, paths)
    ax.set_xlim(center[0] - side/2, center[0] + side/2)
    ax.set_ylim(center[1] - side/2, center[1] + side/2)
    fig.text(.085, .95, title, size=19, weight="bold")
    styles = ["-", "--", ":", "-.", "--"]
    for i, (label, case) in enumerate(entries):
        xy = paths[case]
        width = 1.7
        ax.plot(*xy.T, color=COLORS[i], ls=styles[i], lw=width, label=label)
    ax.scatter(1, 0, s=50, facecolors="white", edgecolors="#222222", zorder=6, label="Start")
    ax.scatter(0, 0, s=80, c="#222222", marker="*", zorder=6, label="Target")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    ax.set(xlabel="Horizontal position", ylabel="Vertical position", aspect="equal")
    ax.grid(alpha=.18)
    fig.text(.08, .035, "300 robot steps" +
             (" · shared disturbances, scaled by σ" if key == "noise" else " · σ = 0.01"))
    fig.savefig(output_dir / (key + ".png"), dpi=180)


def save_q9_figures(free_states, free_controls, bounded_states, bounded_controls,
                    *, u_max, seed, output_dir=FIGURES_DIR):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = [
        ("Q4 free", free_states, free_controls, "#BA531F", "#A47B08"),
        ("Q9 bounded", bounded_states, bounded_controls, "#184C81", "#3887B6"),
    ]

    fig = Figure(figsize=(9, 6), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True)
    rink = Figure(figsize=(7.4, 6), layout="constrained")
    plane = rink.subplots()

    for name, states, controls, distance_color, speed_color in runs:
        xy = states[:, :2]
        distance = np.linalg.norm(xy, axis=1)
        speed = np.linalg.norm(states[:, 2:], axis=1)
        effort = np.max(np.abs(controls), axis=1)

        top.semilogy(distance, "-", color=distance_color, label=f"{name} : distance")
        top.semilogy(speed, "-", color=speed_color, label=f"{name} : speed")
        bottom.semilogy(effort, "-", color=distance_color, label=name)
        plane.plot(*xy.T, color=distance_color, lw=1.8, label=name)

    steps = len(runs[0][2])
    top.set(title="Free and bounded MPC under the same disturbances", ylabel="State norms")
    bottom.axhline(u_max, color="#454545", ls=":", lw=1.3, label=f"Engine limit ({u_max:g})")
    bottom.set(xlabel="Time step", ylabel="Largest absolute control", xlim=(0, steps))
    for ax in (top, bottom):
        ax.grid(axis="y", alpha=0.22)
        ax.legend(loc="upper right", ncol=2, fontsize=9)
    top.legend(loc="upper right", ncol=2, fontsize=7,
           handlelength=1.3, columnspacing=0.8, labelspacing=0.2, borderpad=0.3)
    fig.savefig(out / "q9_state_and_control.png", dpi=180)

    start = runs[0][1][0, :2]
    plane.scatter(*start, s=55, facecolor="white", edgecolor="#222222", zorder=5, label="Start")
    plane.scatter(0, 0, s=95, marker="*", color="#222222", zorder=6, label="Target")
    points = np.vstack([np.zeros((1, 2))] + [states[:, :2] for _, states, _, _, _ in runs])
    low, high = points.min(axis=0), points.max(axis=0)
    cx, cy = (low + high) / 2
    radius = 0.55 * max(float(np.max(high - low)), 0.1)
    plane.set(xlim=(cx - radius, cx + radius), ylim=(cy - radius, cy + radius),
              aspect="equal", xlabel="Horizontal position", ylabel="Vertical position",
              title=f"Default trajectories · {steps} steps · seed {seed}")
    plane.grid(alpha=0.22)
    plane.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    rink.savefig(out / "q9_trajectories.png", dpi=180)



def save_parameter_figures():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    disturbances = np.random.default_rng(33).standard_normal((300, 2, 2))
    paths = {}
    for key, (title, entries) in GROUPS.items():
        print(f"Generating {key} comparison", flush=True)
        for _, case in entries:
            if case not in paths:
                states, _ = simulate(case, disturbances)
                paths[case] = states[:, :2]
        export(key, title, entries, paths, FIGURES_DIR)


def main():
    disturbances = np.random.default_rng(329).standard_normal((200, 2, 2))
    free_states, free_controls = simulate((10, None, 1, 0.01), disturbances)
    bounded_states, bounded_controls = simulate(DEFAULT, disturbances)
    save_q9_figures(free_states, free_controls, bounded_states, bounded_controls,
                    u_max=DEFAULT[1], seed=329)
    save_parameter_figures()
    print(f"Saved six PNGs in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
