"""Controllers, simulations, plots and numerical experiments for Homework 3.

The report contains the written answers for Questions 2, 5, 6 and 10.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FIGURES_DIR = RESULTS_DIR / "figures_q7_q8_q9"


# ============================================================================
# %% Question 1 — Prediction matrices used by both controllers
# ============================================================================


def C(T):
    if not isinstance(T, int) or T < 1:
        raise ValueError("T must be a positive integer.")

    coefficients = np.zeros((2*T, 2))
    coefficients[0::2, 0] = 1
    coefficients[0::2, 1] = np.arange(1, T + 1)
    coefficients[1::2, 1] = 1

    return np.kron(coefficients, np.eye(2))


def A(T):
    if not isinstance(T, int) or T < 1:
        raise ValueError("T must be a positive integer.")

    steps = np.arange(T)
    lag = steps[:, None] - steps[None, :] # see DISCLAIMER.md point 1.1

    coefficients = np.zeros((2*T, T))
    coefficients[0::2, :] = np.maximum(lag, 0)
    coefficients[1::2, :] = (lag >= 0)

    return np.kron(coefficients, np.eye(2))


# ============================================================================
# %% Question 3 — Unconstrained least-squares controller
# ============================================================================


def mpcfree(z_t, T):
    """Return the first 2D control of the optimal noise-free horizon-T plan."""
    state = np.asarray(z_t, dtype=float).reshape(4)
    plan = np.linalg.lstsq(A(T), -C(T) @ state, rcond=None)[0]
    return plan[:2]


# ============================================================================
# %% Question 4 — Simulate the free controller and plot its trajectory norms
# ============================================================================


def simulate_free(z0=(1, 0, 0, 0.25), T=10, sigma=0.01, steps=200, seed=329):
    """Return the initial and observed states, and each applied control."""
    rng = np.random.default_rng(seed)
    states = np.empty((steps + 1, 4))
    controls = np.empty((steps, 2))
    states[0] = z0
    for t in range(steps):
        x, v = states[t, :2], states[t, 2:]
        controls[t] = mpcfree(states[t], T)
        prediction = np.r_[x + v, v + controls[t]]
        states[t + 1] = prediction + sigma * rng.standard_normal(4)
    return states, controls


def run_q4():
    states, controls = simulate_free()
    distance = np.linalg.norm(states[:, :2], axis=1)
    speed = np.linalg.norm(states[:, 2:], axis=1)
    effort = np.max(np.abs(controls), axis=1)

    print("First control:", controls[0])
    print("Distance at step 4:", distance[4])
    print("Median distance and speed after step 19:", np.median(distance[20:]), np.median(speed[20:]))
    print("Commands exceeding the engine limit:", np.count_nonzero(effort > 0.01))

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 4.7), layout="constrained")
    axes[0].semilogy(distance, label=r"Distance to origin $\|x_t\|_2$", color="#195b88")
    axes[0].semilogy(speed, label=r"Speed $\|v_t\|_2$", color="#c45a16", alpha=0.82)
    axes[0].set_ylabel("State norms")
    axes[1].semilogy(effort, label=r"Largest absolute control component $\|u_t\|_\infty$", color="#267363")
    axes[1].axhline(0.01, ls="--", color="#473f42", label=r"Engine limit $u_{\max}=0.01$")
    axes[1].set(xlabel="Time step", ylabel="Control magnitude", xlim=(0, 200))
    for ax in axes:
        ax.grid(axis="y", which="major", alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)
    RESULTS_DIR.mkdir(exist_ok=True)
    fig.savefig(RESULTS_DIR / "q4_simulation.pdf")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)
    return states, controls


# ============================================================================
# %% Question 7 — Projected gradient descent for box-constrained controls
# ============================================================================


def projected_gradient_descent(A, C, z_t, u_max=0.01, step_factor=1,
                               tol=1e-6, max_iter=10000):
    if not 0 < step_factor < 2:
        raise ValueError("Choose a step factor between 0 and 2")

    alpha = step_factor / (np.linalg.norm(A, 2)**2)
    offset = C @ np.asarray(z_t).reshape(4)
    u = np.zeros(A.shape[1])

    for k in range(max_iter + 1):
        z = A @ u + offset
        gradient = A.T @ z
        u_next = np.clip(u - alpha * gradient, -u_max, u_max)

        # At a constrained optimum, projecting another step gives back u
        residual = np.linalg.norm(u_next - u) / alpha
        if residual <= tol or k == max_iter:
            return u, k, 0.5 * (z @ z), residual

        u = u_next


# ============================================================================
# %% Question 8 — Apply the first bounded control and compare solver settings
# ============================================================================


def mpcpgd(z_t, T, *, u_max=0.01, step_factor=1, tol=1e-6,
           max_iter=10000, return_info=False):

    u, k, cost, residual = projected_gradient_descent(A(T), C(T), z_t,
        u_max=u_max, step_factor=step_factor, tol=tol, max_iter=max_iter)

    # Only the first pair of commands is applied at the current time step (after the last iterate of PGD)
    first_control = u[:2].copy()

    if return_info:
        return first_control, {"updates": k, "cost": cost, "residual": residual}

    return first_control


def run_q8():
    initial_states = np.array([
        [1,  0,  0,  0.25],            # default z_0
        [-0.8,  0.4,  0.1, -0.05],
        [0.5, -0.7, -0.08,  0.12],
        [-0.3, -0.6, -0.04, -0.09],
        [0.02, -0.01, -0.003,  0.002],
        [-0.01,  0.03,  0.001, -0.004],
    ])

    print("First control for each initial state:")
    for initial_state in initial_states:
        first_control = mpcpgd(initial_state, T=10)
        print(first_control)

    print("-" * 73)

    # Compare the Q7 solver settings through the Q8 controller.

    z0 = initial_states[0]
    tol = 1e-6

    #                       T   u_max  step_factor
    cases = [
        ("default",         10,  0.01,  1),      # default case
        ("smaller step",    10,  0.01,  0.25),
        ("larger step",     10,  0.01,  1.8),
        ("T=1",              1,  0.01,  1),
        ("T=2",              2,  0.01,  1),
        ("T=5",              5,  0.01,  1),
        ("T=50",            50,  0.01,  1),
        ("weaker engine",   10,  0.005, 1),
        ("stronger engine", 10,  0.05,  1),
    ]

    print(f"{'Case':<17} {'Updates':>8} {'Cost':>11} {'Residual':>10} "
          f"{'Met tol':>8} First control")

    for label, T, bound, factor in cases:
        control, info = mpcpgd(z0, T, u_max=bound, step_factor=factor, tol=tol, return_info=True)

        met_tol = "yes" if info["residual"] <= tol else "no"
        print(f"{label:<17} {info['updates']:8d} {info['cost']:11.6f} "
              f"{info['residual']:10.2g} {met_tol:>8} {control}")

        if label == "default":
            default_control = control


    # One-step noise experiment - use the default control and the same random draw
    z1_predicted = np.r_[z0[:2] + z0[2:], z0[2:] + default_control]

    rng = np.random.default_rng(99)
    noise = rng.standard_normal(4)

    print("\nNoise experiment: predicted vs. observed state after one step")
    print("Predicted:", z1_predicted)

    for sigma in (0, 0.01, 0.05):
        z1_observed = z1_predicted + sigma * noise
        print(f"sigma = {sigma:.2f}   observed = {z1_observed.round(4)}")


# ============================================================================
# %% Question 9 — Compare bounded and free trajectories under the same disturbances
# ============================================================================


DEFAULT = (10, 0.01, 1.0, 0.01)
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


def simulate_pgd(z0, T=10, sigma=0.01, steps=200, seed=329,
                 u_max=0.01, tol=1e-6):
    rng = np.random.default_rng(seed)
    states = np.empty((steps + 1, 4))
    controls = np.empty((steps, 2))
    residuals = np.empty(steps)
    states[0] = z0

    for t in range(steps):
        x, v = states[t, :2], states[t, 2:]

        # Replan from the observed state and apply the first control
        controls[t], info = mpcpgd(states[t], T, u_max=u_max, tol=tol, return_info=True)
        residuals[t] = info["residual"]

        # Same dynamics and disturbance sequence as before
        prediction = np.r_[x + v, v + controls[t]]
        states[t + 1] = prediction + sigma * rng.standard_normal(4)

    return states, controls, residuals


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


def run_q9(free_states, free_controls):
    z0 = (1, 0, 0, 0.25)
    T = 10
    sigma = 0.01
    steps = 200
    seed = 329
    u_max = 0.01
    tol = 1e-6

    bounded_states, bounded_controls, residuals = simulate_pgd(z0, T=T, sigma=sigma, steps=steps, seed=seed, u_max=u_max, tol=tol)


    print(f"{'Controller':<12} {'Dist. at 4':>11} {'Median dist.':>13} "
          f"{'Median speed':>13} {'Steps over limit':>17}")

    for name, state_history, control_history in [
        ("Q4 free", free_states, free_controls),
        ("Q9 bounded", bounded_states, bounded_controls),
    ]:
        run_distance = np.linalg.norm(state_history[:, :2], axis=1)
        run_speed = np.linalg.norm(state_history[:, 2:], axis=1)
        run_effort = np.max(np.abs(control_history), axis=1)

        print(f"{name:<12} {run_distance[4]:11.4f} "
              f"{np.median(run_distance[20:]):13.4f} "
              f"{np.median(run_speed[20:]):13.4f} "
              f"{np.count_nonzero(run_effort > u_max):17d}")

    save_q9_figures(free_states, free_controls, bounded_states, bounded_controls,
                    u_max=u_max, seed=seed)
    save_parameter_figures()


# ============================================================================
# %% Run the homework experiments
# ============================================================================


def print_heading(number, title):
    print(f"\nQuestion {number} - {title}")
    print("-" * 64)


def main():
    horizon = 10
    initial_state = (1, 0, 0, 0.25)
    a, c = A(horizon), C(horizon)

    print_heading(1, "Prediction matrices")
    print(f"T = {horizon}: A has shape {a.shape}, C has shape {c.shape}.")

    print_heading(2, "Unique minimizer and Newton's method")
    print(f"A has rank {np.linalg.matrix_rank(a)} for {a.shape[1]} columns.")
    print("The Hessian is positive definite. One full Newton step solves the quadratic.")

    print_heading(3, "Unconstrained controller")
    print(f"First command for z0 = {initial_state}, T = {horizon}:", mpcfree(initial_state, horizon))

    print_heading(4, "Unconstrained closed-loop simulation")
    states, controls = run_q4()

    print_heading(5, "Constrained optimality")
    print("The bounded problem has a unique minimizer characterized by the KKT conditions.")

    print_heading(6, "Lagrangian dual")
    print("Strong duality holds. The derivation of the dual objective is in A.pdf.")

    print_heading(7, "Projected gradient descent")
    _, updates, cost, residual = projected_gradient_descent(a, c, initial_state)
    print(f"Default solve: {updates} updates, cost = {cost:.6f}, projected residual = {residual:.2g}")

    print_heading(8, "Bounded controller and solver settings")
    run_q8()

    print_heading(9, "Free and bounded trajectories under the same disturbances")
    run_q9(states, controls)

    print_heading(10, "Conclusions")
    print("Engine bounds slow the approach to the origin. See A.pdf for the discussion.")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
