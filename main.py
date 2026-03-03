"""
JSSP Metaheuristic Runner — PSO
Runs PSO 10 times per instance, computes statistics, and generates Gantt + convergence plots.
Usage: python main.py ta01.txt
       python main.py ta01.txt ta31.txt
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from jssp_parser import parse_instance
from pso_jssp import run_pso

# Best known makespans for Taillard instances (for Gap %)
BEST_KNOWN = {
    "ta01.txt": 1231,
    "ta31.txt": 1764,
    "ta70.txt": 2995,
    "ta80.txt": 3071,
}

# PSO hyper-parameters per instance
# ta80 → 100 jobs × 20 machines → dim=2000, needs more particles & iterations
PSO_PARAMS = {
    "default":  {"n_particles": 30, "max_iter": 200},
    "ta70.txt": {"n_particles": 60, "max_iter": 1000},
    "ta80.txt": {"n_particles": 60, "max_iter": 1000},
}

N_RUNS = 10
RESULTS_DIR = "results"


def run_instance(filepath: str, seeds: list):
    """Run PSO N_RUNS times for one instance. Return stats and best run data for plots."""
    n_jobs, n_machines, jobs = parse_instance(filepath)
    best_known = BEST_KNOWN.get(os.path.basename(filepath))
    if best_known is None:
        best_known = 0  # unknown; gap will be N/A or 0

    pso_cfg = PSO_PARAMS.get(os.path.basename(filepath), PSO_PARAMS["default"])
    print(
        f"  PSO config: n_particles={pso_cfg['n_particles']}, "
        f"max_iter={pso_cfg['max_iter']}"
    )

    makespans = []
    all_convergence = []
    best_makespan = np.inf
    best_schedule = None
    best_seed = None

    for run_idx, seed in enumerate(seeds, start=1):
        print(f"  Run {run_idx}/{len(seeds)}  seed={seed} ...", flush=True)
        m, schedule, convergence = run_pso(
            n_jobs, n_machines, jobs,
            n_particles=pso_cfg["n_particles"],
            max_iter=pso_cfg["max_iter"],
            seed=seed,
        )
        print(f"    -> makespan = {m:.0f}", flush=True)
        makespans.append(m)
        all_convergence.append(convergence)
        if m < best_makespan:
            best_makespan = m
            best_schedule = schedule
            best_seed = seed

    best_val = float(np.min(makespans))
    stats = {
        "best": best_val,
        "worst": float(np.max(makespans)),
        "avg": float(np.mean(makespans)),
        "std": float(np.std(makespans)),
        "gap_pct": 100.0 * (best_val - best_known) / best_known if best_known else 0.0,
    }

    return {
        "filepath": filepath,
        "name": os.path.splitext(os.path.basename(filepath))[0],
        "n_jobs": n_jobs,
        "n_machines": n_machines,
        "best_known": best_known,
        "makespans": makespans,
        "all_convergence": all_convergence,
        "stats": stats,
        "best_schedule": best_schedule,
        "best_seed": best_seed,
    }


def print_stats(data: dict):
    """Print statistics table for one instance."""
    s = data["stats"]
    name = data["name"]
    print(f"\n--- {name} ---")
    print(f"  Best:    {s['best']:.0f}")
    print(f"  Worst:   {s['worst']:.0f}")
    print(f"  Average: {s['avg']:.2f}")
    print(f"  Std Dev: {s['std']:.2f}")
    if data["best_known"]:
        print(f"  Gap %:   {s['gap_pct']:.2f}%")


def plot_gantt(data: dict, outpath: str):
    """Generate Gantt chart: machines on Y-axis, time on X-axis, bars color by job."""
    schedule = data["best_schedule"]
    n_jobs = data["n_jobs"]
    n_machines = data["n_machines"]
    if not schedule:
        return

    fig, ax = plt.subplots(figsize=(12, max(6, n_machines * 0.5)))
    for job_id, op_id, machine_id, start, duration in schedule:
        color = plt.cm.tab20((job_id % 20) / 19.0)
        rect = Rectangle(
            (start, n_machines - 1 - machine_id),
            duration,
            0.85,
            facecolor=color,
            edgecolor="black",
            linewidth=0.5,
        )
        ax.add_patch(rect)
        ax.text(
            start + duration / 2,
            n_machines - 1 - machine_id + 0.425,
            f"J{job_id}",
            ha="center",
            va="center",
            fontsize=7,
            color="white" if max(color[:3]) < 0.5 else "black",
        )
    ax.set_xlim(0, data["stats"]["best"] * 1.02)
    ax.set_ylim(-0.1, n_machines)
    ax.set_yticks(np.arange(n_machines - 0.5, -0.5, -1))
    ax.set_yticklabels([f"M{m}" for m in range(n_machines)])
    ax.set_xlabel("Time")
    ax.set_ylabel("Machine")
    ax.set_title(f"Gantt — {data['name']} (Best makespan: {data['stats']['best']:.0f})")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_convergence(data: dict, outpath: str):
    """Convergence plot: best makespan vs iteration, all 10 runs + average."""
    all_conv = data["all_convergence"]
    n_iters = len(all_conv[0])
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, conv in enumerate(all_conv):
        ax.plot(conv, alpha=0.4, color="steelblue", linewidth=0.8)
    mean_conv = np.mean(all_conv, axis=0)
    ax.plot(mean_conv, color="darkblue", linewidth=2, label="Average")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best makespan")
    ax.set_title(f"Convergence — {data['name']}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <instance1.txt> [instance2.txt ...]")
        sys.exit(1)

    instances = sys.argv[1:]
    seeds = list(range(42, 42 + N_RUNS))
    os.makedirs(RESULTS_DIR, exist_ok=True)

    for filepath in instances:
        if not os.path.isfile(filepath):
            print(f"File not found: {filepath}")
            continue
        data = run_instance(filepath, seeds)
        print_stats(data)
        plot_gantt(data, os.path.join(RESULTS_DIR, f"{data['name']}_gantt.png"))
        plot_convergence(
            data, os.path.join(RESULTS_DIR, f"{data['name']}_convergence.png")
        )
        print(f"  Charts saved to {RESULTS_DIR}/")

    print("\nDone.")


if __name__ == "__main__":
    main()
