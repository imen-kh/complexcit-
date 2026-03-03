"""
Particle Swarm Optimization (PSO) for Job Shop Scheduling Problem (JSSP).
Uses continuous position + Smallest Position Value (SPV) decoding to obtain
operation order, then evaluates makespan via schedule simulation.
"""

import numpy as np
from typing import List, Tuple


def decode_schedule(
    position: np.ndarray,
    n_jobs: int,
    n_machines: int,
    jobs: List[List[Tuple[int, int]]],
) -> Tuple[float, List[Tuple[int, int, int, int, int]]]:
    """
    Decode a continuous position vector to a schedule using SPV (Smallest Position Value).
    Returns makespan and list of (job_id, op_id, machine_id, start_time, duration).
    """
    N = n_jobs * n_machines
    # Order of operations: indices 0..N-1 sorted by position (ascending)
    order = np.argsort(position)
    # Map linear index to (job_id, op_id): op_index i -> job i//n_machines, op i%n_machines
    job_ready = [0] * n_jobs
    machine_ready = [0] * n_machines
    schedule = []

    for idx in order:
        job_id = idx // n_machines
        op_id = idx % n_machines
        machine_id, duration = jobs[job_id][op_id]
        start = max(job_ready[job_id], machine_ready[machine_id])
        schedule.append((job_id, op_id, machine_id, start, duration))
        job_ready[job_id] = start + duration
        machine_ready[machine_id] = start + duration

    makespan = max(machine_ready)
    return makespan, schedule


def run_pso(
    n_jobs: int,
    n_machines: int,
    jobs: List[List[Tuple[int, int]]],
    n_particles: int = 30,
    max_iter: int = 200,
    w: float = 0.7,
    c1: float = 1.5,
    c2: float = 1.5,
    seed: int = 42,
) -> Tuple[float, List[Tuple[int, int, int, int, int]], List[float]]:
    """
    Run PSO for JSSP.

    Returns:
        best_makespan: Best makespan found
        best_schedule: Schedule as list of (job_id, op_id, machine_id, start, duration)
        convergence: List of best makespan per iteration (length max_iter)
    """
    rng = np.random.default_rng(seed)
    N = n_jobs * n_machines
    # Bounds for position (standard in [0, 1] for SPV)
    pos_min, pos_max = 0.0, 1.0
    v_max = (pos_max - pos_min) * 0.2  # velocity clamp

    # Initialize particles
    position = rng.uniform(pos_min, pos_max, (n_particles, N))
    velocity = rng.uniform(-v_max, v_max, (n_particles, N))
    pbest_position = position.copy()
    pbest_makespan = np.full(n_particles, np.inf)

    for i in range(n_particles):
        pbest_makespan[i], _ = decode_schedule(
            position[i], n_jobs, n_machines, jobs
        )

    gbest_idx = np.argmin(pbest_makespan)
    gbest_makespan = float(pbest_makespan[gbest_idx])
    gbest_position = pbest_position[gbest_idx].copy()
    _, best_schedule = decode_schedule(
        gbest_position, n_jobs, n_machines, jobs
    )

    convergence = []

    for it in range(max_iter):
        r1 = rng.random((n_particles, N))
        r2 = rng.random((n_particles, N))
        velocity = w * velocity + c1 * r1 * (pbest_position - position) + c2 * r2 * (
            gbest_position - position
        )
        velocity = np.clip(velocity, -v_max, v_max)
        position = position + velocity
        position = np.clip(position, pos_min, pos_max)

        for i in range(n_particles):
            makespan, _ = decode_schedule(
                position[i], n_jobs, n_machines, jobs
            )
            if makespan < pbest_makespan[i]:
                pbest_makespan[i] = makespan
                pbest_position[i] = position[i].copy()
                if makespan < gbest_makespan:
                    gbest_makespan = makespan
                    gbest_position = position[i].copy()
                    _, best_schedule = decode_schedule(
                        gbest_position, n_jobs, n_machines, jobs
                    )

        convergence.append(gbest_makespan)

    return gbest_makespan, best_schedule, convergence
