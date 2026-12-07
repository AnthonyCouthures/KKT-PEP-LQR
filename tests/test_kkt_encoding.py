"""The SDP encodes the LQR problem correctly (no solver involved).

For a random plant of the class, the true optimal LQR trajectory gives values
for every free column. We check that (i) the KKT-defined columns (x_t, u_t,
p_t) then equal the Riccati trajectory, (ii) its Gram matrix satisfies all the
SDP constraints, and (iii) the SDP objective equals the criterion. So every
plant of the class is a feasible point: the SDP value is an upper bound.
"""
import numpy as np
import pytest

from kkt_pep.problems import ActuatorRinging, AnisotropicTuning, FirstStepAmplification, HorizonSensitivity
from kkt_pep.results import Plant

rng = np.random.default_rng(0)


def random_in_ball(shape, L):
    M = rng.standard_normal(shape)
    return M * (L * rng.uniform(0.3, 1.0) / np.linalg.norm(M, 2))


def random_sector(n, mu, L):
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (U * rng.uniform(mu, L, n)) @ U.T


def free_values(problem, plant, x0):
    """Numeric value of every free column, read off the Riccati trajectories."""
    trajs = problem.simulate(plant, x0)
    tags = {"first_step": {"": "lqr"}, "ringing": {"": "lqr"},
            "anisotropic": {"Q_": "tuned", "I_": "baseline"}, "horizon": {"N_": "horizon_N", "M_": "horizon_M"}}
    weights = {"tuned": (plant.Q, plant.S)}
    vals = {"x0": x0}
    for tag, key in tags[problem.name].items():
        t = trajs[key]
        Q, S = weights.get(key, (None, None))
        for i in range(len(t.u)):
            vals[f"{tag}yA{i}"] = plant.A @ t.x[i]
            vals[f"{tag}yB{i}"] = plant.B @ t.u[i]
            vals[f"{tag}qA{i}"] = plant.A.T @ t.p[i + 1]
            vals[f"{tag}qB{i}"] = plant.B.T @ t.p[i + 1]
            if Q is not None:
                vals[f"{tag}yQ{i}"] = Q @ t.x[i]
        if S is not None:
            vals[f"{tag}yS"] = S @ t.x[-1]
    return trajs, tags[problem.name], vals


CASES = [
    lambda: FirstStepAmplification(N=4, L_A=0.9, L_B=0.7, q=2.0, r=0.5, s=1.5),
    lambda: ActuatorRinging(N=3, L_A=1.1, L_B=0.4),
    lambda: AnisotropicTuning(N=3, L_Q=5.0, mu_Q=1.5, L_A=1.0, L_B=0.8, r=2.0),
    lambda: HorizonSensitivity(N=2, M=4, L_A=1.0, L_B=0.6),
]


@pytest.mark.parametrize("make", CASES)
def test_true_trajectory_is_feasible_and_exact(make):
    problem = make()
    n, m = 5, 2
    plant = Plant(A=random_in_ball((n, n), problem.A.L), B=random_in_ball((n, m), problem.B.L))
    if problem.name == "anisotropic":
        plant.Q = random_sector(n, problem.params["mu_Q"], problem.params["L_Q"])
        plant.S = random_sector(n, problem.params["mu_Q"], problem.params["L_Q"])
    x0 = rng.standard_normal(n)
    trajs, tags, vals = free_values(problem, plant, x0)

    for space in problem.gp.spaces():
        Psi_free = np.column_stack([vals[label] for label in space.free_labels])
        Psi = Psi_free @ space.V().T                          # every column, from the free ones
        for label, column in zip(space.labels, Psi.T):        # (i) KKT-defined columns = Riccati
            for tag, key in tags.items():
                for name in ("x", "u", "p"):
                    if label.startswith(tag + name) and label[len(tag + name):].isdigit():
                        expected = getattr(trajs[key], name)[int(label[len(tag + name):])]
                        np.testing.assert_allclose(column, expected, atol=1e-9)
        problem.gp.W[space.name].value = Psi_free.T @ Psi_free

    for con in problem.constraints[:-1]:                      # (ii) interpolation constraints hold
        assert np.max(con.violation()) < 1e-8 * max(1.0, np.abs(x0).max() ** 2)
    num, den = problem.measure(trajs)                         # (iii) objective = criterion
    assert problem.objective.value == pytest.approx(num, rel=1e-9, abs=1e-12)
    assert problem.constraints[-1].args[0].value == pytest.approx(den, rel=1e-9)
