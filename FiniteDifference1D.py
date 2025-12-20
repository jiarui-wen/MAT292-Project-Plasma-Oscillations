import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# DIMENSIONLESS solver
# Variables named x and t are dimensionless
# PDE: u_tt = 3 u_xx - u
# --------------------------------------------------

# dimensionless domain and grid
L = 2 * np.pi
N = 256
dx = L / N
x  = np.linspace(0, L, N, endpoint=False)

# time stepping (dimensionless)
kmax = np.pi / dx
dt_stable = 2.0 / np.sqrt(1.0 + 3.0 * kmax**2)
# dt = 0.9 * dt_stable
dt = 0.9*dt_stable
t_end = 40.0
steps = int(t_end / dt)

print(f"dx = {dx:.3e}, dt_stable ≈ {dt_stable:.3e}, using dt = {dt:.3e}")

# initial condition: u(x,0) = A cos(k x)
A = 1e-3
mode_number1 = 2
k1 = mode_number1 * 2 * np.pi / L
mode_number2 = 3
k2 = mode_number2 * 2 * np.pi / L
# u0 = A * np.cos(k1 * x) + A * np.cos(k2 * x)
u0 = A * np.cos(k1 * x)
Omega= np.sqrt(1.0 + 3.0 * k1**2)

# initial time derivative: u_t(x,0) = 0
ut0 = np.zeros_like(u0)

# alternative: propagating normal mode initial velocity
# omega1 = np.sqrt(1.0 + 3.0 * k1**2)
# ut0 = -A * omega1 * np.sin(k1 * x)

# alternative: non-normal mode initial velocity
# # ut0 = -A * 2 * np.sin(k1 * x)

plt.figure()
plt.plot(x, u0)
plt.xlabel("x  (dimensionless)")
plt.ylabel("u(x, t=0)")
plt.title("Initial spatial profile (dimensionless)")
plt.tight_layout()
plt.show()

def laplacian_periodic(u, dx):
    """Second derivative with periodic BCs (dimensionless)."""
    return (np.roll(u, -1) - 2*u + np.roll(u, 1)) / dx**2

# u at time index 0
u_prev = u0.copy()

# Taylor start for u at time index 1
# u_tt(x,0) = 3 u_xx(x,0) - u(x,0)
acc0 = 3.0 * laplacian_periodic(u0, dx) - u0
u_curr = u0 + dt * ut0 + 0.5 * (dt**2) * acc0

# probe signal at one location
probe_idx = 0
probe_t = [0.0]
probe_u = [u_prev[probe_idx]]

# times at which to store spatial profiles
snapshot_times = [0.0, 0.1, 0.2, 0.3, 0.4]
# snapshot_times = [0.0, 0.2, 0.4, 0.6, 0.8]
snapshots = {t_snap: None for t_snap in snapshot_times}

t = 0.0
for step in range(1, steps + 1):
    lap = laplacian_periodic(u_curr, dx)
    acc = 3.0 * lap - u_curr
    u_next = 2.0 * u_curr - u_prev + (dt**2) * acc

    u_prev = u_curr
    u_curr = u_next
    t += dt

    # store snapshots when we cross a target time
    for t_snap in snapshot_times:
        if snapshots[t_snap] is None and t >= t_snap:
            snapshots[t_snap] = u_curr.copy()

    probe_t.append(t)
    probe_u.append(u_curr[probe_idx])

# final spatial profile
plt.figure()
plt.plot(x, u_curr)
plt.xlabel("x  (dimensionless)")
plt.ylabel("u(x, t_final)")
plt.title("Final spatial profile (dimensionless)")
plt.tight_layout()

# probe over time
plt.figure()
plt.plot(probe_t, probe_u)
plt.xlabel("t  (dimensionless)")
plt.ylabel("u(x_probe, t)")
plt.title("Time signal at a single point (dimensionless)")
plt.tight_layout()

plt.show()

plt.figure()
for t_snap in snapshot_times:
    plt.plot(x, snapshots[t_snap], label=rf"$\tau = {t_snap:.1f}$")

plt.xlabel(r"$\xi$")
plt.ylabel(r"$u(\xi,\tau)$")
# plt.title(r"Spatial evolution of $u(\xi,\tau)$")
plt.legend()
plt.tight_layout()
plt.show()


# physical constants (SI units)
e = 1.602176634e-19        # elementary charge [C]
m_e = 9.1093837015e-31     # electron mass [kg]
eps0 = 8.8541878128e-12   # vacuum permittivity [F/m]
kB = 1.380649e-23         # Boltzmann constant [J/K]

n_e = 1.0e16              # electron number density [m^-3]
T_e_eV = 1.0              # electron temperature [eV]
T_e = T_e_eV * e          # electron temperature [J]

# plasma frequency wp
wp = np.sqrt(n_e * e**2 / (eps0 * m_e))   # [rad/s]

# thermal velocity v_th
vth = np.sqrt(T_e / m_e)                      # [m/s]

# Debye length
lambda_D = vth / wp                     # [m]

# -----------------------------
# Print results
# -----------------------------
print(f"Plasma frequency ω_p = {wp:.3e} rad/s")
print(f"Thermal velocity v_th = {vth:.3e} m/s")
print(f"Debye length λ_D = {lambda_D:.3e} m")

x_physical = lambda_D * x        # meters
t_physical = np.array(probe_t) / wp   # seconds
