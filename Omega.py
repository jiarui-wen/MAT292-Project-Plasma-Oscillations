import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# Variables named x and t are dimensionless
# PDE: u_tt = 3 u_xx - u
# --------------------------------------------------

def laplacian_periodic(u, dx):
    """Second derivative with periodic BCs (dimensionless)."""
    return (np.roll(u, -1) - 2*u + np.roll(u, 1)) / dx**2

def laplacian_spec(u, k2):
    # u_xx in Fourier space: FFT -> multiply by -(k^2) -> IFFT
    return np.fft.ifft(-k2 * np.fft.fft(u)).real

dt_factors = [1, 0.99, 0.97, 0.95,0.9,0.8,0.7, 0.6,0.5, 0.4, 0.3,0.2, 0.1, 0.05]
errs_fd = []
errs_sp = []
dts = []

for fac in dt_factors:
    # dimensionless domain and grid
    L = 2 * np.pi
    N = 256
    dx = L / N
    x  = np.linspace(0, L, N, endpoint=False)

    # time stepping (spectral-safe)
    kmax = np.pi / dx
    dt_stable = 2.0 / np.sqrt(1.0 + 3.0 * kmax**2)
    dt = fac * dt_stable
    t_end = 40.0
    steps = int(t_end / dt)

    # spectral wave numbers
    k = 2*np.pi*np.fft.fftfreq(N, d=dx)
    k2 = k**2

    # initial condition: u(x,0) = A cos(k x)
    A = 1e-3
    mode_number1 = 2
    k1 = mode_number1 * 2 * np.pi / L
    # mode_number2 = 3
    # k2 = mode_number2 * 2 * np.pi / L
    # u0 = A * np.cos(k1 * x) + A * np.cos(k2 * x)
    u0 = A * np.cos(k1 * x)
    Omega= np.sqrt(1.0 + 3.0 * k1**2)

    # initial time derivative: u_t(x,0) = 0
    ut0 = np.zeros_like(u0)

    # initialize FD and spectral states
    u_prev_fd = u0.copy()
    u_prev_sp = u0.copy()

    acc0_fd = 3.0 * laplacian_periodic(u0, dx) - u0
    acc0_sp = 3.0 * laplacian_spec(u0, k2) - u0

    u_curr_fd = u0 + dt * ut0 + 0.5 * dt**2 * acc0_fd
    u_curr_sp = u0 + dt * ut0 + 0.5 * dt**2 * acc0_sp

    # probe signal at one location
    probe_idx = 0
    probe_t = [0.0]
    probe_u_fd = [u_prev_fd[probe_idx]]
    probe_u_sp = [u_prev_sp[probe_idx]]


    t = 0.0
    for step in range(1, steps + 1):
        lap_fd = laplacian_periodic(u_curr_fd, dx)
        lap_sp = laplacian_spec(u_curr_sp, k2)
        acc_fd = 3.0 * lap_fd - u_curr_fd
        acc_sp = 3.0 * lap_sp - u_curr_sp
        u_next_fd = 2.0 * u_curr_fd - u_prev_fd + (dt**2) * acc_fd
        u_next_sp = 2.0 * u_curr_sp - u_prev_sp + (dt**2) * acc_sp

        u_prev_fd = u_curr_fd
        u_curr_fd = u_next_fd
        u_prev_sp = u_curr_sp
        u_curr_sp = u_next_sp
        t += dt

        probe_t.append(t)
        probe_u_fd.append(u_curr_fd[probe_idx])
        probe_u_sp.append(u_curr_sp[probe_idx])


    probe_t = np.array(probe_t)
    probe_u_fd = np.array(probe_u_fd)
    probe_u_sp = np.array(probe_u_sp)

    # estimate omega from zero crossings for FD method
    ################################################################################
    # indices where sign changes
    sign_change = np.where(np.sign(probe_u_fd[:-1]) * np.sign(probe_u_fd[1:]) < 0)[0]

    # linear interpolation to estimate crossing times
    t_cross = []
    for i in sign_change:
        t0, t1 = probe_t[i], probe_t[i+1]
        u0, u1 = probe_u_fd[i], probe_u_fd[i+1]
        tc = t0 - u0*(t1 - t0)/(u1 - u0)  # linearly interpolated root
        t_cross.append(tc)

    t_cross = np.array(t_cross)

    # crossings are half-period apart, so take every other crossing for full period
    t_cross = t_cross[4:]          # skip early ones
    T_half = np.diff(t_cross)
    T_num = 2*np.mean(T_half)      # convert half-period to full period
    Omega_num = 2*np.pi / T_num

    errs_fd.append(abs(Omega_num - Omega))

    # do the same for spectral method
    ################################################################################
    # indices where sign changes
    sign_change = np.where(np.sign(probe_u_sp[:-1]) * np.sign(probe_u_sp[1:]) < 0)[0]

    # linear interpolation to estimate crossing times
    t_cross = []
    for i in sign_change:
        t0, t1 = probe_t[i], probe_t[i+1]
        u0, u1 = probe_u_sp[i], probe_u_sp[i+1]
        tc = t0 - u0*(t1 - t0)/(u1 - u0)  # linearly interpolated root
        t_cross.append(tc)

    t_cross = np.array(t_cross)

    # crossings are half-period apart, so take every other crossing for full period
    t_cross = t_cross[4:]          # skip early ones
    T_half = np.diff(t_cross)
    T_num = 2*np.mean(T_half)      # convert half-period to full period
    Omega_num = 2*np.pi / T_num

    errs_sp.append(abs(Omega_num - Omega))
    ################################################################################
    dts.append(dt)

plt.figure()
plt.plot(dts, errs_fd, marker='o', label="Finite Difference")
plt.plot(dts, errs_sp, marker='o', label="Fourier Spectral")
plt.xlabel(r"$\Delta\tau$")
plt.ylabel(r"$|\Omega_{\mathrm{num}}-\Omega|$")
# plt.title("Frequency error vs timestep")
plt.legend()
plt.tight_layout()
plt.show()


# --------------------------------------------------
# Dimensional analysis: convert to physical units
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
