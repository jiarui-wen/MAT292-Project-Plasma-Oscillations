import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# DIMENSIONLESS solver
# Variables named x and t are dimensionless
# PDE: u_tt = 3 u_xx - u
# --------------------------------------------------


def laplacian_periodic(u, dx):
    """Second derivative with periodic BCs (dimensionless)."""
    return (np.roll(u, -1) - 2*u + np.roll(u, 1)) / dx**2

def laplacian_spec(u, k2):
    # u_xx in Fourier space: FFT -> multiply by -(k^2) -> IFFT
    return np.fft.ifft(-k2 * np.fft.fft(u)).real

dt_factors = [0.5]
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
    t_end = 600.0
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

    def u_exact(x, t):
        return A*np.cos(k1*x)*np.cos(Omega*t)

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

    t_arr = []
    L2_fd = []
    L2_sp = []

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

        u_ex = u_exact(x, t)
        e_fd = u_curr_fd - u_ex
        e_sp = u_curr_sp - u_ex

        L2_fd.append(np.sqrt(dx*np.sum(e_fd**2)))
        L2_sp.append(np.sqrt(dx*np.sum(e_sp**2)))
        t_arr.append(t)

    plt.figure()
    plt.semilogy(t_arr, L2_fd, label="FD $L^2$ error")
    plt.semilogy(t_arr, L2_sp, label="Spectral $L^2$ error")
    plt.xlabel(r"$\tau$")
    plt.ylabel(r"$\|u_{\mathrm{num}}-u_{\mathrm{exact}}\|_2$")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # peak envelope of L2 error
    # ##############################################################
    L2_fd = np.array(L2_fd)
    L2_sp = np.array(L2_sp)
    t_arr = np.array(t_arr)

    # indices of local maxima
    pk_fd = np.where((L2_fd[1:-1] > L2_fd[:-2]) & (L2_fd[1:-1] > L2_fd[2:]))[0] + 1
    pk_sp = np.where((L2_sp[1:-1] > L2_sp[:-2]) & (L2_sp[1:-1] > L2_sp[2:]))[0] + 1

    # optionally drop early peaks (startup)
    pk_fd = pk_fd[3:]
    pk_sp = pk_sp[3:]

    plt.figure()
    plt.semilogy(t_arr[pk_fd], L2_fd[pk_fd], 'o', markersize=3,label="FD peak $L^2$")
    plt.semilogy(t_arr[pk_sp], L2_sp[pk_sp], 'o',  markersize=3, label="Spectral peak $L^2$")
    plt.xlabel(r"$\tau$")
    plt.ylabel(r"peak $L^2$ error")
    plt.legend()

    plt.figtext(0.5, -0.08, rf"$\Delta\tau = {dt:.3e}$", ha="center")
    plt.subplots_adjust(bottom=0.2)
    plt.tight_layout()
    plt.show()


    # t_final = t
    # u_ex_final = u_exact(x, t_final)
    # e_fd = u_curr_fd - u_ex_final
    # e_sp = u_curr_sp - u_ex_final

    # plt.figure()
    # plt.plot(x, e_fd, '--', label="FD - exact")
    # plt.plot(x, e_sp, '-',  label="Spectral - exact")
    # plt.xlabel(r"$\xi$")
    # plt.ylabel(r"$e(\xi,\tau_{\mathrm{final}})$")
    # plt.title(rf"Pointwise error at final time ($\tau={t_final:.3f}$)")
    # plt.legend()
    # plt.figtext(
    #     0.5, -0.08,
    #     rf"$\Delta\tau = {dt:.3e}$",
    #     ha="center",
    #     fontsize=11
    # )
    # plt.tight_layout()
    # plt.show()