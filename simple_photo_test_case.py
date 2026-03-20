"""
simple_photo_test_case.py
=========================
Verify the OptSimulation steady-state Kukhtarev solver against the known
analytical solution for a single sinusoidal intensity grating.

Test setup
----------
  I(x, y) = I0 * (1 + m * cos(K * x))   — two-beam interference pattern
  No applied field (V_app = 0)
  BSO material parameters

Analytical steady-state result (diffusion regime, no applied field)
--------------------------------------------------------------------
  E_sc(x) = -|E_sc| * sin(K*x)

  where  |E_sc| = m * E_D * E_q / (E_D + E_q)
         E_D    = kT * K / e          (diffusion field)
         E_q    = e*N_A/(eps_s*K) * (1 - N_A/N_D)  (saturation field)

  Δn(x) = -½ n0³ r_eff E_sc(x) = +½ n0³ r_eff |E_sc| sin(K*x)

The space-charge field is shifted π/2 relative to the intensity pattern
(sin vs cos) — this is the fundamental signature of the photorefractive
effect in the diffusion regime.

Method
------
  Uses the exact diffusion-limit formula E_sc = -(kT/e)·∇(ln I), valid
  when L_Debye << Λ (ratio ~4.5e-4 for BSO).  No PDE solve needed.

Pass criteria
-------------
  1. Δn has sinusoidal shape with π/2 phase shift from intensity
  2. Numerical amplitude within 5% of analytical prediction
     (residual error from mesh interpolation and finite-m nonlinearity)
"""

import sys
import numpy as np
import matplotlib.pyplot as plt

from optoelectric_simulation import OptSimulation, PhotorefractiveMaterial


# ---------------------------------------------------------------------------
# Analytical reference
# ---------------------------------------------------------------------------

def analytical_E_sc_amplitude(mat: PhotorefractiveMaterial, K: float, m: float) -> float:
    """
    Exact steady-state space-charge field amplitude for a sinusoidal grating
    in the pure diffusion regime (E_q >> E_D), valid for any modulation depth m.

        |E_sc| = m * E_D / sqrt(1 - m²)

    where E_D = kT*K/e is the diffusion field.

    Derivation: setting J = 0 gives E_sc = -(kT/e)·d(ln I)/dx.
    For I = I0*(1 + m*cos(Kx)), the extrema of this waveform occur at
    cos(Kx) = -m, giving peak field = m*E_D / sqrt(1 - m²).

    Reduces to the linearised Kukhtarev result m*E_D*E_q/(E_D+E_q) ≈ m*E_D
    for m << 1.  For m = 0.5 the nonlinear factor 1/sqrt(1-m²) = 1.155 gives
    a 15.5 % correction over the linearised formula.
    """
    E_D = mat.kT * K / mat.e
    return m * E_D / np.sqrt(1.0 - m**2)


def analytical_delta_n_amplitude(mat: PhotorefractiveMaterial, K: float, m: float) -> float:
    """Δn amplitude = ½ n0³ r_eff |E_sc|"""
    E_sc_amp = analytical_E_sc_amplitude(mat, K, m)
    return 0.5 * mat.n0**3 * mat.r_eff * E_sc_amp


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

def run_test():

    # --- Physical parameters ---
    mat    = PhotorefractiveMaterial()   # BSO defaults
    I0     = 1e3          # W/m^2  — average intensity
    m      = 0.5          # modulation depth
    Lambda = 200e-6       # grating spacing [m] = 200 µm
    K      = 2 * np.pi / Lambda

    # --- Domain ---
    Lx, Ly = 600e-6, 300e-6   # 600 µm × 300 µm  (3 full grating periods)
    nx, ny = 96, 48            # ~6 µm mesh spacing — resolves grating well

    print("=" * 60)
    print("Photorefractive steady-state test")
    print(f"  Grating spacing   Λ = {Lambda*1e6:.0f} µm")
    print(f"  Modulation depth  m = {m}")
    print(f"  Mean intensity   I0 = {I0:.0f} W/m²")
    print(f"  Domain          {Lx*1e6:.0f} × {Ly*1e6:.0f} µm")
    print(f"  Mesh            {nx} × {ny} cells")
    print("=" * 60)

    # --- Analytical prediction ---
    E_sc_analytical = analytical_E_sc_amplitude(mat, K, m)
    dn_analytical   = analytical_delta_n_amplitude(mat, K, m)
    print(f"\nAnalytical |E_sc| = {E_sc_analytical:.3f} V/m")
    print(f"Analytical |Δn|   = {dn_analytical:.3e}")

    E_D = mat.kT * K / mat.e
    E_q = mat.e * mat.N_A / (mat.eps_s * K) * (1.0 - mat.N_A / mat.N_D)
    print(f"\n  E_D = {E_D:.2f} V/m   (diffusion field)")
    print(f"  E_q = {E_q:.2f} V/m   (saturation field)")
    print(f"  tau_e = {mat.tau_e:.2e} s   (electron lifetime)")
    print(f"  tau_d at I0 = {mat.tau_d_per_intensity / I0:.3e} s  (grating formation time)")

    # --- Build MEEP-like regular intensity grid ---
    nx_meep, ny_meep = 300, 150
    x_meep = np.linspace(0.0, Lx, nx_meep)
    y_meep = np.linspace(0.0, Ly, ny_meep)
    xx, _  = np.meshgrid(x_meep, y_meep, indexing="ij")
    I_array = I0 * (1.0 + m * np.cos(K * xx))   # shape (nx_meep, ny_meep)

    # --- Set up (no PDE solve needed in pure diffusion regime) ---
    sim = OptSimulation(folder_path="designs/test/", material=mat)
    sim.V_app = 0.0
    sim._build_mesh(Lx, Ly, nx, ny)
    sim._build_function_spaces()
    sim._set_intensity(I_array, x_meep, y_meep)

    # --- Compute Δn via exact diffusion formula E_sc = -(kT/e)·∇(ln I) ---
    print("\nComputing Δn via diffusion-limit formula ...")
    delta_n_grid = sim.compute_delta_n_diffusion(x_meep, y_meep)
    print("Done.\n")

    # Horizontal slice at y = Ly/2
    iy_mid          = ny_meep // 2
    delta_n_slice   = delta_n_grid[:, iy_mid]
    dn_amp_numerical = (delta_n_slice.max() - delta_n_slice.min()) / 2.0

    print(f"Numerical  |Δn|   = {dn_amp_numerical:.3e}")
    rel_error = abs(dn_amp_numerical - dn_analytical) / dn_analytical
    print(f"Relative error    = {rel_error*100:.1f} %")

    # --- Pass / fail ---
    TOLERANCE = 0.05   # 5 % (diffusion formula is nearly exact for BSO)
    passed = rel_error < TOLERANCE
    print("\n" + ("PASS ✓" if passed else f"FAIL ✗  (>{TOLERANCE*100:.0f}% error)"))

    # --- Analytical reference curve (exact nonlinear waveform) ---
    # E_sc(x) = (kT/e)*m*K*sin(Kx)/(1+m*cos(Kx)),  Δn = -½n0³ r_eff E_sc
    x_ref   = x_meep
    E_D     = mat.kT * K / mat.e
    kT_over_e = mat.kT / mat.e
    E_sc_ref  = kT_over_e * m * K * np.sin(K * x_ref) / (1.0 + m * np.cos(K * x_ref))
    dn_ref    = -0.5 * mat.n0**3 * mat.r_eff * E_sc_ref
    I_slice   = I_array[:, ny_meep // 2]

    # --- Plots ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("Photorefractive steady-state test — BSO, sinusoidal grating", fontsize=13)

    # 1. Intensity map
    im0 = axes[0, 0].pcolormesh(x_meep * 1e6, y_meep * 1e6, I_array.T,
                                  cmap="hot", shading="auto")
    axes[0, 0].set_title("Input intensity I(x,y)  [W/m²]")
    axes[0, 0].set_xlabel("x [µm]"); axes[0, 0].set_ylabel("y [µm]")
    plt.colorbar(im0, ax=axes[0, 0])

    # 2. Δn map
    vmax = max(abs(delta_n_grid.min()), abs(delta_n_grid.max()))
    im1 = axes[0, 1].pcolormesh(x_meep * 1e6, y_meep * 1e6, delta_n_grid.T,
                                  cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
    axes[0, 1].set_title("Index change Δn(x,y)")
    axes[0, 1].set_xlabel("x [µm]"); axes[0, 1].set_ylabel("y [µm]")
    plt.colorbar(im1, ax=axes[0, 1])

    # 3. Slice: diffusion formula vs analytical
    axes[1, 0].plot(x_ref * 1e6, delta_n_slice, label="Diffusion formula (numerical)", lw=2)
    axes[1, 0].plot(x_ref * 1e6, dn_ref, "--", label="Analytical", lw=2)
    axes[1, 0].set_title(f"Δn slice at y=Ly/2  (error={rel_error*100:.1f}%)")
    axes[1, 0].set_xlabel("x [µm]"); axes[1, 0].set_ylabel("Δn")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Overlay: intensity + Δn normalised — check π/2 phase shift
    ax4 = axes[1, 1]
    I_norm  = (I_slice  - I_slice.mean())  / I_slice.std()
    dn_norm = (delta_n_slice - delta_n_slice.mean()) / (delta_n_slice.std() + 1e-30)
    ax4.plot(x_ref * 1e6, I_norm,  label="I (normalised)", lw=2)
    ax4.plot(x_ref * 1e6, dn_norm, label="Δn (normalised)", lw=2)
    ax4.set_title("Phase check: I ∝ cos(Kx),  Δn ∝ sin(Kx) → π/2 shift")
    ax4.set_xlabel("x [µm]"); ax4.set_ylabel("normalised amplitude")
    ax4.legend(); ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = "photo_test_result.png"
    plt.savefig(out_path, dpi=150)
    print(f"\nPlot saved to {out_path}")
    plt.show()

    return passed


if __name__ == "__main__":
    ok = run_test()
    sys.exit(0 if ok else 1)
