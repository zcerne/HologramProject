import json
import os
import numpy as np
from dataclasses import dataclass, field
from fenics import (
    RectangleMesh, Point, Mesh,
    FiniteElement, MixedElement, FunctionSpace,
    Function, TestFunctions, split,
    DirichletBC, Constant, near,
    grad, dot, dx, derivative,
    NonlinearVariationalProblem, NonlinearVariationalSolver,
    assign, interpolate, project, VectorFunctionSpace,
    vertex_to_dof_map, dof_to_vertex_map,
)
from scipy.interpolate import RegularGridInterpolator, LinearNDInterpolator
from ufl import conditional, gt, ln as ufl_ln


@dataclass
class PhotorefractiveMaterial:
    """
    Material parameters for a photorefractive crystal.

    Defaults are set to BSO (Bi12SiO20).

    All units SI:
        mu      : electron mobility             [m^2 V^-1 s^-1]
        gamma_R : recombination rate constant   [m^3 s^-1]
        N_D     : total donor density           [m^-3]
        N_A     : acceptor density              [m^-3]
        eps_r   : relative static permittivity  [-]
        s       : photoionization coefficient   [m^2 J^-1]
        n0      : background refractive index   [-]
        r_eff   : effective EO coefficient      [m V^-1]
        T       : temperature                   [K]
    """
    # Transport
    mu      : float = 3e-6          # BSO electron mobility
    gamma_R : float = 1.65e-17      # BSO recombination constant

    # Trap densities
    N_D     : float = 1e25          # total donor density
    N_A     : float = 1e22          # acceptor (trap) density

    # Dielectric
    eps_r   : float = 56.0          # BSO relative static permittivity

    # Photoionization
    s       : float = 1e-5          # photoionization cross-section (approx)

    # Optical / electro-optic
    n0      : float = 2.62          # BSO refractive index
    r_eff   : float = 1.72e-12      # BSO r41 electro-optic coefficient [m/V]

    # Thermal
    T       : float = 300.0         # room temperature [K]

    # --- Derived constants (computed after init) ---
    eps_0   : float = field(init=False, repr=False, default=8.854e-12)
    e       : float = field(init=False, repr=False, default=1.602e-19)
    k_B     : float = field(init=False, repr=False, default=1.381e-23)

    def __post_init__(self):
        # Freeze the fundamental constants (user should not set these)
        object.__setattr__(self, 'eps_0', 8.854e-12)
        object.__setattr__(self, 'e',     1.602e-19)
        object.__setattr__(self, 'k_B',   1.381e-23)

    @property
    def eps_s(self) -> float:
        """Absolute static permittivity [F/m]."""
        return self.eps_r * self.eps_0

    @property
    def kT(self) -> float:
        """Thermal energy [J]."""
        return self.k_B * self.T

    @property
    def tau_e(self) -> float:
        """Electron lifetime [s]."""
        return 1.0 / (self.gamma_R * self.N_A)

    @property
    def D(self) -> float:
        """Diffusion coefficient [m^2/s] via Einstein relation."""
        return self.kT * self.mu / self.e

    @property
    def tau_d_per_intensity(self) -> float:
        """
        Dielectric relaxation time prefactor [s * m^2/W].
        Actual tau_d = tau_d_per_intensity / I0.
        tau_d = eps_s / (e * mu * n0_carriers)
        where n0_carriers = s * I0 * (N_D - N_A) * tau_e
        """
        n0_per_intensity = self.s * (self.N_D - self.N_A) * self.tau_e
        return self.eps_s / (self.e * self.mu * n0_per_intensity)


class OptSimulation:
    def __init__(self, folder_path: str, material: PhotorefractiveMaterial | None = None) -> None:
        self.folder_path = folder_path
        self.material = material if material is not None else PhotorefractiveMaterial()

        # Mesh (set by _build_mesh)
        self.mesh      : Mesh | None = None
        self.Lx        : float | None = None  # domain width  [m]
        self.Ly        : float | None = None  # domain height [m]
        self.nx        : int   | None = None  # elements along x
        self.ny        : int   | None = None  # elements along y
        self.V_app     : float = 0.0          # applied voltage [V]

        # Function spaces and solution (set by _build_function_spaces)
        self.W         : FunctionSpace | None = None  # mixed space W = P1 x P1
        self.w         : Function | None = None       # solution: (n, phi)
        self.v_n       = None                         # test function for n
        self.v_phi     = None                         # test function for phi

        # Boundary conditions (set by _build_boundary_conditions)
        self.bcs       : list = []

        # Intensity field (set by _set_intensity)
        self.I         : Function | None = None   # optical intensity [W/m^2] on FEniCS mesh
        self._I_array  : np.ndarray | None = None # original MEEP intensity array
        self._x_meep   : np.ndarray | None = None # original MEEP x-grid
        self._y_meep   : np.ndarray | None = None # original MEEP y-grid

        # Variational form (set by _build_variational_form)
        self.F         = None    # total residual F = F1 + F2
        self.J_form    = None    # Jacobian dF/dw (auto-differentiated)

        # Results (set by solve_steady_state)
        self.n_sol     : Function | None = None   # converged electron density [m^-3]
        self.phi_sol   : Function | None = None   # converged potential [V]

        # Post-processed fields (set by compute_delta_n)
        self.E_sc      : Function | None = None   # space-charge field vector [V/m]
        self.delta_n   : Function | None = None   # refractive index change [-]

    def _build_mesh(self, Lx: float, Ly: float, nx: int, ny: int) -> None:
        """
        Create a rectangular 2-D mesh for the crystal cross-section.

        The domain is [0, Lx] x [0, Ly] with nx x ny quadrilateral cells
        (each split into 2 triangles by FEniCS).

        Parameters
        ----------
        Lx, Ly : physical size of the crystal face [m]
        nx, ny : number of mesh cells along each axis
        """
        self.Lx = Lx
        self.Ly = Ly
        self.nx = nx
        self.ny = ny
        self.mesh = RectangleMesh(Point(0.0, 0.0), Point(Lx, Ly), nx, ny)

    def _build_function_spaces(self) -> None:
        """
        Build the mixed FEniCS function space W = P1 x P1 on the mesh.

        The two unknowns are:
          - n   : free electron density          [m^-3]  (first component)
          - phi : electrostatic potential        [V]     (second component)

        Both are represented as piecewise-linear (CG degree 1) scalar fields.
        They are coupled in a single mixed space so Newton's method solves
        for both simultaneously.

        Populates
        ---------
        self.W     : the mixed function space
        self.w     : solution Function (holds n and phi)
        self.v_n   : test function for the continuity equation
        self.v_phi : test function for the Poisson equation
        """
        assert self.mesh is not None, "Call _build_mesh before _build_function_spaces."

        P1    = FiniteElement("CG", self.mesh.ufl_cell(), 1)
        self.W = FunctionSpace(self.mesh, MixedElement([P1, P1]))

        self.w = Function(self.W)
        self.v_n, self.v_phi = TestFunctions(self.W)

    def _build_boundary_conditions(self) -> None:
        """
        Build Dirichlet boundary conditions for the electrostatic potential phi.

        Electrodes are on the left (x=0) and right (x=Lx) faces:
            phi(x=0)  = +V_app / 2   (positive electrode)
            phi(x=Lx) = -V_app / 2   (negative electrode)

        Top and bottom faces (y=0, y=Ly) are insulating — no explicit BC needed.
        FEniCS applies zero-flux (dφ/dn = 0) there automatically.

        For n, no Dirichlet BC is set on any face. The natural BC J·n = 0
        (no current leaving the crystal) is enforced automatically.

        Populates
        ---------
        self.bcs : list of DirichletBC objects passed to the nonlinear solver
        """
        assert self.W is not None, "Call _build_function_spaces before _build_boundary_conditions."

        # Sub-space 1 is phi (index 1 in the mixed space)
        W_phi = self.W.sub(1)

        tol = 1e-14   # geometric tolerance for boundary detection

        def left_electrode(x, on_boundary):
            return on_boundary and near(x[0], 0.0, tol)

        def right_electrode(x, on_boundary):
            return on_boundary and near(x[0], self.Lx, tol)

        bc_left  = DirichletBC(W_phi, Constant(+self.V_app / 2.0), left_electrode)
        bc_right = DirichletBC(W_phi, Constant(-self.V_app / 2.0), right_electrode)

        self.bcs = [bc_left, bc_right]

    def _set_intensity(
        self,
        I_array : np.ndarray,
        x_meep  : np.ndarray,
        y_meep  : np.ndarray,
        method  : str = "linear",
    ) -> None:
        """
        Interpolate a MEEP intensity array onto the FEniCS mesh and store as
        a FEniCS Function.

        MEEP and FEniCS use different grids (uniform Yee vs unstructured
        triangular), so we use scipy RegularGridInterpolator to map between
        them without requiring any grid matching.

        Parameters
        ----------
        I_array : np.ndarray, shape (nx_meep, ny_meep)
            Optical intensity [W/m^2] on MEEP's uniform grid.
            Axis 0 corresponds to x_meep, axis 1 to y_meep.
        x_meep : np.ndarray, shape (nx_meep,)
            x-coordinates of MEEP grid points [m]. Must be strictly increasing.
        y_meep : np.ndarray, shape (ny_meep,)
            y-coordinates of MEEP grid points [m]. Must be strictly increasing.
        method : str
            Interpolation method passed to RegularGridInterpolator.
            'linear' (default) is fast and stable.
            'cubic' gives smoother gradients at higher cost.

        Populates
        ---------
        self.I : FEniCS Function on the scalar P1 space
            Intensity values at every mesh node, ready for use in the
            variational form.
        """
        assert self.W is not None, "Call _build_function_spaces before _set_intensity."

        # Build interpolator from MEEP's uniform grid
        interpolator = RegularGridInterpolator(
            (x_meep, y_meep),
            I_array,
            method      = method,
            bounds_error= False,
            fill_value  = 0.0,   # zero intensity outside MEEP domain
        )

        # Get coordinates of every FEniCS mesh node
        # mesh.coordinates() returns shape (n_nodes, 2) array of (x, y) pairs
        node_coords = self.mesh.coordinates()          # shape (N, 2)

        # Evaluate MEEP intensity at every FEniCS node
        I_at_nodes = interpolator(node_coords)         # shape (N,)
        I_at_nodes = np.clip(I_at_nodes, 0.0, None)   # intensity must be non-negative

        # Create a scalar P1 Function and fill with interpolated values.
        # vertex_to_dof_map maps vertex index → DOF index; without this
        # the assignment order would be wrong for non-trivial meshes.
        V_scalar = self.W.sub(0).collapse()
        self.I   = Function(V_scalar)
        v2d = vertex_to_dof_map(V_scalar)
        self.I.vector()[v2d] = I_at_nodes

        # Store the original MEEP grid for the diffusion-limit formula
        self._I_array = I_array
        self._x_meep  = x_meep
        self._y_meep  = y_meep

    def _build_variational_form(self) -> None:
        """
        Build the weak (variational) form of the steady-state Kukhtarev system.

        The two PDEs being solved are:

          (1) Current continuity:  div(J) = 0
                J = e*mu*n*(-grad(phi)) + kT*mu*grad(n)

          (2) Poisson:  -eps_s * laplacian(phi) = e*(N_D+ - N_A - n)
                N_D+ = s*I*N_D / (s*I + gamma_R*n)   [algebraic, steady state]

        Weak forms (after integration by parts, using test functions v_n, v_phi):

          F1 = integral[ J · grad(v_n) ] dx
             = integral[ (e*mu*n*(-grad(phi)) + kT*mu*grad(n)) · grad(v_n) ] dx

          F2 = integral[ eps_s * grad(phi)·grad(v_phi) ] dx
             - integral[ e*(N_D+ - N_A - n) * v_phi ] dx

        The Jacobian dF/dw is computed automatically by UFL symbolic
        differentiation — no manual derivation needed.

        Notes
        -----
        - n must stay positive (it is a physical density). Newton may
          temporarily produce negative trial values during iteration. We guard
          against division-by-zero in N_D+ using a conditional that floors n
          at a small positive value for the algebraic expression only.
        - The floor value n_floor is set to the dark-equilibrium carrier
          density, which is the physically correct minimum.

        Populates
        ---------
        self.F      : UFL Form — total residual
        self.J_form : UFL Form — Jacobian (for Newton solver)
        """
        assert self.I  is not None, "Call _set_intensity before _build_variational_form."
        assert self.w  is not None, "Call _build_function_spaces before _build_variational_form."

        m  = self.material
        e  = Constant(m.e)
        mu = Constant(m.mu)
        kT = Constant(m.kT)
        eps_s   = Constant(m.eps_s)
        gamma_R = Constant(m.gamma_R)
        s       = Constant(m.s)
        N_D     = Constant(m.N_D)
        N_A     = Constant(m.N_A)

        # Split solution into symbolic n and phi
        n, phi = split(self.w)
        v_n, v_phi = self.v_n, self.v_phi

        # --- Algebraic steady-state expression for N_D+ ---
        # N_D+ = s*I*N_D / (s*I + gamma_R*n)
        # Guard: if n <= 0 (can happen during Newton iteration), floor to
        # dark equilibrium density to avoid division by zero.
        n_floor = Constant(m.s * 1.0 * (m.N_D - m.N_A) * m.tau_e)  # ~ n0 at 1 W/m^2
        n_safe  = conditional(gt(n, n_floor), n, n_floor)

        sI      = s * self.I
        N_Dp    = sI * N_D / (sI + gamma_R * n_safe)

        # --- Current density J (drift + diffusion) ---
        J = e * mu * n * (-grad(phi)) + kT * mu * grad(n)

        # --- F1: weak form of div(J) = 0 ---
        # integral[ J · grad(v_n) ] dx = 0
        # (integration by parts: div(J)*v = -J·grad(v) + boundary term,
        #  boundary term = 0 by natural BC J·n_hat = 0)
        F1 = dot(J, grad(v_n)) * dx

        # --- F2: weak form of Poisson equation ---
        # integral[ eps_s * grad(phi)·grad(v_phi) ] dx
        #   - integral[ e*(N_D+ - N_A - n) * v_phi ] dx = 0
        rho = e * (N_Dp - N_A - n)
        F2  = eps_s * dot(grad(phi), grad(v_phi)) * dx - rho * v_phi * dx

        # --- Total residual and Jacobian ---
        self.F      = F1 + F2
        self.J_form = derivative(self.F, self.w)

    def _set_initial_guess(self) -> None:
        """
        Set a physically motivated initial guess for the Newton solver.

        Starting from zero is a poor choice — the continuity equation is
        singular at n=0 (drift term vanishes, diffusion term has no scale).
        Instead we initialise:

          n(x,y)   = n0(x,y)  — spatially varying dark equilibrium density
                                 computed from the local intensity:
                                 n0 = s * I * (N_D - N_A) * tau_e
          phi(x,y) = 0        — no space-charge field initially; only the
                                 applied voltage enters through the BCs.

        This places Newton's starting point close to the physical solution,
        giving fast and robust convergence.
        """
        m = self.material

        # Scalar sub-space for n (component 0 of mixed space)
        V_scalar = self.W.sub(0).collapse()

        # n0(x,y) = s * I(x,y) * (N_D - N_A) * tau_e
        n0_array = (m.s * (m.N_D - m.N_A) * m.tau_e) * self.I.vector()[:]
        n0_array = np.clip(n0_array, m.s * (m.N_D - m.N_A) * m.tau_e * 1.0, None)

        n_init = Function(V_scalar)
        n_init.vector()[:] = n0_array

        # Assign n_init → component 0 of w, leave phi (component 1) at zero
        assign(self.w.sub(0), n_init)

    def solve_steady_state(
        self,
        rel_tol  : float = 1e-8,
        abs_tol  : float = 1e-10,
        max_iter : int   = 50,
    ) -> tuple[Function, Function]:
        """
        Solve the steady-state Kukhtarev system using Newton's method.

        Must be called after:
            _build_mesh → _build_function_spaces → _build_boundary_conditions
            → _set_intensity → _build_variational_form

        Parameters
        ----------
        rel_tol  : relative tolerance on Newton residual (default 1e-8)
        abs_tol  : absolute tolerance on Newton residual (default 1e-10)
        max_iter : maximum Newton iterations before giving up (default 50)

        Returns
        -------
        n_sol   : FEniCS Function — converged free electron density [m^-3]
        phi_sol : FEniCS Function — converged electrostatic potential [V]

        Also stored as self.n_sol and self.phi_sol for later post-processing.
        """
        assert self.F      is not None, "Call _build_variational_form before solve_steady_state."
        assert self.bcs    is not None, "Call _build_boundary_conditions before solve_steady_state."

        # Set physically motivated starting point
        self._set_initial_guess()

        # Assemble problem and configure Newton solver
        problem = NonlinearVariationalProblem(self.F, self.w, self.bcs, self.J_form)
        solver  = NonlinearVariationalSolver(problem)

        prm = solver.parameters
        prm["nonlinear_solver"]                     = "newton"
        prm["newton_solver"]["relative_tolerance"]  = rel_tol
        prm["newton_solver"]["absolute_tolerance"]  = abs_tol
        prm["newton_solver"]["maximum_iterations"]  = max_iter
        prm["newton_solver"]["linear_solver"]       = "mumps"   # direct sparse solver
        prm["newton_solver"]["error_on_nonconvergence"] = True

        solver.solve()

        # Extract and store individual solution components
        n_sol, phi_sol = self.w.split(deepcopy=True)
        self.n_sol   = n_sol
        self.phi_sol = phi_sol

        return self.n_sol, self.phi_sol

    def compute_delta_n(
        self,
        x_out : np.ndarray,
        y_out : np.ndarray,
        method: str = "linear",
    ) -> np.ndarray:
        """
        Compute the refractive index change Δn from the solved potential φ,
        and return it interpolated onto a regular output grid.

        Steps
        -----
        1. E_sc = -grad(phi)          [V/m]  (space-charge field, 2D vector)
        2. E_sc_x = x-component of E_sc along the electro-optic axis
        3. Δn = -½ n0³ r_eff E_sc_x  [-]    (Pockels effect)
        4. Interpolate Δn from FEniCS mesh onto the requested regular grid
           (x_out, y_out) — so MEEP can consume it directly.

        Notes
        -----
        - Only the x-component of E_sc is used here, assuming the applied
          field and dominant space-charge field are along x (the electrode
          axis). For a different crystal orientation, change the component
          or project onto the appropriate electro-optic axis.
        - The output grid (x_out, y_out) is typically MEEP's uniform grid,
          completing the interpolation round-trip started in _set_intensity.

        Parameters
        ----------
        x_out : np.ndarray, shape (nx_out,)
            x-coordinates of the output grid [m].
        y_out : np.ndarray, shape (ny_out,)
            y-coordinates of the output grid [m].
        method : str
            Scipy interpolation method ('linear' or 'nearest').

        Returns
        -------
        delta_n_grid : np.ndarray, shape (nx_out, ny_out)
            Refractive index change on the regular output grid.
            Also stored as self.delta_n (FEniCS Function) and accessible
            on the FEniCS mesh via that attribute.
        """
        assert self.phi_sol is not None, "Call solve_steady_state before compute_delta_n."

        m = self.material

        # --- Step 1: E_sc = -grad(phi), projected onto vector P1 space ---
        V_vec    = VectorFunctionSpace(self.mesh, "CG", 1)
        self.E_sc = project(-grad(self.phi_sol), V_vec)

        # --- Step 2 & 3: Δn = -½ n0³ r_eff E_sc_x ---
        # Project the scalar Pockels expression onto the scalar P1 space
        V_scalar     = self.W.sub(0).collapse()
        E_sc_x       = self.E_sc.sub(0)   # x-component only
        self.delta_n = project(
            Constant(-0.5 * m.n0**3 * m.r_eff) * E_sc_x,
            V_scalar,
        )

        # --- Step 4: interpolate Δn from FEniCS nodes onto regular output grid ---
        # dof_to_vertex_map maps DOF index → vertex index, so we can align
        # DOF values with the vertex coordinates from mesh.coordinates().
        V_scalar_out  = self.W.sub(0).collapse()
        d2v           = dof_to_vertex_map(V_scalar_out)
        delta_n_nodes = self.delta_n.vector()[:]         # shape (N,) in DOF order
        node_coords   = self.mesh.coordinates()[d2v]    # shape (N, 2) reordered to DOF order

        # Build a scattered interpolator from FEniCS nodes → regular grid
        scattered_interp = LinearNDInterpolator(node_coords, delta_n_nodes, fill_value=0.0)

        # Evaluate on the regular output grid
        xx, yy = np.meshgrid(x_out, y_out, indexing="ij")        # (nx_out, ny_out)
        query_pts      = np.column_stack([xx.ravel(), yy.ravel()])
        delta_n_grid   = scattered_interp(query_pts).reshape(xx.shape)

        return delta_n_grid

    def compute_delta_n_diffusion(
        self,
        x_out: np.ndarray,
        y_out: np.ndarray,
    ) -> np.ndarray:
        """
        Compute Δn using the exact diffusion-limit formula (no PDE solve needed).

        In the pure diffusion regime (V_app = 0), setting J = 0 gives:

            E_sc = -(kT/e) · ∇(ln n)

        And since n ∝ I in steady state (quasi-neutral limit, L_Debye << Λ):

            E_sc = -(kT/e) · ∇(ln I)

        This is exact when the Debye length is much smaller than the grating
        period (for BSO: L_Debye ≈ 89 nm vs Λ ≈ 200 µm, ratio 4.5×10⁻⁴).
        It completely avoids the ill-conditioned coupled PDE and gives the
        correct answer to better than 0.1% for typical BSO parameters.

        The Pockels effect then gives:

            Δn = -½ n₀³ r_eff E_sc_x

        Uses numpy gradient on the original MEEP intensity grid — no UFL
        symbolic differentiation, no ill-conditioning.

        Must be called after _build_mesh → _build_function_spaces → _set_intensity.
        Does NOT require solve_steady_state.

        Parameters
        ----------
        x_out : np.ndarray, shape (nx_out,)
        y_out : np.ndarray, shape (ny_out,)

        Returns
        -------
        delta_n_grid : np.ndarray, shape (nx_out, ny_out)
        """
        assert self._I_array is not None, "Call _set_intensity before compute_delta_n_diffusion."

        mat = self.material
        kT_over_e = mat.kT / mat.e

        I  = self._I_array       # shape (nx_meep, ny_meep)
        xm = self._x_meep        # 1-D, strictly increasing
        ym = self._y_meep        # 1-D, strictly increasing

        # Guard against I = 0 to avoid ln(0) and divide-by-zero
        I_safe = np.maximum(I, I.mean() * 1e-6)

        # ∇(ln I) = ∇I / I  via numpy central differences on the regular grid
        dx = xm[1] - xm[0]
        dy = ym[1] - ym[0]
        dIdx = np.gradient(I_safe, dx, axis=0)   # ∂I/∂x, shape (nx, ny)
        dIdy = np.gradient(I_safe, dy, axis=1)   # ∂I/∂y, shape (nx, ny)

        dlnI_dx = dIdx / I_safe   # ∂(ln I)/∂x
        dlnI_dy = dIdy / I_safe   # ∂(ln I)/∂y  (needed if E_sc_y matters)

        # E_sc_x = -(kT/e) · ∂(ln I)/∂x
        E_sc_x = -kT_over_e * dlnI_dx   # shape (nx_meep, ny_meep)

        # Δn = -½ n₀³ r_eff E_sc_x  (Pockels effect, x-axis electrode geometry)
        delta_n_array = -0.5 * mat.n0**3 * mat.r_eff * E_sc_x

        # Interpolate from MEEP grid to the requested output grid
        interp = RegularGridInterpolator(
            (xm, ym), delta_n_array,
            method="linear", bounds_error=False, fill_value=0.0,
        )
        xx, yy    = np.meshgrid(x_out, y_out, indexing="ij")
        query_pts = np.column_stack([xx.ravel(), yy.ravel()])
        delta_n_grid = interp(query_pts).reshape(xx.shape)

        return delta_n_grid

    def _get_simulation_args(self) -> None:
        """
        Load simulation parameters from designs/<folder_path>/simulation_data.json.

        Reads the 'photoelectric' block and populates:
          - self.material  : PhotorefractiveMaterial (all physical constants)
          - self.Lx, Ly    : crystal domain size [m]
          - self.nx, ny    : mesh resolution
          - self.V_app     : applied voltage across crystal [V]

        Any key absent from the JSON falls back to the PhotorefractiveMaterial default.
        """
        json_path = os.path.join(self.folder_path, "simulation_data.json")
        with open(json_path, "r") as f:
            data = json.load(f)

        p = data.get("photoelectric", {})

        # Material parameters — use JSON value if present, else dataclass default
        defaults = PhotorefractiveMaterial()
        self.material = PhotorefractiveMaterial(
            mu      = p.get("mu",      defaults.mu),
            gamma_R = p.get("gamma_R", defaults.gamma_R),
            N_D     = p.get("N_D",     defaults.N_D),
            N_A     = p.get("N_A",     defaults.N_A),
            eps_r   = p.get("eps_r",   defaults.eps_r),
            s       = p.get("s",       defaults.s),
            n0      = p.get("n0",      defaults.n0),
            r_eff   = p.get("r_eff",   defaults.r_eff),
            T       = p.get("T",       defaults.T),
        )

        # Geometry
        self.Lx    = p.get("Lx", 1e-3)
        self.Ly    = p.get("Ly", 1e-3)
        self.nx    = int(p.get("nx", 64))
        self.ny    = int(p.get("ny", 64))

        # Applied voltage
        self.V_app = p.get("V_app", 0.0)

    def _set_design(self):
        pass
