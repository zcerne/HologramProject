import json
import os
import numpy as np
from dataclasses import dataclass, field

# FEniCS is a finite-element PDE solver library.
# We import specific building blocks:
#   - RectangleMesh, Point: create a rectangular 2D mesh
#   - FiniteElement, MixedElement, FunctionSpace: define what kind of math functions live on the mesh
#   - Function, TestFunctions, split: represent the unknowns (n, phi) and test functions for the weak form
#   - DirichletBC, Constant, near: apply fixed-value boundary conditions
#   - grad, dot, dx, derivative: symbolic calculus operations on the mesh (UFL language)
#   - NonlinearVariationalProblem/Solver: Newton solver for the coupled PDE system
#   - assign, interpolate, project: move data between function spaces
#   - VectorFunctionSpace: function space for vector fields (e.g. E_sc has x and y components)
#   - vertex_to_dof_map, dof_to_vertex_map: maps between mesh node indices and solver DOF indices
#     (DOF = degree of freedom; FEniCS internally reorders nodes, so this map is needed to correctly
#      assign numpy arrays to FEniCS functions)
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

# RegularGridInterpolator: interpolates values from a regular numpy grid (MEEP output)
#   to arbitrary query points (FEniCS mesh nodes) — needed because the two grids differ
# LinearNDInterpolator: interpolates from scattered points (FEniCS mesh) to a regular grid (MEEP)
#   used in the reverse direction when exporting delta_n back to MEEP
from scipy.interpolate import RegularGridInterpolator, LinearNDInterpolator

# UFL (Unified Form Language) extras not directly re-exported by fenics:
#   conditional: symbolic if/else expression (used to floor n > 0 inside the PDE)
#   gt: symbolic "greater than" comparison
#   ufl_ln: symbolic natural log (used conceptually; we use numpy log in the diffusion formula)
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
    # field(init=False) means these are NOT constructor arguments — they are
    # set automatically in __post_init__ and cannot be overridden by the user
    eps_0   : float = field(init=False, repr=False, default=8.854e-12)
    e       : float = field(init=False, repr=False, default=1.602e-19)
    k_B     : float = field(init=False, repr=False, default=1.381e-23)

    def __post_init__(self):
        # Use object.__setattr__ because @dataclass with field(init=False) needs
        # this pattern to set attributes after the auto-generated __init__ runs.
        # Normal self.x = y would also work here, but this is the canonical way
        # to set "frozen-like" fields in a mutable dataclass.
        object.__setattr__(self, 'eps_0', 8.854e-12)
        object.__setattr__(self, 'e',     1.602e-19)
        object.__setattr__(self, 'k_B',   1.381e-23)

    @property
    def eps_s(self) -> float:
        """Absolute static permittivity [F/m]. eps_s = eps_r * eps_0."""
        return self.eps_r * self.eps_0

    @property
    def kT(self) -> float:
        """Thermal energy [J]. kT = k_B * T ~ 0.026 eV at 300 K."""
        return self.k_B * self.T

    @property
    def tau_e(self) -> float:
        """
        Electron lifetime [s].
        tau_e = 1 / (gamma_R * N_A)
        Electrons recombine with ionised acceptors at rate gamma_R * N_A.
        """
        return 1.0 / (self.gamma_R * self.N_A)

    @property
    def D(self) -> float:
        """
        Diffusion coefficient [m^2/s] via Einstein relation.
        D = mu * kT / e
        Relates how fast electrons spread out due to thermal energy.
        """
        return self.kT * self.mu / self.e

    @property
    def tau_d_per_intensity(self) -> float:
        """
        Dielectric relaxation time prefactor [s * m^2/W].
        Actual tau_d = tau_d_per_intensity / I0.

        tau_d is how long the crystal takes to build up (or erase) a grating.
        It depends on the photoconductivity, which is proportional to intensity.
        Higher intensity -> faster grating formation.

        Derivation:
          tau_d = eps_s / (e * mu * n0_carriers)
          n0_carriers = s * I0 * (N_D - N_A) * tau_e   [steady-state free electrons]
        """
        n0_per_intensity = self.s * (self.N_D - self.N_A) * self.tau_e
        return self.eps_s / (self.e * self.mu * n0_per_intensity)


class OptSimulation:
    def __init__(self, folder_path: str, material: PhotorefractiveMaterial | None = None) -> None:
        self.folder_path = folder_path

        # Use provided material or fall back to BSO defaults
        self.material = material if material is not None else PhotorefractiveMaterial()

        # Mesh attributes — set by _build_mesh()
        self.mesh      : Mesh | None = None
        self.Lx        : float | None = None  # domain width  [m]
        self.Ly        : float | None = None  # domain height [m]
        self.nx        : int   | None = None  # number of mesh cells along x
        self.ny        : int   | None = None  # number of mesh cells along y
        self.V_app     : float = 0.0          # applied voltage across crystal [V]

        # FEniCS function spaces and solution — set by _build_function_spaces()
        # W is a "mixed" space holding two coupled scalar fields (n and phi) simultaneously.
        # Solving them in a single mixed space lets Newton's method update both at once.
        self.W         : FunctionSpace | None = None  # mixed space W = P1 x P1
        self.w         : Function | None = None       # solution vector: (n, phi)
        self.v_n       = None                         # test function for the continuity equation
        self.v_phi     = None                         # test function for Poisson equation

        # Boundary conditions list — set by _build_boundary_conditions()
        self.bcs       : list = []

        # Intensity field — set by _set_intensity()
        # I is the optical intensity [W/m^2] interpolated onto FEniCS mesh nodes
        self.I         : Function | None = None
        self._I_array  : np.ndarray | None = None  # raw MEEP intensity (kept for diffusion formula)
        self._x_meep   : np.ndarray | None = None  # MEEP x grid coordinates
        self._y_meep   : np.ndarray | None = None  # MEEP y grid coordinates

        # Variational forms — set by _build_variational_form()
        # F is the residual of the PDE system (we want F = 0, Newton finds it)
        # J_form is the derivative of F w.r.t. the unknowns (needed by Newton's method)
        self.F         = None
        self.J_form    = None

        # Solved fields — set by solve_steady_state()
        self.n_sol     : Function | None = None   # converged free electron density [m^-3]
        self.phi_sol   : Function | None = None   # converged electrostatic potential [V]

        # Post-processed physical fields — set by compute_delta_n()
        self.E_sc      : Function | None = None   # space-charge electric field vector [V/m]
        self.delta_n   : Function | None = None   # refractive index change [-] (what MEEP needs)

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
        # RectangleMesh(corner1, corner2, nx, ny) creates a uniform triangular mesh.
        # Point(0,0) and Point(Lx,Ly) define the two opposite corners of the rectangle.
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

        # "CG" = Continuous Galerkin (standard piecewise-polynomial space)
        # degree 1 = piecewise linear — simplest and most robust choice
        P1    = FiniteElement("CG", self.mesh.ufl_cell(), 1)

        # MixedElement bundles two P1 spaces into one joint space W.
        # This lets FEniCS assemble a single block matrix for both unknowns.
        self.W = FunctionSpace(self.mesh, MixedElement([P1, P1]))

        # w is the combined solution vector; it will hold [n values, phi values]
        self.w = Function(self.W)

        # TestFunctions are the "v" in the weak form integral[ F(u)*v ] dx = 0.
        # They are symbolic — FEniCS uses them to assemble the stiffness matrix.
        self.v_n, self.v_phi = TestFunctions(self.W)

    def _build_boundary_conditions(self) -> None:
        """
        Build Dirichlet boundary conditions for the electrostatic potential phi.

        Electrodes are on the left (x=0) and right (x=Lx) faces:
            phi(x=0)  = +V_app / 2   (positive electrode)
            phi(x=Lx) = -V_app / 2   (negative electrode)

        Top and bottom faces (y=0, y=Ly) are insulating — no explicit BC needed.
        FEniCS applies zero-flux (dphi/dn = 0) there automatically.

        For n, no Dirichlet BC is set on any face. The natural BC J*n = 0
        (no current leaving the crystal) is enforced automatically.

        Populates
        ---------
        self.bcs : list of DirichletBC objects passed to the nonlinear solver
        """
        assert self.W is not None, "Call _build_function_spaces before _build_boundary_conditions."

        # Sub-space 1 is phi (index 1 in the mixed space; index 0 is n)
        W_phi = self.W.sub(1)

        # Geometric tolerance for boundary detection.
        # FEniCS checks if a point is "on the boundary" by comparing coordinates;
        # a strict == 0.0 would miss floating-point boundary nodes.
        tol = 1e-14

        # These functions return True for mesh nodes on each electrode.
        # on_boundary is a FEniCS flag that is True only for boundary nodes —
        # prevents accidentally matching interior nodes with the same x coordinate.
        def left_electrode(x, on_boundary):
            return on_boundary and near(x[0], 0.0, tol)

        def right_electrode(x, on_boundary):
            return on_boundary and near(x[0], self.Lx, tol)

        # DirichletBC(space, value, marker_function) pins phi to a constant on each electrode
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

        # Build an interpolator from MEEP's regular grid.
        # bounds_error=False + fill_value=0.0 means: if a FEniCS node falls
        # outside the MEEP domain, set intensity to 0 (no illumination there).
        interpolator = RegularGridInterpolator(
            (x_meep, y_meep),
            I_array,
            method      = method,
            bounds_error= False,
            fill_value  = 0.0,
        )

        # Get (x, y) coordinates of every FEniCS mesh node.
        # mesh.coordinates() returns shape (N_nodes, 2).
        node_coords = self.mesh.coordinates()          # shape (N, 2)

        # Evaluate MEEP intensity at each FEniCS node location
        I_at_nodes = interpolator(node_coords)         # shape (N,)

        # Physical intensity can never be negative; clip to remove floating-point noise
        I_at_nodes = np.clip(I_at_nodes, 0.0, None)

        # Create a scalar P1 FEniCS Function and assign the interpolated values.
        # We must use vertex_to_dof_map to correctly map vertex index -> DOF index,
        # because FEniCS internally reorders DOFs and a simple vector[:] = array
        # assignment would silently put values in the wrong places.
        V_scalar = self.W.sub(0).collapse()   # extract scalar sub-space (same as n's space)
        self.I   = Function(V_scalar)
        v2d = vertex_to_dof_map(V_scalar)     # v2d[i] = DOF index for vertex i
        self.I.vector()[v2d] = I_at_nodes     # assign: vertex i gets value I_at_nodes[i]

        # Keep the original MEEP grid so compute_delta_n_diffusion can use it later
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

          F1 = integral[ J * grad(v_n) ] dx
             = integral[ (e*mu*n*(-grad(phi)) + kT*mu*grad(n)) * grad(v_n) ] dx

          F2 = integral[ eps_s * grad(phi)*grad(v_phi) ] dx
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

        # Wrap material constants as FEniCS Constant objects.
        # This is required because the variational form is symbolic (UFL);
        # plain Python floats cannot participate in UFL expressions.
        e  = Constant(m.e)
        mu = Constant(m.mu)
        kT = Constant(m.kT)
        eps_s   = Constant(m.eps_s)
        gamma_R = Constant(m.gamma_R)
        s       = Constant(m.s)
        N_D     = Constant(m.N_D)
        N_A     = Constant(m.N_A)

        # Split the mixed solution function into symbolic n and phi.
        # These are UFL symbols, not numpy arrays — operations on them
        # build a symbolic expression tree that FEniCS later compiles.
        n, phi = split(self.w)
        v_n, v_phi = self.v_n, self.v_phi

        # --- Algebraic steady-state expression for ionised donor density N_D+ ---
        # From the rate equation dN_D+/dt = 0:
        #   N_D+ = s*I*N_D / (s*I + gamma_R*n)
        # Guard: floor n at the dark equilibrium value to prevent division by zero
        # during Newton iterations (n can temporarily go negative as the solver converges)
        n_floor = Constant(m.s * 1.0 * (m.N_D - m.N_A) * m.tau_e)  # ~ n0 at 1 W/m^2
        n_safe  = conditional(gt(n, n_floor), n, n_floor)  # symbolic max(n, n_floor)

        sI      = s * self.I
        N_Dp    = sI * N_D / (sI + gamma_R * n_safe)  # ionised donor density

        # --- Current density J = drift + diffusion ---
        # Drift: electrons move against the electric field (-grad(phi)), weighted by mobility
        # Diffusion: electrons spread from high to low concentration, weighted by kT*mu
        J = e * mu * n * (-grad(phi)) + kT * mu * grad(n)

        # --- F1: weak form of current continuity div(J) = 0 ---
        # Integration by parts: integral[ div(J)*v ] dx = -integral[ J*grad(v) ] dx + boundary term
        # Natural BC (J*n_hat = 0 on all faces, no current leaves) kills the boundary term,
        # leaving just integral[ J*grad(v_n) ] dx = 0
        F1 = dot(J, grad(v_n)) * dx

        # --- F2: weak form of Poisson equation -eps_s*laplacian(phi) = rho ---
        # rho = charge density = e*(N_D+ - N_A - n)  [ionised donors - acceptors - free electrons]
        # Integration by parts: integral[ eps_s*grad(phi)*grad(v) ] dx - integral[ rho*v ] dx = 0
        rho = e * (N_Dp - N_A - n)
        F2  = eps_s * dot(grad(phi), grad(v_phi)) * dx - rho * v_phi * dx

        # Total residual: Newton solver drives F -> 0 by updating w
        self.F      = F1 + F2

        # Jacobian: UFL symbolic derivative of F with respect to the solution w.
        # FEniCS uses this to assemble the Newton update matrix at each iteration.
        # derivative() does the symbolic differentiation automatically — no manual work.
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

        # Extract the scalar sub-space for n (component 0 of the mixed space)
        V_scalar = self.W.sub(0).collapse()

        # Compute equilibrium electron density from the already-interpolated intensity.
        # self.I.vector()[:] gives a numpy array of I values in FEniCS DOF order.
        # Multiplying by the constant prefactor gives n0 at every DOF.
        n0_array = (m.s * (m.N_D - m.N_A) * m.tau_e) * self.I.vector()[:]

        # Floor n0 at the value corresponding to I=1 W/m^2 (dark + minimal illumination).
        # This avoids starting exactly at n=0 which would make the PDE singular.
        n0_array = np.clip(n0_array, m.s * (m.N_D - m.N_A) * m.tau_e * 1.0, None)

        # Create a FEniCS Function and fill with the equilibrium values
        n_init = Function(V_scalar)
        n_init.vector()[:] = n0_array

        # Assign n_init into component 0 of the mixed solution vector w.
        # Component 1 (phi) stays at zero (its default initialisation).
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
            _build_mesh -> _build_function_spaces -> _build_boundary_conditions
            -> _set_intensity -> _build_variational_form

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

        # Start Newton from a physically motivated initial guess (not zero)
        self._set_initial_guess()

        # Bundle the variational problem: residual F, solution w, BCs, Jacobian J
        problem = NonlinearVariationalProblem(self.F, self.w, self.bcs, self.J_form)
        solver  = NonlinearVariationalSolver(problem)

        # Configure Newton solver parameters
        prm = solver.parameters
        prm["nonlinear_solver"]                     = "newton"
        prm["newton_solver"]["relative_tolerance"]  = rel_tol
        prm["newton_solver"]["absolute_tolerance"]  = abs_tol
        prm["newton_solver"]["maximum_iterations"]  = max_iter
        # "mumps" is a direct (LU factorisation) sparse linear solver — robust and fast
        # for the mesh sizes we use here (~few thousand DOFs)
        prm["newton_solver"]["linear_solver"]       = "mumps"
        # Raise an exception if Newton fails to converge, rather than silently returning garbage
        prm["newton_solver"]["error_on_nonconvergence"] = True

        solver.solve()

        # split(deepcopy=True) returns independent Function objects for n and phi.
        # Without deepcopy=True they would share memory with w and become stale
        # after any further modifications to w.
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
        Compute the refractive index change Dn from the solved potential phi,
        and return it interpolated onto a regular output grid.

        Steps
        -----
        1. E_sc = -grad(phi)          [V/m]  (space-charge field, 2D vector)
        2. E_sc_x = x-component of E_sc along the electro-optic axis
        3. Dn = -0.5 * n0^3 * r_eff * E_sc_x  [-]    (Pockels effect)
        4. Interpolate Dn from FEniCS mesh onto the requested regular grid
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

        # Step 1: E_sc = -grad(phi), projected onto a vector CG1 space.
        # project() is FEniCS's least-squares projection — it converts a UFL expression
        # (which is symbolic) into a concrete Function with DOF values on the mesh.
        V_vec    = VectorFunctionSpace(self.mesh, "CG", 1)
        self.E_sc = project(-grad(self.phi_sol), V_vec)

        # Steps 2 & 3: Dn = -0.5 * n0^3 * r_eff * E_sc_x  (Pockels / linear electro-optic effect)
        # This formula: the refractive index change is proportional to the electric field
        # component along the electro-optic axis (x here).
        # Constant(-0.5 * n0^3 * r_eff) is a UFL scalar; E_sc_x is the x-component sub-function.
        V_scalar     = self.W.sub(0).collapse()
        E_sc_x       = self.E_sc.sub(0)   # extract x-component of the vector field
        self.delta_n = project(
            Constant(-0.5 * m.n0**3 * m.r_eff) * E_sc_x,
            V_scalar,
        )

        # Step 4: Interpolate Dn from FEniCS mesh nodes back to a regular numpy grid.
        # We need dof_to_vertex_map to reverse the DOF reordering done by FEniCS.
        # Without it, the coordinates and values would be misaligned.
        V_scalar_out  = self.W.sub(0).collapse()
        d2v           = dof_to_vertex_map(V_scalar_out)   # d2v[dof] = vertex index
        delta_n_nodes = self.delta_n.vector()[:]           # values in DOF order
        node_coords   = self.mesh.coordinates()[d2v]       # coordinates reordered to match DOF order

        # LinearNDInterpolator handles scattered (unstructured) input points.
        # fill_value=0.0 means: if the output grid extends outside the FEniCS mesh, return 0.
        scattered_interp = LinearNDInterpolator(node_coords, delta_n_nodes, fill_value=0.0)

        # Build the 2D output grid and query the interpolator at every point.
        # indexing="ij" means xx[i,j] = x_out[i], yy[i,j] = y_out[j] (matrix convention).
        xx, yy = np.meshgrid(x_out, y_out, indexing="ij")        # (nx_out, ny_out)
        query_pts      = np.column_stack([xx.ravel(), yy.ravel()])  # flatten to list of (x,y) pairs
        delta_n_grid   = scattered_interp(query_pts).reshape(xx.shape)

        return delta_n_grid

    def compute_delta_n_diffusion(
        self,
        x_out: np.ndarray,
        y_out: np.ndarray,
    ) -> np.ndarray:
        """
        Compute Dn using the exact diffusion-limit formula (no PDE solve needed).

        In the pure diffusion regime (V_app = 0), setting J = 0 gives:

            E_sc = -(kT/e) * grad(ln n)

        And since n proportional to I in steady state (quasi-neutral limit, L_Debye << Lambda):

            E_sc = -(kT/e) * grad(ln I)

        This is exact when the Debye length is much smaller than the grating
        period (for BSO: L_Debye ~89 nm vs Lambda ~200 um, ratio 4.5e-4).
        It completely avoids the ill-conditioned coupled PDE and gives the
        correct answer to better than 0.1% for typical BSO parameters.

        The Pockels effect then gives:

            Dn = -0.5 * n0^3 * r_eff * E_sc_x

        Uses numpy gradient on the original MEEP intensity grid — no UFL
        symbolic differentiation, no ill-conditioning.

        Must be called after _build_mesh -> _build_function_spaces -> _set_intensity.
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
        kT_over_e = mat.kT / mat.e   # thermal voltage [V]; ~0.026 V at 300 K

        I  = self._I_array       # intensity on MEEP grid, shape (nx_meep, ny_meep)
        xm = self._x_meep        # 1D x coordinates [m]
        ym = self._y_meep        # 1D y coordinates [m]

        # Guard: avoid log(0) and division by zero where intensity is zero or very small.
        # Floor at 1 millionth of the mean intensity — physically means "dark region"
        I_safe = np.maximum(I, I.mean() * 1e-6)

        # Compute grad(ln I) = grad(I) / I using central differences on the regular grid.
        # np.gradient automatically handles edge points with one-sided differences.
        dx = xm[1] - xm[0]   # grid spacing in x [m]
        dy = ym[1] - ym[0]   # grid spacing in y [m]
        dIdx = np.gradient(I_safe, dx, axis=0)   # dI/dx, shape (nx, ny)
        dIdy = np.gradient(I_safe, dy, axis=1)   # dI/dy, shape (nx, ny)

        dlnI_dx = dIdx / I_safe   # d(ln I)/dx = (1/I) * dI/dx
        dlnI_dy = dIdy / I_safe   # d(ln I)/dy (kept for completeness; not used in Dn here)

        # E_sc_x = -(kT/e) * d(ln I)/dx
        # The minus sign comes from the diffusion current condition: J = 0 => E = -(kT/e)*grad(ln n)
        E_sc_x = -kT_over_e * dlnI_dx   # shape (nx_meep, ny_meep)

        # Pockels effect: Dn = -0.5 * n0^3 * r_eff * E_sc_x
        # The space-charge field modulates the refractive index via the linear electro-optic effect.
        delta_n_array = -0.5 * mat.n0**3 * mat.r_eff * E_sc_x

        # Interpolate Dn from the MEEP grid to the requested output grid.
        # This is a regular-to-regular grid interpolation (both are uniform).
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

        # Extract the 'photoelectric' section; default to empty dict if absent
        p = data.get("photoelectric", {})

        # Build a default material to use as fallback values for missing JSON keys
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

        # Crystal geometry
        self.Lx    = p.get("Lx", 1e-3)   # default 1 mm
        self.Ly    = p.get("Ly", 1e-3)   # default 1 mm
        self.nx    = int(p.get("nx", 64))
        self.ny    = int(p.get("ny", 64))

        # Applied voltage (0 = pure diffusion regime, no external field)
        self.V_app = p.get("V_app", 0.0)

    def _set_design(self):
        pass
