from jax import custom_batching
import meep as mp
import meep.adjoint as mpa
from meep import Animate2D
import numpy as np
from autograd import numpy as npa
from autograd import tensor_jacobian_product
# import nlopt
from matplotlib import pyplot as plt
from matplotlib.patches import Circle
import os
import json
import pickle
import lc_geometry as lcg
from scipy.interpolate import RectBivariateSpline

class MeepSimulation:

    
    def __init__(self, args) -> None:
        
        self.folder_path = args.folder_path
        self.results_path = None
        self.snapshots_path = None
        self.name = args.custom_name + "_" if args.custom_name else ""
        self.sim_id = 0  # Counter for multiple simulation runs
        self.sim_dim_override = args.sim_dim  # CLI override for sim_dim (None = read from JSON)
        self.dimentions = 2  # MEEP dimensionality (2 or 3); set properly in _set_cell after JSON is loaded
        
        # Design parameters - will be loaded from file or set to defaults
        self.is_lc = False
        self.design_weights: np.ndarray | None = None
        self.design_weights_theta: np.ndarray | None = None
        self.design_weights_phi: np.ndarray | None = None
        self.sizes: dict[str, float] = {"guide": 1.0, "pml": 1.0, "design": 1.0}
        self.validation_data = None
        self.resolution = None
        self.layer_functions_phi_theta = None
        
        # MEEP simulation components - initialized in setup methods
        self.cell = None
        self.pmls = None
        self.simulation_frequencies = None
        self.optimization_frequencies = None
        self.source = None
        self.materials = None
        self.geometry = None
        
        # Results collection
        self.sensors = {}  # Flux monitors for measuring light
        self.simulation = None  # MEEP simulation object
        self.flux_data = {}  # Raw simulation data
        self.fluxes = {}  # Processed results
        self.snapshots = {"x":[], "y":[], "z":[]}
        self.field_average: dict[str, np.ndarray | None] = {"x":None, "y":None, "z":None}
        self._snapshot_count = 0  # tracks number of snapshots for running average
        self._ema_window = 20  # equivalent EMA window size (~last N snapshots weighted); hardcoded
        self._ema_alpha = 2.0 / (self._ema_window + 1)  # smoothing factor ≈ 0.095
        self.detection_data = {"x":[], "y":[], "z":[], "times":[]}

        self.noise_width = args.noise_width
        self.noise_angle = args.noise_angle
        self.random_seed = args.noise_seed
        
        # Source phase for incoherent simulations
        self.source_phase = getattr(args, "source_phase", 0.0)

        # Optional runtime overrides (keep JSON configs stable).
        self.resolution_override = getattr(args, "resolution", None)

        # Toggle MEEP subpixel smoothing / averaging.
        # Historically this project ran with eps_averaging=False.
        self.eps_averaging_override = getattr(args, "eps_averaging", None)

        # Optional filename suffix for saved results.
        self.custom_suffix: str = getattr(args, "custom_suffix", "") or ""

        # If noise is enabled, also save spectra into simulations/noise/.
        # (The noised design itself is already cached there.)
        self.save_spectra_to_noise_folder: bool = bool(
            getattr(args, "noise_width", 0) and getattr(args, "noise_width", 0) > 0
        ) or bool(getattr(args, "noise_angle", 0) and getattr(args, "noise_angle", 0) > 0)

        # Stop condition choice: historically we stopped based on Ey only.
        self.stop_both_pols: bool = bool(getattr(args, "stop_both_pols", False))

        # Optional reference data for reflection subtraction (incident-field baseline)
        # Set this from an "empty" run (no design region) to get correct reflection.
        self.refl_reference_flux_data = None

        self.save_data = {}

    def _set_validation_data(self):
        
        validation_data_path = os.path.join(self.folder_path, "simulation_data.json")
        with open(validation_data_path, "r") as f:
            self.validation_data = json.load(f)
        
        # Load optimization data to get wavelength info if not in simulation_data
        opt_data_path = os.path.join(self.folder_path, "optimization_data.json")
        if os.path.exists(opt_data_path):
            with open(opt_data_path, "r") as f:
                opt_data = json.load(f)
            
            # Copy optimization wavelength fields if missing from simulation_data
            for key in ["opt_lam_n", "spike_wavelengths", "spike_wavelenghts", "extra_lam", "n_spikes"]:
                if key not in self.validation_data and key in opt_data:
                    self.validation_data[key] = opt_data[key]
    
    def _set_cell(self):
        
        assert self.validation_data is not None
        # Always allocate space for the design region if we have design weights.
        # This keeps the cell size and monitor positions identical between the
        # reference (empty) run and the design run, which is required for Meep's
        # `load_minus_flux_data` reflection subtraction to work correctly.
        design_length = np.sum(self.design_weights[:, 0]) if self.design_weights is not None else 0.0
        waveguide_length = self.validation_data["guide_lenght"]
        pml_width = self.validation_data["pml_width"]
        self.sizes.update({"pml":pml_width, "guide":waveguide_length, "design":design_length})
        Sx = design_length + 2*waveguide_length + 2*pml_width
        design_width = self.validation_data["design_width"]
        guide_width = self.validation_data["guide_width"]

        # sim_dim controls both geometry and MEEP dimensionality:
        #   1 → MEEP 2D, Sy = 4/resolution (minimal transverse), periodic forced
        #   2 → MEEP 2D, Sy from JSON, periodic from JSON
        #   3 → MEEP 3D, Sy from JSON, periodic from JSON
        sim_dim = int(self.sim_dim_override if self.sim_dim_override is not None
                      else self.validation_data.get("sim_dim", 2))
        self.validation_data["sim_dim"] = sim_dim  # store resolved value for downstream use
        self.dimentions = 3 if sim_dim == 3 else 2  # MEEP 2D/3D flag

        if sim_dim == 1:
            assert self.resolution is not None, "_set_simulation_resolution() must run before _set_cell()"
            Sy = 4.0 / self.resolution
            self.validation_data["Sy"] = Sy
            self.validation_data["periodic"] = True
        else:
            Sy = self.validation_data["Sy"] if self.validation_data["periodic"] else 2*pml_width + max([design_width, guide_width])

        Sz = Sy if self.dimentions == 3 else 0  # No Z dimension in 2D
        self.cell = mp.Vector3(Sx, Sy, Sz)
        # print(self.cell)

    def _set_simulation_resolution(self):
        
        assert self.validation_data is not None

        if self.resolution_override is not None:
            self.resolution = int(self.resolution_override)
            return

        self.resolution = self.validation_data["resolution"]

    def _set_design_weights(self, custom_weights: np.ndarray | None = None):
        assert self.validation_data is not None
        if custom_weights is not None:
            self.design_weights = np.array(custom_weights, dtype=np.float64, copy=True)
            return

        design_file_path = os.path.join(self.folder_path, "design_data.npz")
        if not os.path.exists(design_file_path):
            raise FileNotFoundError(f"Design file {design_file_path} does not exist")

        design_data = np.load(design_file_path)
        base_weights = np.array(design_data["weights"], dtype=np.float64, copy=True)

        # If noise is requested, ensure it's deterministic and shared
        # by caching the sampled noised design under `simulations/`.
    def _set_pmls(self):
        
        assert self.validation_data is not None
        if self.validation_data["periodic"]:
            # Periodic boundary: PML only in X direction
            self.pmls = [mp.PML(self.validation_data["pml_width"], mp.X)]
        else:
            # Non-periodic: PML in all directions
            self.pmls = [mp.PML(self.validation_data["pml_width"])]

    def _set_avg_field_array(self):
        assert self.resolution is not None
        assert self.validation_data is not None
        nx = round(self.sizes["design"] * self.resolution)
        ny = round(self.cell[1] * self.resolution)
        shape = (nx, ny)
        self.field_average["x"] = np.zeros(shape)
        self.field_average["y"] = np.zeros(shape)
        self.field_average["z"] = np.zeros(shape)
        # EMA parameters are hardcoded (window=20, alpha≈0.095); not read from config
    
    def _set_optimization_frequencies(self):
        # Load wavelengths from design_data.json if available
        design_data_path = os.path.join(self.folder_path, "design_data.json")
        if os.path.exists(design_data_path):
            with open(design_data_path, "r") as f:
                design_data = json.load(f)
            lambdas = np.array(design_data["metadata"]["lam_list"])
            frequencies = 1/lambdas[::-1]
        else:
            # Fallback to simulation_data.json
            nf = self.validation_data["sim_lam_n"]

            # Center frequency and bandwidth
            fcen = 1 / self.validation_data["lam"]
            fwidth = 1 / (self.validation_data["lam"] - self.validation_data["dlam"]/2) - 1 / (self.validation_data["lam"] + self.validation_data["dlam"]/2)

            if self.validation_data["even_lambdas"]:
                # Create evenly spaced wavelengths, then convert to frequencies
                if nf == 1:
                    lambdas = np.array([self.validation_data["lam"]])
                else:
                    lambdas = np.linspace(self.validation_data["lam"] - self.validation_data["dlam"]/2, self.validation_data["lam"] + self.validation_data["dlam"]/2, nf)
                
                # Add extra wavelengths if specified (e.g., for specific features of interest)
                if "extra_lam" in self.validation_data.keys() and self.validation_data["extra_lam"] is not None:
                    lambdas = np.append(lambdas, self.validation_data["extra_lam"])
                    lambdas = np.sort(lambdas)
                    print("Added extra lambdas: ", self.validation_data["extra_lam"])
                frequencies = 1/lambdas[::-1]
                
            else:
                # Create evenly spaced frequencies directly
                frequencies = np.linspace(fcen - fwidth/2, fcen + fwidth/2, nf)
         
        self.optimization_frequencies = frequencies
        
    def _set_source(self):
        
        assert self.validation_data is not None
        assert self.simulation_frequencies is not None

        Sy = self.validation_data["Sy"]
        
        source_center = mp.Vector3(-(3*self.sizes["guide"]/4 + self.sizes["design"]/2), 0, 0)
        
        # Set source size based on dimensionality and periodicity
        source_size_z = self.validation_data["source_size"] if self.dimentions == 3 else 0
        source_size_y = Sy if self.validation_data["periodic"] else self.validation_data["source_size"] 

        source_size = mp.Vector3(0, source_size_y, source_size_z)
        lam = self.validation_data["lam"]
        dlam = self.validation_data["dlam"]
        center_freq = 1/lam
        fwidth = 1/(lam - dlam/2) - 1/(lam + dlam/2)

        source_amplitude = self.validation_data.get("source_amplitude", 1.0)
        phase_factor = np.exp(1j * self.source_phase)
        polarization = self.validation_data["source_polarization"]

        # source_type: "continuous" (default, single CW at fcen for steady-state LC driving)
        #              "gaussian"   (broadband pulse for transmission spectrum)
        source_type = self.validation_data.get("source_type", "continuous")

        if source_type == "gaussian":
            src = mp.GaussianSource(frequency=center_freq, fwidth=fwidth)
        else:
            src = mp.ContinuousSource(frequency=center_freq)

        # Build polarisation amplitude components
        if polarization == "linear_y":
            Ey = source_amplitude
            Ez = 0.0
        elif polarization == "linear_z":
            Ey = 0.0
            Ez = source_amplitude
        else:  # circular
            Ey = source_amplitude * np.sqrt(2)/2
            Ez = Ey

        ez_amplitude_factor = 1j if polarization == "circular" else 1.0

        self.source = []
        self.source.append(
            mp.Source(
                src,
                component=mp.Ey,
                size=source_size,
                center=source_center,
                amplitude=Ey * phase_factor,
            )
        )
        self.source.append(
            mp.Source(
                src,
                component=mp.Ez,
                size=source_size,
                center=source_center,
                amplitude=ez_amplitude_factor * Ez * phase_factor,
            )
        )

    def _set_materials(self):
        self.materials = (mp.Medium(epsilon=self.validation_data["medium_high"]**2), mp.Medium(epsilon=self.validation_data["medium_low"]**2))

    def _set_material_fields_functions(self):
        assert self.design_weights is not None
        list_of_layer_functions = []
        for layer_id in range(len(self.design_weights)):
            # Skip isotropic layers — handled directly in get_material via isotropic_n
            if self.design_weights.shape[1] == 3 and self.design_weights[layer_id, 2] != 0:
                list_of_layer_functions.append(None)
                continue
            width = self.design_weights[layer_id, 0]
            height = self.cell[1]
            theta_field = self.design_weights_theta[layer_id]
            phi_field = self.design_weights_phi[layer_id]
            # theta_field/phi_field shape: (ny, nx)
            # One of them may be None on the first iteration (before LC relaxation);
            # fall back to uniform defaults: phi=0, theta=pi/2.
            if phi_field is None and theta_field is None:
                nx_fb = int(width * 101 + 1)
                ny_fb = int(height * 101 + 1)
                phi_field   = np.zeros((ny_fb, nx_fb))
                theta_field = np.ones((ny_fb, nx_fb)) * (np.pi / 2)
            elif phi_field is None:
                phi_field = np.zeros_like(theta_field)
            elif theta_field is None:
                theta_field = np.ones_like(phi_field) * (np.pi / 2)
            # RectBivariateSpline(x, y, z) requires z.shape == (len(x), len(y))
            # so z must be (nx, ny) -> transpose.
            # Also, spline orders must satisfy: len(x) > kx and len(y) > ky.
            # In the 1D-y-collapsed sweep we intentionally have very small ny (e.g. 2),
            # so we dynamically lower the spline order to keep interpolation valid.
            nx = int(theta_field.shape[1])
            ny = int(theta_field.shape[0])
            x_axis = np.linspace(0, width, nx)   # length nx
            y_axis = np.linspace(-height/2, height/2, ny)  # length ny

            # Default is cubic (k=3). For small grids, use linear/quadratic.
            kx = min(3, max(1, nx - 1))
            ky = min(3, max(1, ny - 1))

            interpolation_function_theta = RectBivariateSpline(x_axis, y_axis, theta_field.T, kx=kx, ky=ky)
            interpolation_function_phi = RectBivariateSpline(x_axis, y_axis, phi_field.T, kx=kx, ky=ky)
            list_of_layer_functions.append([interpolation_function_phi, interpolation_function_theta])
        self.layer_functions_phi_theta = list_of_layer_functions

    def _set_geometry(self, is_lc = False):
        assert self.validation_data is not None
        assert self.materials is not None
        assert self.design_weights is not None

        # Create design region with material interpolation
            # Liquid crystal: anisotropic material with orientation from design_weights
        design_variables = lambda v: lcg.get_material(v, self.design_weights, data=self.validation_data, design_field_functs=self.layer_functions_phi_theta)

        # Set design region dimensions
        Sy = self.validation_data["Sy"]
        design_width = Sy if self.validation_data["periodic"] else self.validation_data["design_width"]
        design_depth = design_width if self.dimentions == 3 else 0
        design_center = mp.Vector3(0,0,0)
        design_size = mp.Vector3(self.sizes["design"], design_width, design_depth)
 
        # Set waveguide dimensions (same logic)
        guide_length = self.sizes["guide"] + self.sizes["pml"]
        guide_width = Sy if self.validation_data["periodic"] else self.validation_data["guide_width"]
        guide_depth = guide_width if self.dimentions == 3 else 0

        assert self.cell is not None
        
        # Build complete geometry: input waveguide + design region + output waveguide
        guide_n = self.validation_data.get("guide_index", 1.0)
        guide_medium = mp.Medium(index=guide_n) if guide_n != 1.0 else mp.air
        if is_lc:
            print(f"Setting optimized geometry (guide_index={guide_n})")
            self.geometry = [
                # Background: fill entire cell with guide medium (overridden by design block)
                mp.Block(
                    center=mp.Vector3(0, 0, 0),
                    material=guide_medium,
                    size=mp.Vector3(self.sizes["design"] + 2 * guide_length, guide_width, guide_depth),
                ),
                # Design region (overrides background)
                mp.Block(center=design_center, size=design_size, material=design_variables),
            ]
        else:
            print(f"Setting empty geometry (guide_index={guide_n})")
            # Empty run: uniform isotropic block covering design + guide regions
            self.geometry = [
                mp.Block(
                    center=mp.Vector3(x=0),
                    material=guide_medium,
                    size=mp.Vector3(self.sizes["design"] + 2 * guide_length, guide_width, guide_depth),
                ),
            ]

    def _set_simulation(self):
        assert self.validation_data is not None

        eps_averaging = False
        if self.eps_averaging_override is not None:
            eps_averaging = bool(self.eps_averaging_override)

        self.simulation = mp.Simulation(
            cell_size=self.cell, # pyright: ignore
            boundary_layers=self.pmls,  # PML absorbing boundaries
            geometry=self.geometry,# pyright: ignore
            sources=self.source,  # Light source
            resolution=self.resolution,# pyright: ignore
            eps_averaging=eps_averaging,
            k_point =mp.Vector3(0,0,0) if self.validation_data["periodic"] else False  # For periodic boundary conditions
        )

    def plot_simulation_scheme(self):
        self.simulation.plot2D()
        plt.show()

    def _set_flux_sensors(self):
        assert self.validation_data is not None

        # Set sensor dimensions based on dimensionality and periodicity
        flux_z_depth = self.validation_data["opt_sensor_width"] if self.dimentions == 3 else 0
        flux_y_width = self.validation_data["Sy"] if self.validation_data["periodic"] else self.validation_data["opt_sensor_width"]
        
        # Reflection monitor: 0.5 microns before design region
        self.sensors["refl"] = mp.FluxRegion(
            center=mp.Vector3(-(self.sizes["design"]/2 + self.sizes["guide"]/2) + self.sizes["guide"]/4,0,0), size=mp.Vector3(y=flux_y_width, z = flux_z_depth),
        )
        
        # Transmission monitor: 0.5 microns after design region
        self.sensors["tran"] = mp.FluxRegion(
        center=mp.Vector3((self.sizes["design"]/2 + self.sizes["guide"]/2) - self.sizes["guide"]/4,0, 0), size=mp.Vector3(y=flux_y_width, z = flux_z_depth),
    )
    
    def _set_dft_field_monitors(self):
        
        assert self.validation_data is not None
        
        # Use same dimensions as flux sensors
        flux_z_depth = self.validation_data["opt_sensor_width"] if self.dimentions == 3 else 0
        flux_y_width = self.validation_data["Sy"] if self.validation_data["periodic"] else self.validation_data["opt_sensor_width"]
        
        # 2D DFT volume monitor covering the full design region (x × y)
        # Used for LC torque calculation — Ey only at central wavelength, with start_time
        # delay to skip the transient. Gives exact complex phasor |Ê(x,y)| with no
        # phase artifact, replacing the snapshot EMA for field-driven LC relaxation.
        design_z_depth = self.validation_data["opt_sensor_width"] if self.dimentions == 3 else 0
        self.sensors["volume_dft_design"] = mp.Volume(
            center=mp.Vector3(0, 0, 0),
            size=mp.Vector3(self.sizes["design"], self.cell[1], design_z_depth),
        )

        # DFT field monitor at transmission location (same as transmission flux sensor)
        # Use mp.Volume instead of mp.FluxRegion for DFT fields
        self.sensors["volume_dft_tran"] = mp.Volume(
            center=mp.Vector3((self.sizes["design"]/2 + self.sizes["guide"]/2) - self.sizes["guide"]/4, 0, 0),
            size=mp.Vector3(0, flux_y_width, flux_z_depth),
        )
        
        # DFT field monitor at reflection location (same as reflection flux sensor)
        self.sensors["volume_dft_refl"] = mp.Volume(
            center=mp.Vector3(-(self.sizes["design"]/2 + self.sizes["guide"]/2) + self.sizes["guide"]/4, 0, 0),
            size=mp.Vector3(0, flux_y_width, flux_z_depth),
        )

    def _set_simulation_frequencies(self, lam_list = None):
        assert self.validation_data is not None

        # Use default or custom number of frequency points
        if lam_list is None:
            nf = self.validation_data["sim_lam_n"]
        elif type(lam_list) == int:
            nf = lam_list
        elif isinstance(lam_list, (list, tuple, np.ndarray)):
            # Explicit wavelength list (in microns). Convert to frequencies (1/um).
            # Keep MEEP ordering as increasing frequency (so decreasing wavelength).
            lambdas = np.asarray(lam_list, dtype=np.float64)
            lambdas = np.unique(lambdas)
            lambdas = np.sort(lambdas)
            self.simulation_frequencies = 1 / lambdas[::-1]
            return
        else:
            print("Wrong datatype")
            return

        # Center frequency and bandwidth
        fcen = 1 / self.validation_data["lam"]
        fwidth = 1 / (self.validation_data["lam"] - self.validation_data["dlam"]/2) - 1 / (self.validation_data["lam"] + self.validation_data["dlam"]/2)

        if self.validation_data["even_lambdas"]:
            # Create evenly spaced wavelengths, then convert to frequencies
            lambdas = np.linspace(self.validation_data["lam"] - self.validation_data["dlam"]/2, self.validation_data["lam"] + self.validation_data["dlam"]/2, nf)
            
            # Add extra wavelengths if specified (e.g., for specific features of interest)
            if "extra_lam" in self.validation_data.keys() and self.validation_data["extra_lam"] is not None:
                lambdas = np.append(lambdas, self.validation_data["extra_lam"])
                lambdas = np.sort(lambdas)
                print("Added extra lambdas: ", self.validation_data["extra_lam"])
            
            # Add optimization wavelengths to ensure we sample at the exact target wavelengths
            opt_lam_n = self.validation_data.get("opt_lam_n", 1)
            if opt_lam_n > 1:
                opt_lambdas = np.linspace(self.validation_data["lam"] - self.validation_data["dlam"]/2, 
                                         self.validation_data["lam"] + self.validation_data["dlam"]/2, 
                                         opt_lam_n)
                lambdas = np.append(lambdas, opt_lambdas)
            
            # Add spike wavelengths if specified (support both spellings)
            spike_wls = self.validation_data.get("spike_wavelengths", self.validation_data.get("spike_wavelenghts", None))
            if spike_wls is not None and len(spike_wls) > 0:
                lambdas = np.append(lambdas, spike_wls)
                print(f"Added spike wavelengths: {spike_wls}")
            
            # Remove duplicates and sort
            lambdas = np.unique(lambdas)
            
            if nf == 1:
                frequencies = [fcen]
            else:
                frequencies = 1/lambdas[::-1]  # Convert to frequencies (reversed to be increasing)
        else:
            # Create evenly spaced frequencies directly
            frequencies = np.linspace(fcen - fwidth/2, fcen + fwidth/2, nf)
        
        self.simulation_frequencies = frequencies

    def _add_snapshot(self, sim):
        snapx = sim.get_array(
                    center=mp.Vector3(0, 0), size=mp.Vector3(self.sizes["design"], self.cell[1]), component=mp.Ex
                )
        snapy = sim.get_array(
                    center=mp.Vector3(0, 0), size=mp.Vector3(self.sizes["design"], self.cell[1]), component=mp.Ey
                )
        snapz = sim.get_array(
                    center=mp.Vector3(0, 0), size=mp.Vector3(self.sizes["design"], self.cell[1]), component=mp.Ez
                )
        self._snapshot_count += 1
        # Exponential moving average of E²: avg_E2 = alpha * E²_new + (1 - alpha) * avg_E2
        # Taking sqrt at readout gives RMS amplitude sqrt(<E²>), which is the correct
        # time-averaged field intensity the LC directors respond to.
        # Averaging |E| instead (the old approach) gives <|E|> ≠ sqrt(<E²>) and retains
        # a spatially-varying phase artifact from the standing wave.
        if self._snapshot_count == 1:
            self.field_average["x"] = snapx**2
            self.field_average["y"] = snapy**2
            self.field_average["z"] = snapz**2
        else:
            a = self._ema_alpha
            x_prev = self.field_average["x"]
            y_prev = self.field_average["y"]
            z_prev = self.field_average["z"]
            assert x_prev is not None
            assert y_prev is not None
            assert z_prev is not None
            self.field_average["x"] = a * snapx**2 + (1 - a) * x_prev
            self.field_average["y"] = a * snapy**2 + (1 - a) * y_prev
            self.field_average["z"] = a * snapz**2 + (1 - a) * z_prev

    def _add_sensor_measurement(self, sim):
        """Record time-domain E-field components at transmission sensor."""
        
        # Record time
        self.detection_data["times"].append(sim.meep_time())
        
        # Get transmission sensor location from volume_dft_tran
        tran_center = self.sensors["volume_dft_tran"].center
        tran_size = self.sensors["volume_dft_tran"].size
        
        # Get fields at transmission sensor
        Ex = sim.get_array(center=tran_center, size=tran_size, component=mp.Ex)
        Ey = sim.get_array(center=tran_center, size=tran_size, component=mp.Ey)
        Ez = sim.get_array(center=tran_center, size=tran_size, component=mp.Ez)
        
        # Store data
        self.detection_data["x"].append(Ex)
        self.detection_data["y"].append(Ey)
        self.detection_data["z"].append(Ez)
        


    def run_simulation(self):
        
        assert self.simulation is not None
        assert self.validation_data is not None
        assert self.cell is not None

        # Add flux monitors to the simulation at specified frequencies
        self.sensors["refl_added"] = self.simulation.add_flux(self.simulation_frequencies, self.sensors["refl"])
        self.sensors["tran_added"] = self.simulation.add_flux(self.simulation_frequencies, self.sensors["tran"])

        # If we have reference flux data from an "empty" run, subtract it from the
        # reflection monitor so that reflected flux is computed correctly.
        self._apply_reflection_reference_flux_subtraction()
        
        # Add DFT field monitors for Ey and Ez polarizations at transmission sensor (simulation frequencies)
        # Use yee_grid=False to ensure consistent high-resolution sampling across all simulations
        self.sensors["dft_Ex_tran_added"] = self.simulation.add_dft_fields([mp.Ex], self.simulation_frequencies, where=self.sensors["volume_dft_tran"], yee_grid=False)
        self.sensors["dft_Ey_tran_added"] = self.simulation.add_dft_fields([mp.Ey], self.simulation_frequencies, where=self.sensors["volume_dft_tran"], yee_grid=False)
        self.sensors["dft_Ez_tran_added"] = self.simulation.add_dft_fields([mp.Ez], self.simulation_frequencies, where=self.sensors["volume_dft_tran"], yee_grid=False)
        
        # Add DFT field monitors for Ey and Ez polarizations at reflection sensor (simulation frequencies)
        self.sensors["dft_Ex_refl_added"] = self.simulation.add_dft_fields([mp.Ex], self.simulation_frequencies, where=self.sensors["volume_dft_refl"], yee_grid=False)
        self.sensors["dft_Ey_refl_added"] = self.simulation.add_dft_fields([mp.Ey], self.simulation_frequencies, where=self.sensors["volume_dft_refl"], yee_grid=False)
        self.sensors["dft_Ez_refl_added"] = self.simulation.add_dft_fields([mp.Ez], self.simulation_frequencies, where=self.sensors["volume_dft_refl"], yee_grid=False)

        # 2D design-region DFT monitors: all three E components at central wavelength,
        # start after transient. start_time=200 skips source ramp-up (~3 round trips).
        # These give exact complex phasors used for LC torque calculation.
        #
        # Normalization note: MEEP DFT accumulates Ê = Σ_t E(t) e^{iωt} Δt.
        # For a steady sinusoid E(t) = E₀ cos(ωt): |Ê(ω)| ≈ E₀ × T_dft / 2
        # where T_dft = runtime - start_time. To recover physical amplitude E₀:
        #   E₀ = 2 × |Ê(ω)| / T_dft
        # We store dft_start_time so the extraction code can apply this factor.
        dft_start_time = 200
        self._dft_design_start_time = dft_start_time
        center_freq = 1.0 / self.validation_data["lam"]
        self.sensors["dft_Ex_design_added"] = self.simulation.add_dft_fields(
            [mp.Ex],
            [center_freq],
            where=self.sensors["volume_dft_design"],
            start_time=dft_start_time,
            yee_grid=False,
        )
        self.sensors["dft_Ey_design_added"] = self.simulation.add_dft_fields(
            [mp.Ey],
            [center_freq],
            where=self.sensors["volume_dft_design"],
            start_time=dft_start_time,
            yee_grid=False,
        )
        self.sensors["dft_Ez_design_added"] = self.simulation.add_dft_fields(
            [mp.Ez],
            [center_freq],
            where=self.sensors["volume_dft_design"],
            start_time=dft_start_time,
            yee_grid=False,
        )

        # Add DFT field monitors for optimization frequencies (same locations as simulation frequencies)
        if self.optimization_frequencies is not None:
            self.sensors["dft_Ex_tran_opt_added"] = self.simulation.add_dft_fields([mp.Ex], self.optimization_frequencies, where=self.sensors["volume_dft_tran"], yee_grid=False)
            self.sensors["dft_Ey_tran_opt_added"] = self.simulation.add_dft_fields([mp.Ey], self.optimization_frequencies, where=self.sensors["volume_dft_tran"], yee_grid=False)
            self.sensors["dft_Ez_tran_opt_added"] = self.simulation.add_dft_fields([mp.Ez], self.optimization_frequencies, where=self.sensors["volume_dft_tran"], yee_grid=False)
            self.sensors["dft_Ex_refl_opt_added"] = self.simulation.add_dft_fields([mp.Ex], self.optimization_frequencies, where=self.sensors["volume_dft_refl"], yee_grid=False)
            self.sensors["dft_Ey_refl_opt_added"] = self.simulation.add_dft_fields([mp.Ey], self.optimization_frequencies, where=self.sensors["volume_dft_refl"], yee_grid=False)
            self.sensors["dft_Ez_refl_opt_added"] = self.simulation.add_dft_fields([mp.Ez], self.optimization_frequencies, where=self.sensors["volume_dft_refl"], yee_grid=False)

        # Point to check for field decay (in output waveguide, away from PML)
        pt = mp.Vector3(0.5 * self.cell[0] - self.validation_data["pml_width"] - 0.5, 0)

        print("Running simulation...")

        stop_ey = mp.stop_when_fields_decayed(dt=50, c=mp.Ey, pt=pt, decay_by=1e-8)

        until_after_sources = stop_ey

        if self.stop_both_pols:
            stop_ez = mp.stop_when_fields_decayed(dt=50, c=mp.Ez, pt=pt, decay_by=1e-8)

            def stop_both(sim):
                return stop_ey(sim) and stop_ez(sim)

            until_after_sources = stop_both

        source_type = self.validation_data.get("source_type", "continuous")
        if source_type == "gaussian":
            # For a Gaussian pulse, run until the fields have decayed sufficiently
            # after the source turns off. until_after_sources with a decay threshold
            # is the standard MEEP broadband approach.
            self.simulation.run(
                mp.at_every(self.validation_data["snapshot_time"], self._add_snapshot),
                until_after_sources=mp.stop_when_fields_decayed(
                    50, mp.Ez,
                    mp.Vector3(self.cell[0]/2 - self.validation_data["pml_width"] - 0.5, 0),
                    1e-6,
                ),
            )
        else:
            self.simulation.run(
                mp.at_every(self.validation_data["snapshot_time"], self._add_snapshot),
                until=self.validation_data["runtime"],
            )

        # Extract results from flux monitors
        flux_freqs = mp.get_flux_freqs(self.sensors["refl_added"])
        # Sanity check: returned frequencies should match requested.
        # A mismatch here can look like a constant wavelength shift.
        if self.simulation_frequencies is not None:
            requested = np.asarray(self.simulation_frequencies, dtype=np.float64)
            returned = np.asarray(flux_freqs, dtype=np.float64)
            if requested.shape == returned.shape:
                max_abs = float(np.max(np.abs(requested - returned)))
                if max_abs > 1e-12:
                    print(f"WARNING: flux freqs differ from requested (max |df|={max_abs:.3e})")
        wl = 1/np.array(flux_freqs)  # Convert frequencies back to wavelengths
        self.fluxes["wl"] = wl
        
        # Get flux data (needed for subtracting reference runs)
        self.flux_data["tran"] = self.simulation.get_flux_data(self.sensors["tran_added"])
        self.flux_data["refl"] = self.simulation.get_flux_data(self.sensors["refl_added"])

        # Get actual flux values (power flowing through each monitor)
        self.fluxes["tran"] = mp.get_fluxes(self.sensors["tran_added"])
        self.fluxes["refl"] = mp.get_fluxes(self.sensors["refl_added"])
        
        # Get DFT field data for circular polarization at transmission and reflection sensors
        # Extract field arrays and compute intensity for right (ER) and left (EL) circular polarization
        dft_Ex_tran_list = []
        dft_Ey_tran_list = []
        dft_Ez_tran_list = []
        dft_Ex_refl_list = []
        dft_Ey_refl_list = []
        dft_Ez_refl_list = []
        
        assert self.simulation_frequencies is not None
        for freq_idx in range(len(self.simulation_frequencies)):
            # Get transmission fields at this frequency
            Ex_tran_array = self.simulation.get_dft_array(self.sensors["dft_Ex_tran_added"], mp.Ex, freq_idx)
            Ey_tran_array = self.simulation.get_dft_array(self.sensors["dft_Ey_tran_added"], mp.Ey, freq_idx)
            Ez_tran_array = self.simulation.get_dft_array(self.sensors["dft_Ez_tran_added"], mp.Ez, freq_idx)
            # Ensure fields have same shape as Ey (MEEP returns scalar when field is zero)
            if np.ndim(Ez_tran_array) == 0 or Ez_tran_array.shape != Ey_tran_array.shape:
                Ez_tran_array = np.zeros_like(Ey_tran_array)
            if np.ndim(Ex_tran_array) == 0 or Ex_tran_array.shape != Ey_tran_array.shape:
                Ex_tran_array = np.zeros_like(Ey_tran_array)
            dft_Ex_tran_list.append(Ex_tran_array)
            dft_Ey_tran_list.append(Ey_tran_array)
            dft_Ez_tran_list.append(Ez_tran_array)
            # Get reflection fields at this frequency
            Ex_refl_array = self.simulation.get_dft_array(self.sensors["dft_Ex_refl_added"], mp.Ex, freq_idx)
            Ey_refl_array = self.simulation.get_dft_array(self.sensors["dft_Ey_refl_added"], mp.Ey, freq_idx)
            Ez_refl_array = self.simulation.get_dft_array(self.sensors["dft_Ez_refl_added"], mp.Ez, freq_idx)
            # Ensure fields have same shape as Ey (MEEP returns scalar when field is zero)
            if np.ndim(Ez_refl_array) == 0 or Ez_refl_array.shape != Ey_refl_array.shape:
                Ez_refl_array = np.zeros_like(Ey_refl_array)
            if np.ndim(Ex_refl_array) == 0 or Ex_refl_array.shape != Ey_refl_array.shape:
                Ex_refl_array = np.zeros_like(Ey_refl_array)
            dft_Ex_refl_list.append(Ex_refl_array)
            dft_Ey_refl_list.append(Ey_refl_array)
            dft_Ez_refl_list.append(Ez_refl_array)

        self.flux_data["dft_Ex_tran"] = np.array(dft_Ex_tran_list)
        self.flux_data["dft_Ey_tran"] = np.array(dft_Ey_tran_list)
        self.flux_data["dft_Ez_tran"] = np.array(dft_Ez_tran_list)
        self.flux_data["dft_Ex_refl"] = np.array(dft_Ex_refl_list)
        self.flux_data["dft_Ey_refl"] = np.array(dft_Ey_refl_list)
        self.flux_data["dft_Ez_refl"] = np.array(dft_Ez_refl_list)

        # Extract DFT data for optimization frequencies
        if self.optimization_frequencies is not None and "dft_Ey_tran_opt_added" in self.sensors:
            dft_Ex_tran_opt_list = []
            dft_Ey_tran_opt_list = []
            dft_Ez_tran_opt_list = []
            dft_Ex_refl_opt_list = []
            dft_Ey_refl_opt_list = []
            dft_Ez_refl_opt_list = []
            
            for freq_idx in range(len(self.optimization_frequencies)):
                # Get transmission fields at this frequency
                Ex_tran_array = self.simulation.get_dft_array(self.sensors["dft_Ex_tran_opt_added"], mp.Ex, freq_idx)
                Ey_tran_array = self.simulation.get_dft_array(self.sensors["dft_Ey_tran_opt_added"], mp.Ey, freq_idx)
                Ez_tran_array = self.simulation.get_dft_array(self.sensors["dft_Ez_tran_opt_added"], mp.Ez, freq_idx)
                # Ensure fields have same shape as Ey (MEEP returns scalar when field is zero)
                if np.ndim(Ez_tran_array) == 0 or Ez_tran_array.shape != Ey_tran_array.shape:
                    Ez_tran_array = np.zeros_like(Ey_tran_array)
                if np.ndim(Ex_tran_array) == 0 or Ex_tran_array.shape != Ey_tran_array.shape:
                    Ex_tran_array = np.zeros_like(Ey_tran_array)
                dft_Ex_tran_opt_list.append(Ex_tran_array)
                dft_Ey_tran_opt_list.append(Ey_tran_array)
                dft_Ez_tran_opt_list.append(Ez_tran_array)
                
                # Get reflection fields at this frequency
                Ex_refl_array = self.simulation.get_dft_array(self.sensors["dft_Ex_refl_opt_added"], mp.Ex, freq_idx)
                Ey_refl_array = self.simulation.get_dft_array(self.sensors["dft_Ey_refl_opt_added"], mp.Ey, freq_idx)
                Ez_refl_array = self.simulation.get_dft_array(self.sensors["dft_Ez_refl_opt_added"], mp.Ez, freq_idx)
                # Ensure fields have same shape as Ey (MEEP returns scalar when field is zero)
                if np.ndim(Ez_refl_array) == 0 or Ez_refl_array.shape != Ey_refl_array.shape:
                    Ez_refl_array = np.zeros_like(Ey_refl_array)
                if np.ndim(Ex_refl_array) == 0 or Ex_refl_array.shape != Ey_refl_array.shape:
                    Ex_refl_array = np.zeros_like(Ey_refl_array)
                dft_Ex_refl_opt_list.append(Ex_refl_array)
                dft_Ey_refl_opt_list.append(Ey_refl_array)
                dft_Ez_refl_opt_list.append(Ez_refl_array)
            
            # Reverse the arrays to match wl_opt ordering (descending frequency = ascending wavelength)
            self.flux_data["dft_Ex_tran_opt"] = np.array(dft_Ex_tran_opt_list)[::-1]
            self.flux_data["dft_Ey_tran_opt"] = np.array(dft_Ey_tran_opt_list)[::-1]
            self.flux_data["dft_Ez_tran_opt"] = np.array(dft_Ez_tran_opt_list)[::-1]
            self.flux_data["dft_Ex_refl_opt"] = np.array(dft_Ex_refl_opt_list)[::-1]
            self.flux_data["dft_Ey_refl_opt"] = np.array(dft_Ey_refl_opt_list)[::-1]
            self.flux_data["dft_Ez_refl_opt"] = np.array(dft_Ez_refl_opt_list)[::-1]
            self.fluxes["wl_opt"] = 1/self.optimization_frequencies[::-1]

        # Extract 2D design-region DFT fields (Ex, Ey, Ez at central wavelength, steady-state)
        # Shape: (nx_design, ny) complex — exact phasors, no phase artifact
        # All three components needed for n·E LC torque calculation.
        runtime = float(self.validation_data["runtime"])
        dft_start = float(getattr(self, "_dft_design_start_time", 200))
        T_dft = runtime - dft_start
        dft_norm = 2.0 / T_dft  # factor to recover E₀ from raw DFT integral

        Ex_design = self.simulation.get_dft_array(self.sensors["dft_Ex_design_added"], mp.Ex, 0)
        Ey_design = self.simulation.get_dft_array(self.sensors["dft_Ey_design_added"], mp.Ey, 0)
        Ez_design = self.simulation.get_dft_array(self.sensors["dft_Ez_design_added"], mp.Ez, 0)
        if np.ndim(Ey_design) == 0:
            Ey_design = np.zeros((1, 1), dtype=complex)
        if np.ndim(Ex_design) == 0 or Ex_design.shape != Ey_design.shape:
            Ex_design = np.zeros_like(Ey_design)
        if np.ndim(Ez_design) == 0 or Ez_design.shape != Ey_design.shape:
            Ez_design = np.zeros_like(Ey_design)
        # Normalize: raw phasor → physical amplitude
        Ex_design = Ex_design * dft_norm
        Ey_design = Ey_design * dft_norm
        Ez_design = Ez_design * dft_norm
        self.flux_data["dft_Ex_design"] = Ex_design
        self.flux_data["dft_Ey_design"] = Ey_design
        self.flux_data["dft_Ez_design"] = Ez_design
        print(f"  2D design DFT (normalized, T_dft={T_dft:.0f}): shape={Ey_design.shape}")
        print(f"    |Ex| mean={np.mean(np.abs(Ex_design)):.4e}, max={np.max(np.abs(Ex_design)):.4e}")
        print(f"    |Ey| mean={np.mean(np.abs(Ey_design)):.4e}, max={np.max(np.abs(Ey_design)):.4e}")
        print(f"    |Ez| mean={np.mean(np.abs(Ez_design)):.4e}, max={np.max(np.abs(Ez_design)):.4e}")

    def _apply_reflection_reference_flux_subtraction(self):
        
        if self.refl_reference_flux_data is None:
            return
        assert self.simulation is not None
        assert "refl_added" in self.sensors
        self.simulation.load_minus_flux_data(self.sensors["refl_added"], self.refl_reference_flux_data)

    def _set_results_path(self):
        
        self.results_path = os.path.join(self.folder_path, "simulations")
        os.makedirs(self.results_path, exist_ok=True)
        self.snapshots_path = os.path.join(self.folder_path, "snapshots")
        os.makedirs(self.snapshots_path, exist_ok=True)

    def save_results(self, nfreq, is_lc = False, weights_type = "", custom_suffix: str = ""):
        
        assert self.results_path is not None
        assert self.snapshots_path is not None
        
        # Determine base filename:
        # - Empty runs (is_lc=False): always "one" (even with noise)
        # - Design runs (is_lc=True): use provided weights_type ("opt" or "cst")
        base_type = weights_type if is_lc else "one"
        
        suffix = f"_{custom_suffix}" if custom_suffix else ""
        save_path = os.path.join(self.results_path, self.name + f"results_{base_type}{suffix}.npz")
        snap_path = os.path.join(self.snapshots_path, self.name + f"snaps_{base_type}{suffix}.npz")
        save_dict = {
            "refl_flux_data": self.flux_data["refl"],
            "tran_flux_data": self.flux_data["tran"],
            "refl_flux": self.fluxes["refl"],
            "tran_flux": self.fluxes["tran"],
            "wl": self.fluxes["wl"]
        }
        
        # Add DFT transmission data if available (circular polarization)
        if "dft_Ey_tran" in self.flux_data:
            save_dict["dft_Ex_tran"] = self.flux_data["dft_Ex_tran"]
            save_dict["dft_Ey_tran"] = self.flux_data["dft_Ey_tran"]
            save_dict["dft_Ez_tran"] = self.flux_data["dft_Ez_tran"]
        
        # Add DFT reflection data if available (circular polarization)
        if "dft_Ey_refl" in self.flux_data:
            save_dict["dft_Ex_refl"] = self.flux_data["dft_Ex_refl"]
            save_dict["dft_Ey_refl"] = self.flux_data["dft_Ey_refl"]
            save_dict["dft_Ez_refl"] = self.flux_data["dft_Ez_refl"]
        
        # Add DFT data for optimization frequencies if available
        if "dft_Ey_tran_opt" in self.flux_data:
            save_dict["dft_Ex_tran_opt"] = self.flux_data["dft_Ex_tran_opt"]
            save_dict["dft_Ey_tran_opt"] = self.flux_data["dft_Ey_tran_opt"]
            save_dict["dft_Ez_tran_opt"] = self.flux_data["dft_Ez_tran_opt"]
            save_dict["wl_opt"] = self.fluxes["wl_opt"]
        
        if "dft_Ey_refl_opt" in self.flux_data:
            save_dict["dft_Ex_refl_opt"] = self.flux_data["dft_Ex_refl_opt"]
            save_dict["dft_Ey_refl_opt"] = self.flux_data["dft_Ey_refl_opt"]
            save_dict["dft_Ez_refl_opt"] = self.flux_data["dft_Ez_refl_opt"]
        
        # Add time-domain sensor data if available
        if len(self.detection_data["x"]) > 0:
            save_dict["sensor_Ex_tran_time"] = np.array(self.detection_data["x"])
            save_dict["sensor_Ey_tran_time"] = np.array(self.detection_data["y"])
            save_dict["sensor_Ez_tran_time"] = np.array(self.detection_data["z"])
            save_dict["sensor_times"] = np.array(self.detection_data["times"])
        
        if mp.am_master():
            np.savez(save_path, **save_dict)

            # Also save a copy into simulations/noise/ for noised runs.
            # This keeps all noise artifacts in one place for plotting/inspection.
            if self.save_spectra_to_noise_folder and custom_suffix:
                noise_dir = os.path.join(self.folder_path, "simulations", "noise")
                os.makedirs(noise_dir, exist_ok=True)
                noise_filename = self.name + f"noise_results_{base_type}{suffix}.npz"
                noise_save_path = os.path.join(noise_dir, noise_filename)
                np.savez(noise_save_path, **save_dict)
            snap_save = {}
            for comp in ("x", "y", "z"):
                if self.field_average[comp] is not None:
                    snap_save[comp] = self.field_average[comp]
            if snap_save:
                np.savez(snap_path, **snap_save)

    def set_everything_and_simulate(self, lam_list = None, is_lc = False, weights_type = "one", custom_weights = None):
        # Step 1: Load configuration parameters
        self._set_validation_data()
        self.is_lc = is_lc
        
        # Step 2: Load or create design weights
        if custom_weights is not None:
            # Use provided weights directly (e.g., from empty run)
            self._set_design_weights(custom_weights=custom_weights)
        elif weights_type == "opt":
            # Load optimized design (may apply noise internally if args specify it)
            self._set_design_weights(custom_weights=None)
        elif weights_type == "cst":
            # Legacy: custom weights type
            self._set_design_weights(custom_weights=custom_weights)
        else:
            print("WRONG WEIGHT TYPE")
        
        self.save_data.update(
            {
                "weights_type": weights_type,
                "lam_list": lam_list,
                "is_lc": is_lc,
                "custom_suffix": self.custom_suffix,
            }
        )
        # Step 3: Configure simulation parameters
        self._set_simulation_resolution()
        self._set_cell()
        self._set_pmls()
        self._set_avg_field_array()
        self._set_optimization_frequencies()
        self._set_simulation_frequencies(lam_list = lam_list)
        self._set_source()
        self._set_materials()
        if is_lc and self.design_weights_phi is not None and self.design_weights_theta is not None:
            self._set_material_fields_functions()

        # Step 4: Create geometry and simulation
        self._set_geometry(is_lc=is_lc)
        self._set_simulation()
        self._set_flux_sensors()
        self._set_dft_field_monitors()
        self._set_results_path()
    
    def run_and_save_simulation(self):
        assert self.optimization_frequencies is not None 
        assert self.simulation_frequencies is not None
        # Step 5: Run simulation
        self.run_simulation()

        # Step 6: Save results
        # Use simulation_frequencies length (actual simulated wavelengths) not optimization_frequencies
        self.save_results(
            nfreq=len(self.simulation_frequencies),
            is_lc=self.save_data["is_lc"],
            weights_type=self.save_data["weights_type"],
            custom_suffix=self.save_data.get("custom_suffix", ""),
        )

        
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run MEEP simulation for optimized optical filters")
    parser.add_argument("--path", type=str, default="designs/1", 
                       help="Path to design folder (automatically adds 'designs/' prefix if not present)")
    parser.add_argument("--is_lc", action="store_true", 
                       help="Use liquid crystal geometry (anisotropic material)")
    parser.add_argument("--weights_type", type=str, default="opt", 
                       choices=["one", "opt", "cst"],
                       help="Type of weights to use: 'one' (default/high-index), 'opt' (optimized), 'cst' (custom)")
    parser.add_argument("--lam_list", type=int, default=None,
                       help="Number of wavelengths to simulate (uses validation data default if not specified)")
    parser.add_argument("--sim_dim", type=int, default=None, choices=[1, 2, 3],
                       help="Simulation dimensions: 1=1D (Sy=4/res, periodic forced), "
                            "2=2D (Sy from JSON), 3=3D (Sy from JSON). "
                            "Overrides sim_dim in simulation_data.json if provided.")
    parser.add_argument("--noise_width", type=float, default=0.0,
                       help="Add random noise to optimized widths (percent)")
    parser.add_argument("--noise_angle", type=float, default=0.0,
                       help="Add random noise to optimized angles (percent of pi)")
    parser.add_argument("--noise_seed", type=int, default=0,
                       help="Seed for noise RNG (optional)")
    parser.add_argument("--custom_name", type=str, default="",
                       help="Optional prefix for output filenames")

    parser.add_argument(
        "--resolution",
        type=int,
        default=None,
        help="Override simulation resolution (pixels per um)",
    )

    parser.add_argument(
        "--custom_suffix",
        type=str,
        default="",
        help="Suffix for saved results files (e.g. 'res120'); applied to empty+design runs",
    )

    parser.add_argument(
        "--eps_averaging",
        action="store_const",
        const=True,
        default=None,
        help="Enable MEEP eps_averaging (subpixel smoothing)",
    )

    parser.add_argument(
        "--stop_both_pols",
        action="store_const",
        const=True,
        default=False,
        help="Stop only when both Ey and Ez decay (can be slower)",
    )

    parser.add_argument(
        "--source_phase",
        type=float,
        default=0.0,
        help="Source phase offset in radians (for incoherent simulations)",
    )

    
    args = parser.parse_args()
    
    is_lc = args.is_lc
    script_dir = os.path.dirname(__file__)
    # Resolve folder_path: absolute paths used as-is; relative paths prefixed with "designs/"
    if os.path.isabs(args.path):
        folder_path = args.path
    elif not args.path.startswith("designs/"):
        folder_path = os.path.join(script_dir, "designs", args.path)
    else:
        folder_path = os.path.join(script_dir, args.path)
    
    # Preserve original CLI contract: `RunSimulation` expects `args.folder_path`.
    args.folder_path = folder_path
    
    if not is_lc:
    # Generate noise suffix for filenames if noise is applied
        apply_noise = (args.noise_width > 0) or (args.noise_angle > 0)

        # Run empty reference simulation (no design region)
        # The noised design will be generated here (in _set_design_weights) and cached to disk
        sim_empty = MeepSimulation(args=args)
        sim_empty.set_everything_and_simulate(
            is_lc=False, 
            lam_list=args.lam_list, 
            weights_type="opt"
        )
        sim_empty.run_and_save_simulation()
        
        # Save data needed for second simulation before resetting
        design_weights = sim_empty.design_weights
        refl_flux_data = sim_empty.flux_data.get("refl")
        
        # Save empty run data to file using pickle for MEEP flux data
        assert sim_empty.results_path is not None
        suffix = f"_{sim_empty.custom_suffix}" if sim_empty.custom_suffix else ""
        empty_data_path = os.path.join(sim_empty.results_path, sim_empty.name + f"empty_run_data{suffix}.pkl")
        if mp.am_master() and design_weights is not None and refl_flux_data is not None:
            with open(empty_data_path, 'wb') as f:
                pickle.dump({
                    'design_weights': design_weights,
                    'refl_flux_data': refl_flux_data
                }, f)
            print(f"Saved empty run data to: {empty_data_path}")
    
        # Reset simulation to free memory
        sim_empty.simulation.reset_meep()
    else:
        # Run design simulation with LC structure
        # Load the empty run data from file
        sim_design = MeepSimulation(args=args)
        
        # Load design weights and reflection flux data from empty run (using pickle)
        suffix = f"_{sim_design.custom_suffix}" if sim_design.custom_suffix else ""
        empty_data_path = os.path.join(sim_design.folder_path, "simulations", sim_design.name + f"empty_run_data{suffix}.pkl")
        if not os.path.exists(empty_data_path):
            raise FileNotFoundError(
                f"Empty run data not found at {empty_data_path}. "
                "Please run the empty simulation first with --is_lc flag NOT set."
            )
        
        with open(empty_data_path, 'rb') as f:
            empty_data = pickle.load(f)
        
        design_weights = np.array(empty_data["design_weights"], dtype=np.float64)
        refl_flux_data = empty_data["refl_flux_data"]
        
        print(f"Loaded empty run data from: {empty_data_path}")
        
        # Apply the loaded data
        sim_design.refl_reference_flux_data = refl_flux_data
        sim_design.set_everything_and_simulate(
            is_lc=True, 
            lam_list=args.lam_list, 
            weights_type="opt",
            custom_weights=design_weights  # Use the same noised design from empty run
        )
        sim_design.run_and_save_simulation()
    # if mp.am_master():
        # sim_design.plot_simulation_scheme()
