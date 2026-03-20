import numpy as np
from meep_simulation import MeepSimulation       # handles optical propagation (FDTD)
from optoelectric_simulation import OptSimulation  # handles photorefractive crystal physics (FEM)

class CombinedSimulation:
    def __init__(self, folder_path):
        self.folder_path = folder_path  # path to the design folder containing JSON config files

        # Current state of the design (e.g. refractive index distribution or grating weights)
        self.current_design = None

        # List of all previous design states — useful for watching how the grating evolves
        self.design_hisotry = None  # note: typo preserved from original

        # The electric field arrays from the most recent MEEP run
        self.current_E_fields = None

        # All previous electric field snapshots — useful for debugging convergence
        self.e_fields_history = None

        # Argument namespace passed to MeepSimulation; populated in _set_meep_simulation_args
        self.args = None
        return

    def _set_meep_simulation_args(self):
        # TODO: build the args namespace that MeepSimulation.__init__ expects
        # (folder_path, custom_name, sim_dim, noise_width, noise_angle, noise_seed, etc.)
        return

    def _run_meepSimulation(self):
        # Create a MeepSimulation instance and run the optical FDTD forward pass.
        # MeepSimulation takes an args namespace — self.args must be set first.
        simClass = MeepSimulation(self.args)
        return

    def _run_optoelectric_simulation(self):
        # Create an OptSimulation instance to solve the photorefractive PDE
        # and compute the refractive index change Dn from the MEEP intensity output.
        # OptSimulation is a class, not an instance — this line needs () to actually create one.
        optClass = OptSimulation
