import numpy as np
from meep_simulation import  MeepSimulation
from optoelectric_simulation import OptSimulation

class CombinedSimulation:
    def __init__(self, folder_path):
        self.folder_path = folder_path


        self.current_design = None
        self.design_hisotry = None
        self.current_E_fields = None
        self.e_fields_history = None

        self.args = None
        return
    
    def _set_meep_simulation_args(self):
        return

    def _run_meepSimulation(self):
        simClass = MeepSimulation(self.args)
        return

    def _run_optoelectric_simulation(self):
        optClass = OptSimulation

    

    

    


