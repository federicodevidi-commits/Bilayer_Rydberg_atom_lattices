#
#Wrapper that encloses the simulation of a one dimensional chain of Rydberg atoms with TTN
#

from qtealeaves import models
from qtealeaves import observables
from qtealeaves import convergence_parameters
from qtealeaves import QuantumGreenTeaSimulation

class VdW1D():
 def __init__(self, folder0=None):
    self.db_name = "1DWdV_db"
    if folder0 == None:
       self.folder_name = "1DWdV"
    else: self.folder_name = "1DWdV"+"/" + folder0
    self.obs = observables.TNObservables()
    
 def get_file_name(self, params, sim_p):
    """
    get_file_name(params, MR, chi)
      functions that return the name of the file where the results of the 
      simulation, namely the observables and state of the simulaton, are saved.

    params is a dictonary
    MR in an int representing the radius beyond which the WdV
    interactions are truncated
    chi ia an iteger corresponding to the maximum bond dimension
    """ 
    has_obc=sim_p["has_obc"]
    Rb=params["Rb"]
    Det=params["detuning"]
    L=params["L"]
    Ansatz = sim_p["Ansatz"]
    MR = sim_p["MR"] 
    chi = int(sim_p["chi"])

    if has_obc:
      second_folder_name=f"L{L}"+f"Ansatz{Ansatz}"+"obc"
    else:
      second_folder_name=f"L{L}"+f"Ansatz{Ansatz}"+"pbc"

    file_name=f"Rb{Rb:.2f}"+f"Det{Det:.2f}"+f"MR{MR}"f"chi{chi}"
    return f"{second_folder_name}/{file_name}"

 def run_simulation(self, params, sim_p, obs_list):
    """
    run_simulaton(params, MR, chi)
      function that runs a simulation
    """ 
    simulation = self.get_simulation(params, sim_p, obs_list)
    simulation.run(params, delete_existing_folder=True)

 def get_simulation(self, params, sim_p, obs_list):
    """
    get_simulaton(params, MR, chi) 
      function that return an object of type QuantumGreenTeaSilulation
    """ 
    ops, model = models.get_VdW_1d(sim_p)
    
    Rb=params["Rb"]
    params["f"]=0.5
    MR = sim_p["MR"] 
    chi = int(sim_p["chi"])
    Ansatz = sim_p["Ansatz"]
    #insert the values of the VdW interactions
    for i in range(0, MR):
        strength_label = "V"+ str(i)
        value = (Rb)**6 / ((i+1)**6)  
        params[strength_label] = value
    
    for ob in obs_list:
       self.obs += ob
    
    conv_params = convergence_parameters.TNConvergenceParameters(
        max_iter=20,                         # max number of sweeps
        max_bond_dimension=chi,              # max bond dimension
        cut_ratio=1e-10,                    # the (relative) threshold for cutting the singular values
        statics_method=1                    # the method used for the ground state search: single- or two- tensor update, or imaginary time evolution.
        )
    
    #the file is saved under "folder_name/file_name"
    file_name=self.get_file_name(params, sim_p)
   
    simulation = QuantumGreenTeaSimulation(
            model=model,
            operators=ops,
            convergence=conv_params,
            observables=self.obs,
            tn_type=Ansatz,                  #5 : TTN, 6 : MPS
            store_checkpoints=False,
            folder_name_output=f"{self.folder_name}/{file_name}"
    )
    return simulation
 
 def get_observable_dictionary(self, params, sim_p, obs_list):
    """
    function that returns the list of the observables measured during 
    a simulation
    """
    simulation = self.get_simulation(params, sim_p, obs_list)
    dict = simulation.get_static_obs(params)
    return dict

