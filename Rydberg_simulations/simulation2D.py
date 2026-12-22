#
#Wrapper that encloses the simulation of a one dimensional chain of Rydberg atoms with TTN
#

from qtealeaves import modeling
from qtealeaves.models import WdVLattice
from qtealeaves import observables
from qtealeaves import convergence_parameters
from qtealeaves import QuantumGreenTeaSimulation

from pathlib import Path
import re


import numpy as np
import math

class VdW2D():
 def __init__(self,folder0=None):
    if folder0 == None:
       self.folder_name = "/shared/home/devidi/2DWdV"
    else: self.folder_name = "/shared/home/devidi/2DWdV"+"/" + folder0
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
    Lx=L[0]
    Ly=L[1]
    Ansatz = sim_p["Ansatz"]
    map_type = sim_p["map_type"]
    MR = sim_p["MR"] 
    chi = int(sim_p["chi"])
    

    if has_obc[0]:
      second_folder_name=f"Lx{Lx}"+f"Ly{Ly}"+f"Ansatz{Ansatz}"+map_type+"obc"
    else:
      second_folder_name=f"Lx{Lx}"+f"Ly{Ly}"+f"Ansatz{Ansatz}"+map_type+"pbc"

    file_name=f"Rb{Rb:.2f}"+f"Det{Det:.2f}"+f"MR{MR:.2f}"f"chi{chi}"
    if "Quenches" in params: file_name = file_name + "Quench"
    return f"{second_folder_name}/{file_name}"

 def run_simulation(self, params, sim_p, obs_list):
    """
    run_simulaton(params, MR, chi)
      function that runs a simulation
    """ 
    delete_existing_folder = not sim_p["store_checkpoints"]
    simulation = self.get_simulation(params, sim_p, obs_list)
    print("simulating",flush=True)
    simulation.run(params, delete_existing_folder=delete_existing_folder)

 def get_simulation(self, params, sim_p, obs_list):
    """
    get_simulaton(params, MR, chi) 
      function that return an object of type QuantumGreenTeaSilulation
    """ 
    MR = sim_p["MR"] 
    chi = int(sim_p["chi"])
    if "max_iter" in sim_p:
        max_iter = int(sim_p["max_iter"])
    else: max_iter = 20
    tn_bk = sim_p["tn_bk"]

    
    ops, model = WdVLattice.get_VdW_2d(sim_p)
    Rb=params["Rb"]
    params["f"]=0.5
    #insert the values of the VdW interactions
    for i in range(0,math.ceil(MR)):
        for j in range(0, i+1):
          r_int=np.sqrt((i)**2+(j)**2)
          if r_int <= MR and r_int > 0.5 :
              strength_label = "V"+ str(i)+str(j)
              value = (Rb)**6 / (r_int**6)  
              params[strength_label] = value

    
    conv_params = convergence_parameters.TNConvergenceParameters(
        max_iter=max_iter,                         # max number of sweeps
        max_bond_dimension=chi,              # max bond dimension
        cut_ratio=1e-12,
        device = tn_bk.device,                    # the (relative) threshold for cutting the singular values
        statics_method=1                    # the method used for the ground state search: single- or two- tensor update, or imaginary time evolution.
        )
    
    #the file is saved under "folder_name/file_name"
    file_name=self.get_file_name(params, sim_p)

    Ansatz = sim_p["Ansatz"]
    
    for ob in obs_list:
       self.obs += ob

    simulation = QuantumGreenTeaSimulation(
            model=model,
            operators=ops,
            convergence=conv_params,
            observables=self.obs,
            tn_type=Ansatz,                  #5 : TTN, 6 : MPS
            store_checkpoints=sim_p["store_checkpoints"],
            folder_name_output=f"{self.folder_name}/{file_name}",
            py_tensor_backend = tn_bk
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
          
 def fetch_sims(self, sim_p, params):
    has_obc = sim_p["has_obc"]
    Lx, Ly = params["L"]

    Ansatz = sim_p["Ansatz"]
    map_type = sim_p["map_type"]

    # Build list of parameter substrings that must appear in filename
    key_pres_list = []
    for key, value in params.items():
        if value is not None and key != "L":
            key_pres_list.append(f"{key}{value}")

    if has_obc[0]:
        second_folder_name = (
            f"Lx{Lx}Ly{Ly}Ansatz{Ansatz}{map_type}obc"
        )
    else:
        second_folder_name = (
            f"Lx{Lx}Ly{Ly}Ansatz{Ansatz}{map_type}pbc"
        )

    folder_path = Path(self.folder_name) / second_folder_name

    files = []

    for file in folder_path.iterdir():
        if not file.is_dir():
            continue
        print(file)
        attach = True

        for key_str in key_pres_list:
            print(key_str)
            if key_str not in file.name:
                attach = False
                break

        if attach:
            files.append(file)

    return files

 @staticmethod
 def get_simulation_parameters(root):


    folder_pattern = re.compile(
        r"Lx(?P<Lx>\d+)"
        r"Ly(?P<Ly>\d+)"
        r"Ansatz(?P<Ansatz>\d+)"
        r"(?P<Mapping>.+?)Map"
        r"(?P<Boundary>.+)"
    )

    sim_pattern = re.compile(
        r"Rb(?P<Rb>-?\d+\.\d+)"
        r"Det(?P<Det>-?\d+\.\d+)"
        r"MR(?P<MR>-?\d+\.\d+)"
        r"chi(?P<chi>\d+)"
    )

    """
    Returns a list of dictionaries, one for each simulation.
    """
    root = Path(root)
    simulations = []

    for folder in root.iterdir():

        if not folder.is_dir():
            continue

        m = folder_pattern.match(folder.name)
        if m is None:
            continue

        folder_params = m.groupdict()
        folder_params["Lx"] = int(folder_params["Lx"])
        folder_params["Ly"] = int(folder_params["Ly"])
        folder_params["Ansatz"] = int(folder_params["Ansatz"])

        for sim in folder.iterdir():

            m = sim_pattern.match(sim.name)
            if m is None:
                continue

            sim_params = m.groupdict()

            # convert numeric values
            for key in ("Rb", "Det", "MR"):
                sim_params[key] = float(sim_params[key])
            sim_params["chi"] = int(sim_params["chi"])
            
            dict_p = {
                "L" : [folder_params["Lx"], folder_params["Ly"]],
                "detuning" : sim_params["Det"],
                "Rb" : sim_params["Rb"],
                "folder" : folder.name
            }
            
            dict_sim_p = {
                "map_type" : folder_params["Mapping"]+"Map",
                "Ansatz" : folder_params["Ansatz"],
                "MR" : sim_params["MR"],
                "chi" : sim_params["chi"]
            }
            
            if folder_params["Boundary"] == "obc":
                dict_sim_p["has_obc"] = [True,True]
            else : dict_sim_p["has_obc"] = [False,False]

            simulations.append([dict_p, dict_sim_p])

    return simulations
