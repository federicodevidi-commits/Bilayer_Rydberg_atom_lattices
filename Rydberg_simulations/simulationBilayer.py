#
#Wrapper that encloses the simulation of a one dimensional chain of Rydberg atoms with TTN
#

import qtealeaves
from qtealeaves import modeling
from models import WdVLattice
from qtealeaves import observables
from qtealeaves import convergence_parameters
from qtealeaves import QuantumGreenTeaSimulation

from pathlib import Path
import re

import numpy as np
import math


class VdWBilayer():
 def __init__(self,folder0=None):
    if folder0 == None:
       self.folder_name = "/shared/home/devidi/BilayerWdV"
    else: self.folder_name = "/shared/home/devidi/BilayerWdV"+"/" + folder0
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
    shift=params["shift"]
    dx=shift[0]
    dy=shift[1]
    dz=shift[2]

    Ansatz = sim_p["Ansatz"]
    map_type = sim_p["map_type"]
    MR = sim_p["MR"] 
    chi = int(sim_p["chi"])
    
    second_folder_name=f"Lx{Lx}"+f"Ly{Ly}"+f"Ansatz{Ansatz}"+map_type

    if has_obc[0]:
      second_folder_name += "obc"
    else:
      second_folder_name += "pbc"

    file_name= f"dx{dx:.2f}"+f"dy{dy:.2f}"+f"dz{dz:.2f}"+f"Rb{Rb:.2f}"+f"Det{Det:.2f}"+f"MR{MR:.2f}"f"chi{chi}"
    if "Quenches" in params: file_name = file_name + "Quench"
    return f"{second_folder_name}/{file_name}"

 def run_simulation(self, params, sim_p, obs_list):
    """
    run_simulaton(params, MR, chi)
      function that runs a simulation
    """ 
    delete_existing_folder = not sim_p["store_checkpoints"]    
    simulation = self.get_simulation(params, sim_p, obs_list)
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
   
    ops, model = WdVLattice.get_VdW_Bilayer(sim_p, params)
    Rb=params["Rb"]
    params["f"]=0.5
    shift=params["shift"]
    dx = shift[0]
    dy = shift[1]
    dz = shift[2]
    L1=params["L"]
    params["loc_int"] = Rb**6/(dx**2+dy**2+dz**2)**3
    #insert the values of the VdW interactions
    for i in range(0,math.ceil(MR)):
        for j in range(-math.ceil(MR), math.ceil(MR)+1):
            if not ( (j<0 or j==0) and i==0):
                r_int=np.sqrt(i**2+j**2)
                i_min=min(i,L1[0]-i)
                j_min=min(abs(j),L1[1]-abs(j))
                r_min=np.sqrt(i_min**2+j_min**2)
                if r_int>r_min+0.0001: 
                    continue
                
                if r_int < (MR+0.01) and r_int > 0.5 :
                    strength_label = "V"+ str(i)+str(j)+"_uu"
                    value = (Rb)**6 / (r_int**6)
                    params[strength_label] = value

    for i in range(0,math.ceil(MR)):
        for j in range(-math.ceil(MR), math.ceil(MR)+1):
            if not ( (j<0 or j==0) and i==0):
                r_int=np.sqrt(i**2+j**2)
                i_min=min(i,L1[0]-i)
                j_min=min(abs(j),L1[1]-abs(j))
                r_min=np.sqrt(i_min**2+j_min**2)
                if r_int>r_min+0.0001: continue

                if r_int < (MR+0.01) and r_int > 0.5 :
                    strength_label = "V"+ str(i)+str(j)+"_dd"
                    value = (Rb)**6 / (r_int**6)
                    params[strength_label] = value
              

    for i in range(0,math.ceil(MR)):
        for j in range(-math.ceil(MR), math.ceil(MR)+1):
            if not ( (j<0 or j==0) and i==0):
                r_int=np.sqrt((i+dx)**2+(j+dy)**2+ dz**2)
                i_min=min(i+dx,L1[0]-(i+dx))
                j_min=min(abs(j+dy),L1[1]-abs(j+dy))
                r_min=np.sqrt(i_min**2+j_min**2+dz**2)
                if r_int>r_min+0.0001: 
                    print(i,j,r_int,r_min)
                    continue
                
                if r_int < (MR+0.01) :
                    strength_label = "V"+ str(i)+str(j)+"_du"
                    value = (Rb)**6 / (r_int**6)
                    params[strength_label] = value
                   
    
    for i in range(0,math.ceil(MR)):
        for j in range(-math.ceil(MR), math.ceil(MR)+1):
            if not ( (j<0 or j==0) and i==0):
                r_int=np.sqrt((i-dx)**2+(j-dy)**2+ dz**2)
                i_min=min(i-dx,L1[0]-(i-dx))
                j_min=min(abs(j-dy),L1[1]-abs(j-dy))
                r_min=np.sqrt(i_min**2+j_min**2+dz**2)
                if r_int>r_min+0.0001: continue

                if r_int < (MR+0.01):
                    strength_label = "V"+ str(i)+str(j)+"_ud"
                    value = (Rb)**6 / (r_int**6)
                    params[strength_label] = value
    
    
    conv_params = convergence_parameters.TNConvergenceParameters(
        max_iter=max_iter,                         # max number of sweeps
        max_bond_dimension=chi,              # max bond dimension
        cut_ratio=1e-12,                    # the (relative) threshold for cutting the singular values
        statics_method=1,
        #arnoldi_maxiter=16,
        data_type="D",                    # the method used for the ground state search: single- or two- tensor update, or imaginary time evolution.
        device = tn_bk.device
	)
    
    #the file is saved under "folder_name/file_name"
    file_name=self.get_file_name(params, sim_p)

    Ansatz = sim_p["Ansatz"]
    
    for ob in obs_list:
       self.obs += ob

    if "store_checkpoints" in sim_p:
        store_checkpoints = sim_p["store_checkpoints"]
    else: store_checkpoints = False

    
    simulation = QuantumGreenTeaSimulation(
            model=model,
            operators=ops,
            convergence=conv_params,
            observables=self.obs,
            tn_type=Ansatz,                  #5 : TTN, 6 : MPS
            store_checkpoints=store_checkpoints,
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
        r"dx(?P<dx>-?\d+\.\d+)"
        r"dy(?P<dy>-?\d+\.\d+)"
        r"dz(?P<dz>-?\d+\.\d+)"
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
            for key in ("dx", "dy", "dz", "Rb", "Det", "MR"):
                sim_params[key] = float(sim_params[key])
            sim_params["chi"] = int(sim_params["chi"])
            
            dict_p = {
                "L" : [folder_params["Lx"], folder_params["Ly"]],
                "detuning" : sim_params["Det"],
                "Rb" : sim_params["Rb"],
                "shift" : [sim_params["dx"],sim_params["dy"],sim_params["dz"]],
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
