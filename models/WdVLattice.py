
"""
Setup of the Hamiltonian of a 1d lattice of Rydberg atoms interacting via VdW.
"""

import sys
import math
import numpy as np
import torch as to
sys.path.insert(0,"py_api_quantum_tea_leaves")

import my_simulations
from my_simulations.my_operators import MyOperators
import qtealeaves
from qtealeaves import modeling, operators
sys.path.insert(0,"py_api_quantum_red_tea")



#__all__ = ["get_VdW_1d"]

def get_VdW_1d(sim_p):
    """
    Return the the model of a 1d lattice of rydberg atoms interacting via VdW forces, 
    that are truncated at a certain multiple of the lattice cell dimension.

    **Arguments**

    has_obc : bool or list of bools, optional
        Defines the boundary condition. Default to True
    MR int
        Maximum radius to account for the interactions

    **Returns**

    model : instance of :class:`QuantumModel`
        Contains the Hamiltonian of the system.

    VdW_ops : instance of :class:`TNOperators`
        Contains the operators required for the Hamiltonian of the Rydberg atoms interacting Via VdW in 1d.
    """  

    MR =  sim_p["MR"] 
    has_obc = sim_p["has_obc"]

    model = modeling.QuantumModel(1, "L")
    model += modeling.LocalTerm(operator="sx", strength="f", prefactor=+1)
    model += modeling.LocalTerm(operator="n", strength="detuning", prefactor=-1)
 
    #definition of the couplings at different lattiec distances
    for i in range(0,MR):
        strength_label= "V"+ str(i)
        model += modeling.TwoBodyTerm1D(operators=["n", "n"], shift=i+1, strength=strength_label, prefactor=+1, has_obc=has_obc)

    #Van der Waals operators 
    VdW_ops = operators.TNSpin12Operators()
    return VdW_ops, model
    
    
def get_VdW_2d(sim_p):
    """
    Return the the model of a 1d lattice of rydberg atoms interacting via VdW forces, 
    that are truncated at a certain multiple of the lattice cell dimension.

    **Arguments**

    has_obc : bool or list of bools, optional
        Defines the boundary condition. Default to True
    MR int
        Maximum radius to account for the interactions

    **Returns**

    model : instance of :class:`QuantumModel`
        Contains the Hamiltonian of the system.

    VdW_ops : instance of :class:`TNOperators`
        Contains the operators required for the Hamiltonian of the Rydberg atoms interacting via VdW in 2d.
    """  
    MR =  sim_p["MR"] 
    has_obc = sim_p["has_obc"]
    map_type = sim_p["map_type"]

    model = modeling.QuantumModel(2, "L",map_type=map_type)
    model += modeling.LocalTerm(operator="sx", strength="f", prefactor=+1)
    model += modeling.LocalTerm(operator="n", strength="detuning", prefactor=-1)
    
    #definition of the couplings at different lattiec distances
    for i in range(0,math.ceil(MR)):
        for j in range(0, i+1):
            r_int=np.sqrt((i)**2+(j)**2)
            
            if r_int < (MR+0.01) and r_int > 0.5 :
                strength_label = "V"+ str(i)+str(j)
                model += modeling.TwoBodyTerm2D(operators=["n", "n"], shift=[i,j], strength=strength_label, prefactor=+1, has_obc=has_obc, isotropy_xyz=True)
                
    #Van der Waals operators 
    VdW_ops = operators.TNSpin12Operators()
    return VdW_ops, model
    

"""
def get_VdW_Bilayer(sim_p,params):
    has_obs = sim_p["has_obc"]
    MR = sim_p["MR"]
    shift = params["shift"]
    dx=shift[0]
    dy=shift[1]
    dz=shift[2]
    map_type = sim_p["map_type"]

    model = modeling.QuantumModel(2, "L",map_type=map_type)
    model += modeling.LocalTerm(operator="sx_sx_sum", strength="f", prefactor=1)
    model += modeling.LocalTerm(operator="nz_nz_sum", strength="detuning", prefactor=-1)
    model += modeling.LocalTerm(operator="nz_nz_prod", strength="loc_int", prefactor=1)
    
    for i in range(0,math.ceil(MR)):
        for j in range(0, i+1):
            r_int=np.sqrt((i)**2+(j)**2)
            
            if r_int < (MR+0.01) and r_int > 0.5 :
                strength_label = "V"+ str(i)+str(j)+"_uu"
                model += modeling.TwoBodyTerm2D(operators=["nz_up", "nz_up"], shift=[i,j], strength=strength_label, prefactor=+1, has_obc=has_obs, isotropy_xyz=True)
    

    for i in range(0,math.ceil(MR)):
        for j in range(0, i+1):
            r_int=np.sqrt((i)**2+(j)**2)
            
            if r_int < (MR+0.01) and r_int > 0.5 :
                strength_label = "V"+ str(i)+str(j)+"_dd"
                model += modeling.TwoBodyTerm2D(operators=["nz_down", "nz_down"], shift=[i,j], strength=strength_label, prefactor=+1, has_obc=has_obs, isotropy_xyz=True)
              

    for i in range(0,math.ceil(MR)):
        for j in range(-math.ceil(MR), math.ceil(MR)+1):
            if not ( (j<0 or j==0) and i==0):
                r_int=np.sqrt((i+dx)**2+(j+dy)**2+ dz**2)

                if r_int < (MR+0.01) :
                    strength_label = "V"+ str(i)+str(j)+"_du"
                    model += modeling.TwoBodyTerm2D(operators=["nz_down", "nz_up"], shift=[i,j], strength=strength_label, prefactor=+1, has_obc=has_obs,isotropy_xyz=False)
                   

    for i in range(0,math.ceil(MR)):
        for j in range(-math.ceil(MR), math.ceil(MR)+1):
            if not ( (j<0 or j==0) and i==0):
                r_int=np.sqrt((i-dx)**2+(j-dy)**2+ dz**2)
                
                if r_int < (MR+0.01):
                    strength_label = "V"+ str(i)+str(j)+"_ud"
                    model += modeling.TwoBodyTerm2D(operators=["nz_up", "nz_down"], shift=[i,j], strength=strength_label, prefactor=+1, has_obc=has_obs,isotropy_xyz=False)

    VdW_ops = MyOperators()
    return VdW_ops, model
"""


def get_VdW_Bilayer(sim_p,params):

    has_obc = sim_p["has_obc"]
    MR = sim_p["MR"]
    shift = params["shift"]
    dx=shift[0]
    dy=shift[1]
    dz=shift[2]
    map_type = sim_p["map_type"]
    L1=params["L"]
    model = modeling.QuantumModel(2, "L",map_type=map_type)
    model += modeling.LocalTerm(operator="sx_sx_sum", strength="f", prefactor=1)
    model += modeling.LocalTerm(operator="nz_nz_sum", strength="detuning", prefactor=-1)
    model += modeling.LocalTerm(operator="nz_nz_prod", strength="loc_int", prefactor=1)
    
    for i in range(0,math.ceil(MR)):
        for j in range(-math.ceil(MR), math.ceil(MR)+1):
            if not ( (j<0 or j==0) and i==0):
                r_int=np.sqrt(i**2+j**2)
                i_min=min(i,L1[0]-i)
                j_min=min(abs(j),L1[1]-abs(j))
                r_min=np.sqrt(i_min**2+j_min**2)

                if r_int>r_min+0.0001: continue
                
                if r_int < (MR+0.01) and r_int > 0.5 :
                    strength_label = "V"+ str(i)+str(j)+"_uu"
                    #print(i,j,r_min,r_int,strength_label)
                    model += modeling.TwoBodyTerm2D(operators=["nz_up", "nz_up"], shift=[i,j],\
                                                 strength=strength_label, prefactor=+1, has_obc=has_obc, isotropy_xyz=False)
    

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
                    model += modeling.TwoBodyTerm2D(operators=["nz_down", "nz_down"], shift=[i,j],\
                                                 strength=strength_label, prefactor=+1, has_obc=has_obc, isotropy_xyz=False)
              

    for i in range(0,math.ceil(MR)):
        for j in range(-math.ceil(MR), math.ceil(MR)+1):
            if not ( (j<0 or j==0) and i==0):
                r_int=np.sqrt((i+dx)**2+(j+dy)**2+ dz**2)
                i_min=min(i+dx,L1[0]-(i+dx))
                j_min=min(abs(j+dy),L1[1]-abs(j+dy))
                r_min=np.sqrt(i_min**2+j_min**2+dz**2)
                
                if r_int>r_min+0.0001: continue
                
                if r_int < (MR+0.01) :
                    strength_label = "V"+ str(i)+str(j)+"_du"
                    model += modeling.TwoBodyTerm2D(operators=["nz_down", "nz_up"], shift=[i,j],\
                                                     strength=strength_label, prefactor=+1, has_obc=has_obc,isotropy_xyz=False)
                   
    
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
                    model += modeling.TwoBodyTerm2D(operators=["nz_up", "nz_down"], shift=[i,j],\
                                                     strength=strength_label, prefactor=+1, has_obc=has_obc,isotropy_xyz=False)
    
    VdW_ops = MyOperators()
    return VdW_ops, model
