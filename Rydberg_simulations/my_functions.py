#functions for the thesis
from my_simulations.wrapper import SimManager
import numpy as np
from qtealeaves.tooling.mapping import GeneralizedHilbertCurveMap
from qtealeaves import observables
from qtealeaves.observables import generic_mpo
from scipy.special import comb
from qtealeaves import operators
from qtealeaves.operators import TNOperators
from qtealeaves.mpos import DenseMPO, DenseMPOList, MPOSite

from qtealeaves.tensors import QteaTensor
from typing import Iterator

import torch as to
from qredtea.torchapi import QteaTorchTensor
from my_simulations.my_operators import MyOperators

from concurrent.futures import ProcessPoolExecutor
import os
import contextlib

"""
Function to evaluate the structure factor in 2 dimensions
"""

def StrFactor(corr_back, L, K):

    X=np.zeros([L[0],L[0]])
    for i in range(L[0]):
        for j in range(L[0]):
            X[i,j] = (i-j)
    Y=np.zeros([L[0],L[0]])

    for i in range(L[1]):
        for j in range(L[1]):
            Y[i,j] = (i-j)

    Ktot = K[0] * X[:, :, None, None] + K[1] * Y[None, None, :, :]
    F=np.exp(1j * Ktot)
    S= np.sum(F * corr_back)/(L[0]**2*L[1]**2)

    return S



def ran_xy(L):
        i=0
        coord=[]
        coord1=[]
        multiplicity=[]
        
        # 1. Generate 4 unique random coordinate tuples
        while i < 4:
            x = random.randint(0, L[0] - 1)
            y = random.randint(0, L[1] - 1)
            position = (x, y)
            if position not in coord:
                coord.append(position)
                multiplicity.append(1)

            else:
                for n,pos in enumerate(coord):
                    if position == pos:
                        multiplicity[n] += 1
            
            i = i+1 

        for m,mul in enumerate(multiplicity):
                if mul%2==1 : coord1.append(coord[m])

        return coord1


"""
Function to determine the Fourth momnent of the staggered magnetization
"""
import random
def M4_sample(n_values, params, sim_p, obs_list):
    mapping=sim_p["map_type"]
    L=params["L"]
    elem0 = 0
    elem2_even = []
    elem4_even = []
    elem2_odd = []
    elem4_odd = []
    
    str1="_"+str(n_values)

    for i in range(n_values):
        el = ran_xy(L)
        sm=0
        for tup in el:
            sm += tup[0]+tup[1]

        if len(el)==4 and sm%2==1:
            elem4_odd.append(el)
        if len(el)==2 and sm%2==1:
            elem2_odd.append(el)

        if len(el)==4 and sm%2==0:
            elem4_even.append(el)
        if len(el)==2 and sm%2==0:
            elem2_even.append(el)

        if len(el)==0:
            elem0 += 1

    if len(elem2_even) > 0:
        obs_list.append(observables.CustomCorrelation(name="s42_ev"+str1, operators=["sz","sz"], site_indices=elem2_even, dim=2, mapping=mapping, lattice=L))
    if len(elem4_even) > 0:
        obs_list.append(observables.CustomCorrelation(name="s4_ev"+str1, operators=["sz","sz","sz","sz"], site_indices=elem4_even, dim=2, mapping=mapping, lattice=L))
    if len(elem2_odd) > 0:    
        obs_list.append(observables.CustomCorrelation(name="s42_odd"+str1, operators=["sz","sz"], site_indices=elem2_odd, dim=2, mapping=mapping, lattice=L))
    if len(elem4_odd) > 0:
        obs_list.append(observables.CustomCorrelation(name="s4_odd"+str1, operators=["sz","sz","sz","sz"], site_indices=elem4_odd, dim=2, mapping=mapping, lattice=L))


#---------------------------------------------------------------------------------
# Iterators to create the fourth and second moment observables of ty generic_mpo
#---------------------------------------------------------------------------------

def M4_Iterator(params: dict, operators: operators.TN4levelsOperators) -> Iterator[DenseMPOList]:

    print("top_yelding", flush=True)
    # 1. Pull site-dependent parameters if needed (e.g., system size L)
    L = params["L"] 
    L=L[0]*L[1]
    # 2. Get your physical operators from the library's operator manager
   
    Id = to.eye(4, dtype=to.complex128)
    sz = to.tensor([[0, 0, 0, 0], [0, 2, 0, 0], [0, 0, -2, 0], [0, 0, 0, 0]], dtype=to.complex128)
    zr = to.zeros((4, 4), dtype=to.complex128)

    


    sz2 = sz @ sz
    sz3 = sz @ sz @ sz
    sz4 = sz @ sz @ sz @ sz

    # 2. Build the 5x5 grid of 2x2 matrices as a nested list
    block_list_even = [
        [Id, zr, zr, zr, zr],
        [sz, Id, zr, zr, zr],
        [sz2, sz, Id, zr, zr],
        [sz3, sz2, sz, Id, zr],
        [sz4, sz3, sz2, sz, Id]
    ]

    block_list_odd = [
        [Id, zr, zr, zr, zr],
        [-1*sz, Id, zr, zr, zr],
        [sz2, -1*sz, Id, zr, zr],
        [-1*sz3, sz2, -1*sz, Id, zr],
        [sz4, -1*sz3, sz2, -1*sz, Id]
    ]

    for i in range(5):
        for j in range(i):
            block_list_even[i][j] = block_list_even[i][j] * comb(i, j)

    for i in range(5):
        for j in range(i):
            block_list_odd[i][j] = block_list_odd[i][j] * comb(i, j)


    W_c_even = to.stack(
        [to.stack(row, dim=0) for row in block_list_even],
        dim=0
    )
    W_c_odd = to.stack(
        [to.stack(row, dim=0) for row in block_list_odd],
        dim=0
    )
   

    W_1_list = [sz4, 4*sz3, 6*sz2, 4*sz, Id]
    
    W_1 = to.stack(W_1_list, dim=0).unsqueeze(0) 
    
    W_L_list = [[Id], [-sz], [sz2], [-sz3], [sz4]]
    
    W_L = to.stack(
        [to.stack(row, dim=0) for row in W_L_list],
        dim=0
    )

    print("assigningQtens",flush=True)

    W_c_even_tensor=QteaTorchTensor.from_elem_array(W_c_even.permute(0, 2, 3, 1))
    W_c_odd_tensor=QteaTorchTensor.from_elem_array(W_c_odd.permute(0, 2, 3, 1))
    W_1_tensor=QteaTorchTensor.from_elem_array(W_1.permute(0, 2, 3, 1))
    W_L_tensor=QteaTorchTensor.from_elem_array(W_L.permute(0, 2, 3, 1))
    print("assignedQtens",flush=True)
    SitesList = []

    SitesList.append(MPOSite.from_operator(0,W_1_tensor))
    print("prefor",flush=True)
    for i in range(1,L-1):
        if np.mod(i,2):
            tmp = MPOSite.from_operator(i,W_c_odd_tensor)
        else:
            tmp = MPOSite.from_operator(i,W_c_even_tensor)

        SitesList.append(tmp)
    print("post_for",flush=True)
    SitesList.append(MPOSite.from_operator(L-1,W_L_tensor))
    
    BinderMPO = DenseMPO.from_tensor_list(SitesList)

    BinderList = DenseMPOList()
    BinderList.append(BinderMPO)
    print("yelding", flush=True)    
    yield BinderList

def M4_Iterator_2D(params: dict, operators: operators.TNOperators) -> Iterator[DenseMPOList]:

    print("top_yelding", flush=True)
    # 1. Pull site-dependent parameters if needed (e.g., system size L)
    L = params["L"]
    L=L[0]*L[1]
    # 2. Get your physical operators from the library's operator manager

    Id = to.eye(2, dtype=to.complex128)
    sz = to.tensor([[1, 0],[0, -1.0]], dtype=to.complex128)
    zr = to.zeros((2, 2), dtype=to.complex128)

    sz2 = sz @ sz
    sz3 = sz @ sz @ sz
    sz4 = sz @ sz @ sz @ sz

    # 2. Build the 5x5 grid of 2x2 matrices as a nested list
    block_list_even = [
        [Id, zr, zr, zr, zr],
        [sz, Id, zr, zr, zr],
        [sz2, sz, Id, zr, zr],
        [sz3, sz2, sz, Id, zr],
        [sz4, sz3, sz2, sz, Id]
    ]

    block_list_odd = [
        [Id, zr, zr, zr, zr],
        [-1*sz, Id, zr, zr, zr],
        [sz2, -1*sz, Id, zr, zr],
        [-1*sz3, sz2, -1*sz, Id, zr],
        [sz4, -1*sz3, sz2, -1*sz, Id]
    ]

    for i in range(5):
        for j in range(i):
            block_list_even[i][j] = block_list_even[i][j] * comb(i, j)

    for i in range(5):
        for j in range(i):
            block_list_odd[i][j] = block_list_odd[i][j] * comb(i, j)


    W_c_even = to.stack(
        [to.stack(row, dim=0) for row in block_list_even],
        dim=0
    )
    W_c_odd = to.stack(
        [to.stack(row, dim=0) for row in block_list_odd],
        dim=0
    )


    W_1_list = [sz4, 4*sz3, 6*sz2, 4*sz, Id]

    W_1 = to.stack(W_1_list, dim=0).unsqueeze(0)

    W_L_list = [[Id], [-sz], [sz2], [-sz3], [sz4]]

    W_L = to.stack(
        [to.stack(row, dim=0) for row in W_L_list],
        dim=0
    )

    print("assigningQtens",flush=True)

    W_c_even_tensor=QteaTorchTensor.from_elem_array(W_c_even.permute(0, 2, 3, 1))
    W_c_odd_tensor=QteaTorchTensor.from_elem_array(W_c_odd.permute(0, 2, 3, 1))
    W_1_tensor=QteaTorchTensor.from_elem_array(W_1.permute(0, 2, 3, 1))
    W_L_tensor=QteaTorchTensor.from_elem_array(W_L.permute(0, 2, 3, 1))
    print("assignedQtens",flush=True)
    SitesList = []

    SitesList.append(MPOSite.from_operator(0,W_1_tensor))
    print("prefor",flush=True)
    for i in range(1,L-1):
        if np.mod(i,2):
            tmp = MPOSite.from_operator(i,W_c_odd_tensor)
        else:
            tmp = MPOSite.from_operator(i,W_c_even_tensor)

        SitesList.append(tmp)
    print("post_for",flush=True)
    SitesList.append(MPOSite.from_operator(L-1,W_L_tensor))

    BinderMPO = DenseMPO.from_tensor_list(SitesList)

    BinderList = DenseMPOList()
    BinderList.append(BinderMPO)
    print("yelding", flush=True)
    yield BinderList


def M2_Iterator(params: dict, operators: operators.TN4levelsOperators) -> Iterator[DenseMPOList]:
   
    # 1. Pull site-dependent parameters if needed (e.g., system size L)
    L = params["L"] 
    L=L[0]*L[1]
    # 2. Get your physical operators from the library's operator manager
    Id = to.eye(4, dtype=to.complex128)
    sz = to.tensor([[0, 0, 0, 0], [0, 2, 0, 0], [0, 0, -2, 0], [0, 0, 0, 0]], dtype=to.complex128)
    sz_2 = sz @ sz
    zr = to.zeros((4, 4), dtype=to.complex128)
 
    # 2. Build the 5x5 grid of 2x2 matrices as a nested list
    block_list_even = [
        [Id, zr, zr],
        [sz, Id, zr],
        [sz_2, sz, Id]
    ]

    block_list_odd = [
        [Id, zr, zr],
        [-1*sz, Id, zr],
        [sz_2, -1*sz, Id],
    ]

    for i in range(3):
        for j in range(i):
            block_list_even[i][j] = block_list_even[i][j] * comb(i, j)

    for i in range(3):
        for j in range(i):
            block_list_odd[i][j] = block_list_odd[i][j] * comb(i, j)

    W_c_even = to.stack(
        [to.stack(row, dim=0) for row in block_list_even],
        dim=0
    )
    W_c_odd = to.stack(
        [to.stack(row, dim=0) for row in block_list_odd],
        dim=0
    )

   
    W_1_list = [sz_2, 2*sz, Id]


    W_1 = to.stack(W_1_list, dim=0).unsqueeze(0)         
    
    W_L_list = [[Id], [-sz], [sz_2]]

    W_L = to.stack(
        [to.stack(row, dim=0) for row in W_L_list],
        dim=0
    )

    W_c_even_tensor=QteaTorchTensor.from_elem_array(W_c_even.permute(0, 2, 3, 1))
    W_c_odd_tensor=QteaTorchTensor.from_elem_array(W_c_odd.permute(0, 2, 3, 1))
    W_1_tensor=QteaTorchTensor.from_elem_array(W_1.permute(0, 2, 3, 1))
    W_L_tensor=QteaTorchTensor.from_elem_array(W_L.permute(0, 2, 3, 1))
    
    SitesList = []

    SitesList.append(MPOSite.from_operator(0,W_1_tensor))

    for i in range(1,L-1):
        if np.mod(i,2):
            tmp = MPOSite.from_operator(i,W_c_odd_tensor)
        else:
            tmp = MPOSite.from_operator(i,W_c_even_tensor)

        SitesList.append(tmp)

    SitesList.append(MPOSite.from_operator(L-1,W_L_tensor))

    BinderMPO = DenseMPO.from_tensor_list(SitesList)

    BinderList = DenseMPOList()
    BinderList.append(BinderMPO)
    
    yield BinderList


def M2_Iterator_2D(params: dict, operators: operators.TNOperators) -> Iterator[DenseMPOList]:

    # 1. Pull site-dependent parameters if needed (e.g., system size L)
    L = params["L"]
    L=L[0]*L[1]
    # 2. Get your physical operators from the library's operator manager
    Id = to.eye(2, dtype=to.complex128)
    sz = to.tensor([[1, 0],[0, -1.0]], dtype=to.complex128)
    sz_2 = sz @ sz
    zr = to.zeros((2, 2), dtype=to.complex128)

    # 2. Build the 5x5 grid of 2x2 matrices as a nested list
    block_list_even = [
        [Id, zr, zr],
        [sz, Id, zr],
        [sz_2, sz, Id]
    ]

    block_list_odd = [
        [Id, zr, zr],
        [-1*sz, Id, zr],
        [sz_2, -1*sz, Id],
    ]

    for i in range(3):
        for j in range(i):
            block_list_even[i][j] = block_list_even[i][j] * comb(i, j)

    for i in range(3):
        for j in range(i):
            block_list_odd[i][j] = block_list_odd[i][j] * comb(i, j)

    W_c_even = to.stack(
        [to.stack(row, dim=0) for row in block_list_even],
        dim=0
    )
    W_c_odd = to.stack(
        [to.stack(row, dim=0) for row in block_list_odd],
        dim=0
    )


    W_1_list = [sz_2, 2*sz, Id]


    W_1 = to.stack(W_1_list, dim=0).unsqueeze(0)

    W_L_list = [[Id], [-sz], [sz_2]]

    W_L = to.stack(
        [to.stack(row, dim=0) for row in W_L_list],
        dim=0
    )

    W_c_even_tensor=QteaTorchTensor.from_elem_array(W_c_even.permute(0, 2, 3, 1))
    W_c_odd_tensor=QteaTorchTensor.from_elem_array(W_c_odd.permute(0, 2, 3, 1))
    W_1_tensor=QteaTorchTensor.from_elem_array(W_1.permute(0, 2, 3, 1))
    W_L_tensor=QteaTorchTensor.from_elem_array(W_L.permute(0, 2, 3, 1))

    SitesList = []

    SitesList.append(MPOSite.from_operator(0,W_1_tensor))

    for i in range(1,L-1):
        if np.mod(i,2):
            tmp = MPOSite.from_operator(i,W_c_odd_tensor)
        else:
            tmp = MPOSite.from_operator(i,W_c_even_tensor)

        SitesList.append(tmp)

    SitesList.append(MPOSite.from_operator(L-1,W_L_tensor))

    BinderMPO = DenseMPO.from_tensor_list(SitesList)

    BinderList = DenseMPOList()
    BinderList.append(BinderMPO)

    yield BinderList



    """
def M4_Iterator(params: dict, operators: operators.TN4levelsOperators) -> Iterator[DenseMPOList]:
   
    # 1. Pull site-dependent parameters if needed (e.g., system size L)
    L = params["L"] 
    L=L[0]*L[1]
    # 2. Get your physical operators from the library's operator manager
   
    Id = np.eye(4)
    sz = np.array([[0, 0, 0, 0], [0, 2, 0, 0], [0, 0, -2, 0], [0, 0, 0, 0]])
    zr = np.zeros((4, 4))


    # 2. Build the 5x5 grid of 2x2 matrices as a nested list
    block_list_even = [
        [Id, zr, zr, zr, zr],
        [sz, Id, zr, zr, zr],
        [Id, sz, Id, zr, zr],
        [sz, Id, sz, Id, zr],
        [Id, sz, Id, sz, Id]
    ]

    block_list_odd = [
        [Id, zr, zr, zr, zr],
        [-1*sz, Id, zr, zr, zr],
        [Id, -1*sz, Id, zr, zr],
        [-1*sz, Id, -1*sz, Id, zr],
        [Id, -1*sz, Id, -1*sz, Id]
    ]

    for i in range(5):
        for j in range(i):
            block_list_even[i][j] = block_list_even[i][j] * comb(i, j)

    for i in range(5):
        for j in range(i):
            block_list_odd[i][j] = block_list_odd[i][j] * comb(i, j)


    W_c_even = np.array(block_list_even)
    W_c_odd = np.array(block_list_odd)
   

    W_1_list = [Id, 4*sz, 6*Id, 4*sz, Id]
    
    W_1 = np.array(W_1_list)[np.newaxis, :, :, :] 
    
    W_L_list = [[Id], [-sz], [Id], [-sz], [Id]]
    
    W_L = np.array(W_L_list)
    print("assigningQtens",flush=True)
    W_c_even_tensor = QteaTensor([5, 4, 4, 5],ctrl='Z')

def M2_Iterator(params: dict, operators: operators.TN4levelsOperators) -> Iterator[DenseMPOList]:

    # 1. Pull site-dependent parameters if needed (e.g., system size L)
    L = params["L"] 
    L=L[0]*L[1]
    # 2. Get your physical operators from the library's operator manager
   
    Id = np.eye(4)
    sz = np.array([[0, 0, 0, 0], [0, 2, 0, 0], [0, 0, -2, 0], [0, 0, 0, 0]])
    zr = np.zeros((4, 4))

    # 2. Build the 5x5 grid of 2x2 matrices as a nested list
    block_list_even = [
        [Id, zr, zr],
        [sz, Id, zr],
        [Id, sz, Id]
    ]

    block_list_odd = [
        [Id, zr, zr],
        [-1*sz, Id, zr],
        [Id, -1*sz, Id],
    ]

    for i in range(3):
        for j in range(i):
            block_list_even[i][j] = block_list_even[i][j] * comb(i, j)

    for i in range(3):
        for j in range(i):
            block_list_odd[i][j] = block_list_odd[i][j] * comb(i, j)

    W_c_even = np.array(block_list_even)
    W_c_odd = np.array(block_list_odd)
   
    W_1_list = [Id, 2*sz, Id]
    
    W_1 = np.array(W_1_list)[np.newaxis, :, :, :] 
    
    W_L_list = [[Id], [-sz], [Id]]
    
    W_L = np.array(W_L_list)
    
    W_c_even_tensor = QteaTensor([3, 4, 4, 3],ctrl='Z')
    W_c_odd_tensor = QteaTensor([3, 4, 4, 3],ctrl='Z')
    W_1_tensor = QteaTensor([1, 4, 4, 3],ctrl='Z')
    W_L_tensor = QteaTensor([3, 4, 4, 1],ctrl='Z')

    W_c_even_tensor._elem = np.transpose(W_c_even, (0, 2, 3, 1))
    W_c_odd_tensor._elem = np.transpose(W_c_odd, (0, 2, 3, 1))
    W_1_tensor._elem = np.transpose(W_1, (0, 2, 3, 1))
    W_L_tensor._elem = np.transpose(W_L, (0, 2, 3, 1))
    
    SitesList = []

    SitesList.append(MPOSite.from_operator(0,W_1_tensor))

    for i in range(1,L-1):
        if np.mod(i,2):
            tmp = MPOSite.from_operator(i,W_c_odd_tensor)
        else:
            tmp = MPOSite.from_operator(i,W_c_even_tensor)

        SitesList.append(tmp)

    SitesList.append(MPOSite.from_operator(L-1,W_L_tensor))

    BinderMPO = DenseMPO.from_tensor_list(SitesList)

    BinderList = DenseMPOList()
    BinderList.append(BinderMPO)
    print("YeldingM2",flush=True)
    yield BinderList
"""
"""
def transition_obs(lst, state_name):
    obs_list=[]

    #density
    obs_list.append(observables.Local(name="density", operator="nz"))

    #spin ladder operators
    obs_list.append(observables.Local(name="sp", operator="splus"))
    obs_list.append(observables.Local(name="sm", operator="sminus"))
    obs_list.append(observables.Local(name="sx", operator="sx"))
    obs_list.append(observables.Correlation(name="n_n", operators=["nz", "nz"]))
    obs_list.append(observables.Correlation(name="sp_sm", operators=["splus", "sminus"]))

    #Von Neumann entropy
    obs_list.append(observables.BondEntropy())

    #Second and fourth moment
    obs_list.append(generic_mpo.GenericMPO("M4", M4_Iterator))
    obs_list.append(generic_mpo.GenericMPO("M2", M2_Iterator))

    obs_list1=[]
    for oo in lst:
        for oo1 in obs_list:
            name = oo1.name[0]
            if oo == name:
                print(name,flush=True)
                obs_list1.append(oo1)

    #state
    if 'state' in lst : obs_list1.append(observables.State2File(state_name, "U"))

    return obs_list1
"""

def transition_obs(lst, state_name, p, sim_p):
    obs_list=[]

    #density
    obs_list.append(observables.Local(name="density_u", operator="nz_up"))
    obs_list.append(observables.Local(name="density_d", operator="nz_down"))
    
    #spin ladder operators
    obs_list.append(observables.Local(name="spu", operator="sp_up"))
    obs_list.append(observables.Local(name="spd", operator="sp_down"))
    obs_list.append(observables.Local(name="smu", operator="sm_up"))
    obs_list.append(observables.Local(name="smd", operator="sm_down"))

    
    obs_list.append(observables.Local(name="sx_u", operator="sx_up"))
    obs_list.append(observables.Local(name="sx_d", operator="sx_down"))

    batch_size=7

    #density density correlators
    obs_list.append(observables.Correlation(name="nu_nd", operators=["nz_up", "nz_down"], batch_size=batch_size))
    obs_list.append(observables.Correlation(name="nu_nu", operators=["nz_up", "nz_up"], batch_size=batch_size))
    obs_list.append(observables.Correlation(name="nd_nd", operators=["nz_down", "nz_down"], batch_size=batch_size))

    #flip-flop correlators
    obs_list.append(observables.Correlation(name="spu_smd", operators=["sp_up", "sm_down"], batch_size=batch_size))
    obs_list.append(observables.Correlation(name="spd_smu", operators=["sp_down", "sm_up"], batch_size=batch_size))
    obs_list.append(observables.Correlation(name="spu_smu", operators=["sp_up", "sm_up"], batch_size=batch_size))
    obs_list.append(observables.Correlation(name="spd_smd", operators=["sp_down", "sm_down"], batch_size=batch_size))

    #obs_list.append(observables.Correlation(name="smu_spd", operators=["sm_up", "sp_down"]))
    #obs_list.append(observables.Correlation(name="smd_spu", operators=["sm_down", "sp_up"]))
    #obs_list.append(observables.Correlation(name="smu_spu", operators=["sm_up", "sp_up"]))
    #obs_list.append(observables.Correlation(name="smd_spd", operators=["sm_down", "sp_down"]))

    #density
    obs_list.append(observables.Local(name="density", operator="n"))

    #spin ladder operators
    obs_list.append(observables.Local(name="sp", operator="splus"))
    obs_list.append(observables.Local(name="sm", operator="sminus"))
    obs_list.append(observables.Local(name="sx", operator="sx"))
    obs_list.append(observables.Local(name="sz", operator="sz"))
    obs_list.append(observables.Correlation(name="n_n", operators=["n", "n"], batch_size=batch_size))
    obs_list.append(observables.Correlation(name="sz_sz", operators=["sz", "sz"], batch_size=batch_size))   
    obs_list.append(observables.Correlation(name="sp_sm", operators=["splus", "sminus"], batch_size=batch_size))

    #Von Neumann entropy
    obs_list.append(observables.BondEntropy())

    #Second and fourth moment
    obs_list.append(generic_mpo.GenericMPO("M4", M4_Iterator))
    obs_list.append(generic_mpo.GenericMPO("M2", M2_Iterator))
    obs_list.append(generic_mpo.GenericMPO("M4_2D", M4_Iterator_2D))
    obs_list.append(generic_mpo.GenericMPO("M2_2D", M2_Iterator_2D))

    obs_list1=[]
    for oo in lst:
        for oo1 in obs_list:
            name = oo1.name[0]
            if oo == name:
                print(name,flush=True)
                obs_list1.append(oo1)

    #state
    if 'state' in lst : 
        obs_list1.append(observables.State2File(state_name, "U"))
        print("state",flush=True)
    
    return obs_list1

def phase_transition(phs_tr_dct):
    lst=phs_tr_dct["lst"]
    cls=phs_tr_dct["cls"]
    folder0 = phs_tr_dct["transition_name"]
        
    Simulation=SimManager()
    for p in phs_tr_dct["p_list"]:
        for sim_p in phs_tr_dct["sim_p_list"]:
            if p["L"]==[8,8]: sim_p["map_type"] = "HilbertCurveMap"
            else : sim_p["map_type"] = "GeneralizedHilbertCurveMap"
                                                                            
            state_name = Simulation.sim_name(cls, p, sim_p, folder0=folder0)
            obs_list=transition_obs(lst, state_name, p=p, sim_p=sim_p)
            Simulation.run(cls, p, sim_p, obs_list, folder0=folder0)
            


def multi_thr_phase_transition(task):
    phs_tr=task
    lst=phs_tr["lst"]
    cls=phs_tr["cls"]
    folder0 = phs_tr["transition_name"]
    
    Simulation=SimManager()
    p=phs_tr["p_list"]
    sim_p=phs_tr["sim_p_list"]
    if p["L"]==[8,8]: sim_p["map_type"] = "HilbertCurveMap"
    else : sim_p["map_type"] = "GeneralizedHilbertCurveMap"

    state_name = Simulation.sim_name(cls, p, sim_p, folder0=folder0)
    obs_list=transition_obs(lst, state_name, p, sim_p)
    log_dir = "/shared/home/devidi/out_log"
    os.makedirs(log_dir, exist_ok=True)
    chi = sim_p["chi"]
    dt = p["detuning"]
    Ln=p["L"][0]
    log_path = f"{log_dir}/chi{chi}_dt{dt:.2f}_L{Ln}.log"

    with open(log_path, "w") as f:
        with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):

            print(f"Running chi={chi}, dt={dt}, L={Ln}")

            Simulation.run(cls, p, sim_p, obs_list, folder0=folder0)
    
