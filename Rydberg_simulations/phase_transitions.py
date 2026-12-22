import numpy as np
from my_simulations.simulationBilayer import VdWBilayer
from my_simulations.simulation2D import VdW2D
from my_simulations.simulation1D import VdW1D

Disordered_Z2 = {
    "p_list": [
        {
            "L": L,
            "detuning": d,
            "Rb": 1.15,
            "shift": [0, 0, 1],
        }
        for L in [[6, 6]]
        for d in np.linspace(0.5, 5, 10)
    ],

    "sim_p_list": [
        {
            "Ansatz": 5,
            "has_obc": [False, False],
            "MR": 2 * np.sqrt(2),
            "chi": chi,
            "nthreads": 5
        }
        for chi in [3, 4]
    ],

    "transition_name": "Disordered_Z2",
    "cls": VdWBilayer,

    "var":{
        "pos" : "detuning",
        "idx" : None,
        "x_label" : "Detuning"
    },

    "lst" : ['density_u', 'density_d', 
             'sx_u', 'sx_d',
             'nu_nd', 'nu_nu', 'nd_nd',
             'spu_smd', 'spu_smu', 'spd_smd'
             'smu_spd',
             'bond_entropy',
             'M4', 'M2',
             ]
}


Z2_Z2p = {
    "p_list": [
        {
            "L": L,
            "detuning": 4.00,
            "Rb": 1.15,
            "shift": [0, 0, dz],
        }
        for L in [[6, 6]]
        for dz in np.array([0.5, 0.7, 0.9])
    ],

    "sim_p_list": [
        {
            "Ansatz": 5,
            "has_obc": [False, False],
            "MR": 2 * np.sqrt(2),
            "chi": chi,
            "nthreads": 5,
            "max_iter": 20,
        }
        for chi in [70,80,90]
    ],

    "transition_name": "Z2_Z2p",
    "cls": VdWBilayer,

    "var":{
        "pos" : "shift",
        "idx" : 2,
        "x_label" : "Interlayer spacing dz"
    },

    "lst" : ['density_u', 'density_d', 
             'sx_u', 'sx_d',
             'nu_nd', 'nu_nu', 'nd_nd',
             'spu_smd', 'spu_smu', 'spd_smd','spd_smu',
             'bond_entropy',
             'M4', 'M2'
             ]
}

Z2_Z4_Rb = {
    "p_list": [
        {
            "L": L,
            "detuning": 4.0,
            "Rb": Rb,
            "shift": [0, 0, 0.4],
        }
        for L in [[6, 6]]
        for Rb in np.linspace(1.5, 2.5, 5)
    ],

    "sim_p_list": [
        {
            "Ansatz": 5,
            "has_obc": [False, False],
            "MR": 2 * np.sqrt(2),
            "chi": chi,
            "nthreads": 5
        }
        for chi in [70]
    ],

    "transition_name": "Z2_Z4_Rb",
    "cls": VdWBilayer,
    

    "lst" : ['density_u', 'density_d', 
             'sx_u', 'sx_d',
             'nu_nd', 'nu_nu', 'nd_nd',
             'spu_smd', 'spu_smu', 'spd_smd','spd_smu',
             'bond_entropy',
             'M4', 'M2'
             ]
}

Z2p_Z3p = {
    "p_list": [
        {
            "L": L,
            "detuning": 4.00,
            "Rb": Rb,
            "shift": [0, 0, 0.4],
        }
        for L in [[8, 8]]
        for Rb in np.array([1.50, 1.55, 1.60, 1.65, 1.70])
    ],

    "sim_p_list": [
        {
            "Ansatz": 5,
            "has_obc": [False, False],
            "MR": 2 * np.sqrt(2),
            "chi": chi,
            "nthreads": 5,
            "max_iter": 40,
            #"tn_bk" : tensor_backend
        }
        for chi in [70]
    ],

    "transition_name": "Z2p_Z3p",
    "cls": VdWBilayer,
    "var":{
        "pos" : "Rb",
        "idx" : None,
        "x_label" : "Blockade radius"
    },

    "lst" : [
             'state'
            ]
}

Disordered_Z2_2D = {
    "p_list": [
        {
            "L": L,
            "detuning": d,
            "Rb": 1.15,
        }
        for L in [[6,6],[8,8],[10, 10]]
        for d in np.array([0.75, 0.80, 0.90, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25])
    ],

    "sim_p_list": [
        {
            "Ansatz": 5,
            "has_obc": [False, False],
            "MR": 2 * np.sqrt(2),
            "chi": chi,
            "nthreads": 5,
            "max_iter": 20,
        }
        for chi in [70]
    ],

    "var":{
        "pos" : "detuning",
        "idx" : None,
        "x_label" : "Detuning"
    },

    "transition_name": "Disordered_Z2_2D",
    "cls": VdW2D,

    "lst" : ['nn',
             'sp',
             'sm',
             'sx',
             'n_n', 'sp_sm',
             'bond_entropy',
             'M4', 'M2',
             ]
}


Z2p_shift = {
    "p_list": [
        {
            "L": L,
            "detuning": 4.00,
            "Rb": 1.15,
            "shift": [sh, sh, 0.2],
        }
        for L in [[8, 8]]
        for sh in np.linspace(0.05,0.5,10)
    ],

    "sim_p_list": [
        {
            "Ansatz": 5,
            "has_obc": [False, False],
            "MR": 2 * np.sqrt(2),
            "chi": chi,
            "nthreads": 5,
            "max_iter": 40,
        }
        for chi in [70,85]
    ],

    "transition_name": "Z2p_shift_1",
    "cls": VdWBilayer,
    "var":{
        "pos" : "shift",
        "idx" : 0,
        "x_label" : "Shift dx=dy"
    },
    "lst" : [
             'state'
            ]
}

Disordered_Z2_1D = {
    "p_list": [
        {
            "L": L,
            "detuning": d,
            "Rb": 1.15,
        }
        for L in [[14],[16]]
        for d in np.linspace(-2,3,11)
    ],

    "sim_p_list": [
        {
            "Ansatz": 6,
            "has_obc": False,
            "MR": 2 * np.sqrt(2),
            "chi": chi,
            "nthreads": 5,
            "max_iter": 50,
        }
        for chi in [20]
    ],

    "transition_name": "Disordered_Z2_1D",
    "cls": VdW1D,
    "var":{
            "pos" : "detuning",
            "idx" : None,
            "x_label" : "Detuning"
        },

    "lst" : [
        'nz',
        'n_n','sz_sz',
        'bond_entropy',
        'M4','M2'
             ]
}
