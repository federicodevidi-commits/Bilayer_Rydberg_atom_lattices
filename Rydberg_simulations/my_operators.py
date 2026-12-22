from qtealeaves.operators import TNOperators
import numpy as np

class MyOperators(TNOperators):
    """
    Operators defined for a 4-level system, e.g., targeting Rydberg
    systems with two low-energy states, one Rydberg state |r>, and
    one additional state |d> allowing a decay from |r> to |d>.

    **Arguments**

    folder_operators : str, optional
        The name of the subfolder inside the input folder, where
        we store operators.
        Default to ``4levels``

    **Details**

    The following operators are defined: ``n0``, ``n1``, ``nr``, ``nd``,
    ``sx01``, and ``sx1r``. The identity ``id`` is defined as well.
    """

    def __init__(self):
        super().__init__()

        self["id"] = np.eye(4)

        self["nz_up"] = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        )
        
        self["nz_down"] = np.array(
            [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]
        )
        
        self["sx_up"] = np.array(
            [[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]]
        )
        
        self["sx_down"] = np.array(
            [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]
        )
        
        self["sp_up"] = np.array(
            [[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]]
        )
        
        self["sp_down"] = np.array(
            [[0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]]
        )

        self["sm_up"] = np.array(
            [[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]]
        )
        
        self["sm_down"] = np.array(
            [[0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]]
        )

        self["nz_nz_prod"] = np.array(
            [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        )

        self["sx_sx_sum"]=self["sx_up"]+self["sx_down"]
        self["nz_nz_sum"]=self["nz_up"]+self["nz_down"]
        self["spu_smd_prod"] = self["sp_up"] @ self["sm_down"]
        self["nu_nd_prod"]= self["nz_up"] @ self["nz_down"]
        
