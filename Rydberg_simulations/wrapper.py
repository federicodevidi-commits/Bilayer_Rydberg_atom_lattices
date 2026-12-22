#
#SimManager class, launches simulations and organises the files containing the observables
#

import os
# sim_p : MR, chi, Ansatz, has_obc
class SimManager:

    @staticmethod
    def run(sim_cls, params, sim_p, obs_list, folder0):
        sc = sim_cls(folder0)
        if sim_p["store_checkpoints"]==True: 
            sc.run_simulation(params, sim_p, obs_list)
            return 
        if SimManager.is_already_simulated(sim_cls, params, sim_p, folder0):
            return
        
        sc.run_simulation(params, sim_p, obs_list)

    @staticmethod
    def obs_dct(sim_cls, params, sim_p, obs_list, folder0):
        sc = sim_cls(folder0)
        return sc.get_observable_dictionary(params, sim_p, obs_list, folder0)

    @staticmethod
    def is_already_simulated(sim_cls, params, sim_p, folder0):
        sc=sim_cls(folder0)
        # Construct the path exactly how the simulation class does
        path = os.path.join(sc.folder_name, sc.get_file_name(params, sim_p))
        return os.path.exists(path)

    @staticmethod
    def all_sims_with_param(sim_cls,sim_p, params):
        sc=sim_cls(folder0)
        list1 = sc.fetch_sims(sim_p, params)
        return list1
    
    @staticmethod
    def sim_name(sim_cls, params, sim_p, folder0):
        sc=sim_cls()
        name = sc.folder_name+"/"+folder0+"/"+sc.get_file_name(params, sim_p)
        return name
