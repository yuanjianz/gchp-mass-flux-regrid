from abc import ABC, abstractmethod
from typing import Dict, Any
from config import SimConfig
from grid import GridManager
from ndsl import CubedSphereCommunicator


class VariableStrategy(ABC):
    """
    Abstract Base Class for variable-specific strategies (e.g., FluxVariable, VectorVariable).
    """

    def __init__(self, var: str, regrid_func):
        self.var = var
        self._regrid_func = regrid_func

    def __repr__(self) -> str:
        return f"VariableStrategy(var={self.var}, regrid_func={self._regrid_func.__name__})"

    def initialize(self, config: SimConfig):
        self.config = config

    def scatter(self, global_data, comm):
        return comm.scatter(global_data)

    def gather(self, local_data, comm):
        return comm.gather(local_data)

    @abstractmethod
    def regrid(
        self, data, grid_manager: GridManager, comm: CubedSphereCommunicator
    ) -> Dict[int, Any]:
        pass


# --- Concrete Implementations ---


class FluxStrategy(VariableStrategy):
    """
    Handler for Mass Flux variables (MFXC, MFYC).
    """

    def __init__(self, var: str, regrid_func):
        super().__init__(var, regrid_func)

    def regrid(
        self, data, grid_manager: GridManager, comm: CubedSphereCommunicator
    ) -> Dict[int, Any]:
        # Scatter global data to local data on compute nodes
        local_data = self.scatter(data, comm)

        results = {}
        # Iterate over target resolutions stored in GridManager
        for reso in self.config.target_resos:
            factor = 180 // reso

            # Call the specific Flux regrid function
            regridded = self._regrid_func(
                local_data,
                grid_manager.get_factory(reso),  # Out Factory
                factor,
            )

            # Gather results back to Compute Root
            results[reso] = self.gather(regridded, comm)
        return results


class VectorStrategy(VariableStrategy):
    """
    Handler for Vector variables (CX, CY).
    """

    def __init__(self, var: str, regrid_func):
        super().__init__(var, regrid_func)

    def regrid(
        self, data, grid_manager: GridManager, comm: CubedSphereCommunicator
    ) -> Dict[int, Any]:
        # Scatter global data to local data on compute nodes
        local_data = self.scatter(data, comm)

        results = {}
        for reso in self.config.target_resos:
            factor = 180 // reso

            # Vector regridding needs Source Grid (C180) and Dest Grid
            regridded = self._regrid_func(
                local_data,
                grid_manager.get_grid_data(180),  # Source GridData
                grid_manager.get_grid_data(reso),  # Dest GridData
                grid_manager.get_factory(reso),  # Dest Factory
                factor,
            )

            # Gather results back to Compute Root
            results[reso] = self.gather(regridded, comm)
        return results
