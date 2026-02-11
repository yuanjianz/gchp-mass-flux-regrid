from context import RootGroup, ComputeGroup
from config import SimConfig
from grid import GridManager
from strategy import VariableStrategy
from typing import List


class ComputeEngine:
    def __init__(
        self,
        config: SimConfig,
        root_group: RootGroup,
        compute_group: ComputeGroup,
        grid_manager: GridManager,
        strategies: List[VariableStrategy],
        logger,
    ):
        self.config = config
        self.compute_group = compute_group
        self.cs_comm = compute_group.comm
        self.grids = grid_manager
        self.strategies = strategies
        self.is_root = compute_group.is_root
        if self.is_root:
            self.root_group = root_group
            self.root_comm = root_group.comm
        self.logger = logger

        if self.is_root:
            self.logger.info(
                f"Compute Engine initialized. Strategies: {self.strategies}"
            )

    def run(self, *args, **kwargs):

        for strategy in self.strategies:
            var = strategy.var
            tagid = self.config.var_tag(var)

            # 1. Receive Global Data (Compute Root only)
            global_data = self._receive_global_data(var, tagid)
            if self.is_root:
                self.logger.debug(
                    f"Received global data for variable '{var}' with tag {tagid}."
                )

            # 2. Regrid Data (Scatter, Regrid, Gather)
            results_dict = strategy.regrid(global_data, self.grids, self.cs_comm)
            if self.is_root:
                self.logger.debug(
                    f"Completed regridding for variable '{var}'. Results ready for dispatch."
                )

            # 3. Dispatch Results to Output Servers (Compute Root only)
            if self.is_root:
                self._dispatch_results(results_dict, tagid)
                self.logger.debug(
                    f"Dispatched regridded results for variable '{var}' to output servers with tag {tagid}."
                )

    def _receive_global_data(self, var, tag):
        return (
            self.root_comm.recv(
                source=self.root_group.get_iServer_rank_by_var(var), tag=tag  # type: ignore
            )
            if self.is_root
            else None
        )

    def _dispatch_results(self, results, tag):
        for reso, data in results.items():
            self.root_comm.send(
                data, dest=self.root_group.get_oServer_rank_by_reso(reso), tag=tag  # type: ignore
            )
