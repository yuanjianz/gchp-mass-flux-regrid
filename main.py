import sys
import pandas as pd
import mpi4py

mpi4py.rc.thread_level = 'single'
from mpi4py import MPI

from config import SimConfig
from context import MPIContext
from logger import setup_logger, log_exception
import logging


def main():
    # 1. Basic Setup
    config = SimConfig()
    ctx = MPIContext(config)

    # 2. Setup Logging
    log_level = logging.INFO
    logger = setup_logger(ctx.world_rank, ctx.role, level=log_level)

    try:
        worker = None

        # 3. Role Dispatch

        if ctx.is_iServer:
            from workers.io_servers import InputServer
            from utils.load import load_4d_daily

            worker = InputServer(
                config,
                root_group=ctx.root_group,  # type: ignore
                loader_func=load_4d_daily,
                logger=logger,
            )

        elif ctx.is_compute:
            from workers.compute import ComputeEngine
            from grid import GridManager
            import warnings
            from registry import STRATEGY_REGISTRY

            # Suppress specific warnings from the gnomonic grid module when calculating grid metrics
            warnings.filterwarnings(
                "ignore", category=RuntimeWarning, module="ndsl.grid.gnomonic"
            )

            # Initialize Variable Strategies based on config.target_vars
            strategies = [STRATEGY_REGISTRY[var] for var in config.target_vars]
            for strategy in strategies:
                strategy.initialize(config)

            # Initialize GridManager (Only on compute nodes)
            grids = GridManager(config, ctx.compute_group)  # type: ignore

            worker = ComputeEngine(
                config,
                compute_group=ctx.compute_group,  # type: ignore
                root_group=ctx.root_group,  # type: ignore
                grid_manager=grids,
                strategies=strategies,
                logger=logger,
            )

        elif ctx.is_oServer:
            from workers.io_servers import OutputServer

            worker = OutputServer(config, root_group=ctx.root_group, logger=logger)  # type: ignore
            worker.load_attrs_and_coords()

        # 4. Synchronize Start
        ctx.world_comm.Barrier()
        if ctx.world_rank == 0:
            logger.info("Initialization complete. Starting main loop.")

        # 5. Main Time Loop
        current_date = pd.to_datetime(config.start_date, format="%Y-%m-%d")
        end_date = pd.to_datetime(config.end_date, format="%Y-%m-%d")
        while current_date <= end_date:
            if ctx.world_rank == 0:
                logger.info(f"Starting processing for {current_date}.")
            if worker:
                worker.run(current_date.year, current_date.month, current_date.day)

            current_date += pd.Timedelta(days=1)

        if ctx.world_rank == 0:
            logger.info("All tasks finished successfully.")

    except Exception as e:
        # Global Error Handling
        log_exception(logger, e)
        logger.critical("Aborting MPI World due to unhandled exception.")
        sys.stderr.flush()
        # Critical: Abort all processes to prevent deadlock if one node fails
        MPI.COMM_WORLD.Abort(1)


if __name__ == "__main__":
    main()
