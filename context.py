from dataclasses import dataclass
from config import SimConfig
from typing import Dict, Optional
from mpi4py import MPI
from ndsl.comm.mpi import MPIComm
from ndsl import TilePartitioner, CubedSpherePartitioner, CubedSphereCommunicator


@dataclass
class RootGroup:
    """
    Represents the group of ranks that form the "Root Communicator".
    This includes the Compute Root, Input Server, and Output Servers.

    Important: This group is inherited directly from mpi4py, not from NDSL's MPIComm wrapper, to ensure support for pickled operations like send/recv.
    """

    comm: MPI.Comm
    compute_root_rank: int
    iServer_var_rank: Dict[str, int]
    oServer_reso_rank: Dict[int, int]

    def get_iServer_rank_by_var(self, var):
        return self.iServer_var_rank.get(var)

    def get_iServer_var_by_rank(self, rank):
        for var, r in self.iServer_var_rank.items():
            if r == rank:
                return var
        return None

    def get_oServer_rank_by_reso(self, reso):
        return self.oServer_reso_rank.get(reso)

    def get_oServer_reso_by_rank(self, rank):
        for reso, r in self.oServer_reso_rank.items():
            if r == rank:
                return reso
        return None


@dataclass
class ComputeGroup:
    """
    Represents the group of ranks that form the "Compute Communicator".
    This is used for NDSL internal communications and computations.

    Important: This group is wrapped in NDSL's MPIComm (and here CubedSphereCommunicator) to leverage NDSL's communication patterns and optimizations for compute tasks. So send/recv is not supported here, but collective operations and NDSL-specific communication patterns (Send/Recv) are.
    """

    comm: CubedSphereCommunicator
    partitioner: CubedSpherePartitioner
    # Additional information needed for NDSL can be placed here
    is_root: bool = False


class MPIContext:
    """
    Manages MPI Communicator splitting and Role determination.
    Ensures safe, ordered execution of collective operations (Split).
    """

    def __init__(self, config: SimConfig):
        self.world_comm = MPI.COMM_WORLD
        self.world_rank = self.world_comm.Get_rank()
        self.world_size = self.world_comm.Get_size()

        compute_size = config.compute_size
        assert (
            config.total_size == self.world_size
        ), "Total size must equal MPI world size"

        # --- Role Determination ---
        self.is_compute = self.world_rank < compute_size
        self.is_iServer = (self.world_rank >= compute_size) and (
            self.world_rank < compute_size + len(config.target_vars)
        )
        self.is_oServer = self.world_rank >= (compute_size + len(config.target_vars))

        if self.is_compute:
            self.role = "Compute"
        elif self.is_iServer:
            self.role = "Input Server"
        elif self.is_oServer:
            self.role = "Output Server"
        else:
            self.role = "Unknown"

        # --- Split 1: Compute Communicator ---
        # Used for NDSL internal communications (Halos, etc.)
        color_compute = 0 if self.is_compute else MPI.UNDEFINED
        raw_compute_comm = self.world_comm.Split(color_compute, key=self.world_rank)

        # --- Split 2: Root Communicator ---
        # Connects Compute Root (0), Input Server, and Output Servers
        if self.world_rank == 0 or self.world_rank >= compute_size:
            root_color = 0
        else:
            root_color = MPI.UNDEFINED
        raw_root_comm = self.world_comm.Split(root_color, key=self.world_rank)

        # ------------------------------------------------
        # Bundle & Encapsulate
        # ------------------------------------------------

        # Construct ComputeGroup (NDSL-wrapped CubedSphereCommunicator)
        self.compute_group: Optional[ComputeGroup] = None
        if self.is_compute and raw_compute_comm != MPI.COMM_NULL:
            ndsl_comm = MPIComm()
            ndsl_comm._comm = raw_compute_comm  # type: ignore
            cs_partitioner = CubedSpherePartitioner(TilePartitioner(config.layout))
            cs_comm = CubedSphereCommunicator(ndsl_comm, cs_partitioner)
            self.compute_group = ComputeGroup(
                comm=cs_comm, partitioner=cs_partitioner, is_root=(cs_comm.rank == 0)
            )

        # Construct RootGroup (mpi4py raw communicator)
        self.root_group: Optional[RootGroup] = None
        if raw_root_comm != MPI.COMM_NULL:
            self.root_group = RootGroup(
                comm=raw_root_comm,
                compute_root_rank=config.compute_root_idx,
                iServer_var_rank=config.iServer_var_rank,
                oServer_reso_rank=config.oServer_reso_rank,
            )
