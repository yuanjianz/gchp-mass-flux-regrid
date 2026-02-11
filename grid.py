from config import SimConfig
from context import ComputeGroup
from ndsl import QuantityFactory, SubtileGridSizer
from ndsl.grid import GridData, MetricTerms


class GridManager:
    """
    Manages NDSL Grid objects, Partitioners, and Quantity Factories.
    """

    def __init__(
        self,
        config: SimConfig,
        compute_group: ComputeGroup,
    ):
        """
        Args:
            config: Configuration object.
            compute_group: Initialized ComputeGroup.
        """
        self.config = config
        self.backend = config.backend
        self.cs_comm = compute_group.comm
        self.cs_partitioner = compute_group.partitioner
        self.reso_list = [config.base_reso] + list(config.target_resos)

        # Initialize resources for different resolutions
        self.res_map = {}

        # Target resolutions
        for reso in self.reso_list:
            factory = self._create_factory(reso)
            grid_data = self._create_grid_data(factory)
            self.res_map[reso] = {'factory': factory, 'grid_data': grid_data}

    def _create_factory(self, nx_tile):
        """Helper to create QuantityFactory for a specific resolution."""
        sizer = SubtileGridSizer.from_tile_params(
            nx_tile=nx_tile,
            ny_tile=nx_tile,
            nz=72,
            n_halo=3,
            data_dimensions={'time': 24},
            layout=self.config.layout,
            tile_partitioner=self.cs_partitioner.tile,
            tile_rank=self.cs_comm.tile.rank,
        )
        return QuantityFactory(sizer=sizer, backend=self.backend)

    def _create_grid_data(self, factory):
        """Helper to create GridData from a factory."""
        metric = MetricTerms(quantity_factory=factory, communicator=self.cs_comm)
        return GridData.new_from_metric_terms(metric)

    def get_factory(self, reso):
        """Public method to access QuantityFactory for a given resolution."""
        return self.res_map[reso]['factory']

    def get_grid_data(self, reso):
        """Public method to access GridData for a given resolution."""
        return self.res_map[reso]['grid_data']
