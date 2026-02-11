import xarray as xr
import pandas as pd
from abc import ABC, abstractmethod
from context import RootGroup
from config import SimConfig
from utils.attribute import change_attrs
import os


class IOServer(ABC):
    """
    Abstract Base Class for I/O Servers (InputServer, OutputServer).
    Defines common initialization and communication patterns.
    """

    def __init__(self, config: SimConfig, root_group: RootGroup, logger):
        self.config = config
        self.root_group = root_group
        self.root_comm = root_group.comm
        self.logger = logger

    @abstractmethod
    def run(self, year: int, month: int, day: int):
        """Main execution loop for the server."""
        pass


class InputServer(IOServer):
    """
    InputServer is responsible for reading the global data for each variable and sending it to the Compute Root (Rank 0) at the start of each day. Each InputServer is assigned a specific variable based on its rank, and it uses xarray to read the data from NetCDF files. The data is then loaded into an NDSL Quantity using the provided loader function before being sent to the Compute Root.
    """

    def __init__(self, config: SimConfig, root_group: RootGroup, loader_func, logger):
        super().__init__(config, root_group, logger)
        self._loader = loader_func
        self.infile = self.config.infile_template
        self.rank = self.root_comm.Get_rank()
        self.var = self.root_group.get_iServer_var_by_rank(self.rank)
        self.logger.info(
            f"InputServer initialized for variable '{self.var}' on rank {self.rank}."
        )

    def run(self, year: int, month: int, day: int):
        # Read data using xarray
        file_path = self.infile.format(year=year, month=month, day=day)
        ds = (
            xr.open_dataset(file_path)[[self.var]]
            .transpose('nf', 'Xdim', 'Ydim', 'lev', 'time')
            .rename_dims({"nf": "tile", "Xdim": "x", "Ydim": "y", "lev": "z"})
        )
        self.logger.debug(
            f"Read data for variable '{self.var}' from {file_path} for {month}-{day}."
        )

        # Load data into NDSL Quantity
        data = self._loader(ds[self.var])
        self.logger.debug(
            f"Loaded data for variable '{self.var}' into NDSL Quantity for {month}-{day}."
        )
        # Send data to Compute Root (Rank 0)
        self.root_comm.send(
            data,
            dest=self.root_group.compute_root_rank,
            tag=self.config.var_tag(self.var),  # type: ignore
        )
        self.logger.debug(f"Sent data for variable '{self.var}' for {month}-{day}.")


class OutputServer(IOServer):
    """
    OutputServer is responsible for receiving the regridded data from the Compute Root (Rank 0) for its assigned resolution, formatting it correctly, and saving it to disk in NetCDF format. Each OutputServer is assigned a specific resolution based on its rank. The server ensures that the received data is properly formatted with the correct coordinates and attributes before saving.
    """

    def __init__(self, config: SimConfig, root_group: RootGroup, logger):
        super().__init__(config, root_group, logger)
        self.target_vars = self.config.target_vars
        self.outfile_template = self.config.outfile_template
        self.reffile_template = self.config.reffile_template
        self.rank = self.root_comm.Get_rank()
        self.reso = self.root_group.get_oServer_reso_by_rank(self.rank)
        self.logger.info(
            f"OutputServer initialized for resolution '{self.reso}' on rank {self.rank}."
        )

    def run(self, year, month, day):
        yyyymmdd = self._get_formatted_date(year, month, day)
        # Get timestamp
        timestamp = [
            pd.to_datetime(yyyymmdd, format='%Y%m%d') + pd.Timedelta(hours=h)
            for h in range(24)
        ]

        # Receive data from Compute Root (Rank 0)
        var_dict = {var: None for var in self.target_vars}
        for var in self.target_vars:
            data = self.root_comm.recv(
                source=self.root_group.compute_root_rank, tag=self.config.var_tag(var)
            )
            var_dict[var] = data.field_as_xarray.assign_attrs(self.ref_ds[var].attrs)
            self.logger.debug(
                f"Received regridded data for variable '{var}' for {month}-{day} for resolution {self.reso}."
            )

        # Create xarray Dataset
        ds = self._create_and_format_coords(var_dict, timestamp)
        self.logger.debug(
            f"Created xarray Dataset for {month}-{day} with correct coordinates and attributes for resolution {self.reso}."
        )

        # Compress and save to NetCDF
        self._compress_and_save(ds, year, month, day)
        self.logger.debug(
            f"Saved regridded data for {month}-{day} at resolution {self.reso}."
        )

    def load_attrs_and_coords(self):
        # Load attributes and coordinates from reference file
        ref_file = self.reffile_template.format(reso=self.reso)
        self.ref_ds = xr.open_dataset(ref_file)

    def _create_and_format_coords(self, var_dict, timestamp):
        ds = xr.Dataset(data_vars=var_dict)
        # Ensure coordinates are in the correct format and order
        ds = ds.rename_dims({'tile': 'nf', 'z': 'lev', 'x': 'Xdim', 'y': 'Ydim'})
        ds = ds.transpose('time', 'lev', 'nf', 'Ydim', 'Xdim')
        ds = ds.assign_coords(
            nf=self.ref_ds.nf,
            lev=self.ref_ds.lev,
            Xdim=self.ref_ds.Xdim,
            Ydim=self.ref_ds.Ydim,
            time=timestamp,
        )
        return ds

    def _compress_and_save(self, ds: xr.Dataset, year: int, month: int, day: int):
        chunk_sizes = {
            "Xdim": self.reso,
            "Ydim": self.reso,
            "nf": self.config.ntiles,
            "lev": 1,
            "time": 1,
        }
        encoding = {}
        for var in ds.data_vars:
            encoding[var] = {
                "zlib": True,
                "complevel": 5,
                "chunksizes": tuple(chunk_sizes[str(dim)] for dim in ds[var].dims),
            }
        outfile_path = self.outfile_template.format(
            year=year, month=month, day=day, reso=self.reso
        )
        filename = os.path.basename(outfile_path)
        change_attrs(ds, filename, self.config.collection_name)
        os.makedirs(os.path.dirname(outfile_path), exist_ok=True)
        ds.to_netcdf(outfile_path, encoding=encoding)

    @staticmethod
    def _get_formatted_date(year: int, month: int, day: int) -> str:
        """Utility to get YYYYMMDD string."""
        return f"{year:04}{month:02}{day:02}"
