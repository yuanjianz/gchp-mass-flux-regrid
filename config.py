from dataclasses import dataclass


@dataclass(frozen=True)
class SimConfig:
    """
    Configuration for the simulation.
    Centralizes all paths, resolutions, and layout parameters.
    """

    start_date: str = '2009-12-02'
    end_date: str = '2010-12-31'
    base_reso: int = 180
    collection_name: str = 'CTM_A1'
    target_vars: tuple = ('CX', 'CY', 'MFXC', 'MFYC')
    target_resos: tuple = (30,)
    ntiles: int = 6
    layout: tuple = (5, 5)
    backend: str = "numpy"
    # Rank in RootGroup
    compute_root_idx: int = 0

    # Path Templates
    infile_template: str = (
        '/fsx/s3/ExtData/GEOS_C180/GEOS_IT/{year}/{month:02}/GEOSIT.{year}{month:02}{day:02}.CTM_A1.C180.nc'
    )
    outfile_template: str = (
        './results/C{reso}/{year}/GEOSIT.{year}{month:02}{day:02}.CTM_A1.C{reso}.nc'
    )

    # Reference Files
    reffile_template: str = './templates/GEOSIT.20210101.CTM_A1.C{reso}.nc'

    @property
    def compute_size(self):
        """Calculates the total number of compute ranks."""
        return self.ntiles * self.layout[0] * self.layout[1]

    @property
    def total_size(self):
        return self.compute_size + len(self.target_resos) + len(self.target_vars)

    @property
    def iServer_var_rank(self):
        return {var: rank for rank, var in enumerate(self.target_vars, start=1)}

    @property
    def oServer_reso_rank(self):
        return {
            reso: rank
            for rank, reso in enumerate(
                self.target_resos, start=1 + len(self.target_vars)
            )
        }

    def var_tag(self, var: str):
        """Since only one compute root, tag starting from 1 is identical to rank of iServer for that variable"""
        return self.iServer_var_rank[var]
