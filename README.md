# GCHP Mass Flux & Courant Number Regridding Tools

This repository provides specialized tools for the accurate regridding of Mass Flux ($MFX$, $MFY$) and Courant numbers  ($CX$, $CY$) archived from NASA/GEOS assimilation systems (such as GEOS-IT and GEOS-FP).

By leveraging the NOAA/NASA Domain Specific Language (NDSL) middleware, these tools enable efficient processing of meteorology for driving the GEOS-Chem High-Performance (GCHP) model across various resolutions.

## Challenge
Most traditional meteorological variables used for chemical transport model (e.g., wind vectors $U$ and $V$, pressure, and humidity) are defined at the cell centers (A-grid). These can typically be regridded using standard area-conservative methods. However, recent advancement enables driving GCHP's advection with archive mass flux ($MFX$, $MFY$) and courant numbers ($CX$, $CY$), which is defined on cell edges (C-grid). Traditional regridding often fails to keep the physical consistency. Maintaining the integrity of the mass flux during the transition between resolutions is critical for avoiding numerical artifacts in tracer transport.

## Solution
GCHP is FV3-based and operates on a gnomonic cubed-sphere grid. Its curvilinear nature makes integer-factor regridding (e.g., from $C180$ to $C90$ / $C60$ / $C30$) possible and intuitive with cubed-sphere grid metrics. This tool utilizes NDSL’s built-in FV3 grid metrics and MPI-based parallelization for accurate and fast regridding.


