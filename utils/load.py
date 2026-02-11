from ndsl import Quantity


def load_4d_daily(da):
    time, lev, reso = len(da.time), len(da.lev), len(da.Xdim)

    # values = da.values
    # print(f"Loader: Extracted values from DataArray in {timer.time()-t0:.2f}s")
    # return Quantity(
    #     values,
    #     dims=("tile", "x", "y", "z", "time"),
    #     units="",
    #     origin=(0, 0, 0, 0, 0),
    #     extent=(6, reso, reso, lev, time),
    #     backend=gt4py_backend,
    #     allow_mismatch_float_precision=True,
    # )

    return Quantity.from_data_array(
        da,
        origin=(0, 0, 0, 0, 0),
        extent=(6, reso, reso, lev, time),
        # backend=gt4py_backend,
        allow_mismatch_float_precision=True,
    )
