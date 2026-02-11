from ndsl import Quantity
import numpy as np


def cx_2_total_flow(cx, grid, i, j, halo=3):
    if cx > 0:
        return (
            cx
            * grid.dxa.data[halo + i - 1, halo + j]
            * grid.dy.data[halo + i, halo + j]
            * grid.sin_sg3.data[halo + i - 1, halo + j]
        )
    else:
        return (
            cx
            * grid.dxa.data[halo + i, halo + j]
            * grid.dy.data[halo + i, halo + j]
            * grid.sin_sg1.data[halo + i, halo + j]
        )


def total_flow_2_cx(tf, grid, i, j, halo=3):
    if tf > 0:
        return (
            tf
            / grid.dxa.data[halo + i - 1, halo + j]
            / grid.dy.data[halo + i, halo + j]
            / grid.sin_sg3.data[halo + i - 1, halo + j]
        )
    else:
        return (
            tf
            / grid.dxa.data[halo + i, halo + j]
            / grid.dy.data[halo + i, halo + j]
            / grid.sin_sg1.data[halo + i, halo + j]
        )


def cy_2_total_flow(cy, grid, i, j, halo=3):
    if cy > 0:
        return (
            cy
            * grid.dya.data[halo + i, halo + j - 1]
            * grid.dx.data[halo + i, halo + j]
            * grid.sin_sg4.data[halo + i, halo + j - 1]
        )
    else:
        return (
            cy
            * grid.dya.data[halo + i, halo + j]
            * grid.dx.data[halo + i, halo + j]
            * grid.sin_sg2.data[halo + i, halo + j]
        )


def total_flow_2_cy(tf, grid, i, j, halo=3):
    if tf > 0:
        return (
            tf
            / grid.dya.data[halo + i, halo + j - 1]
            / grid.dx.data[halo + i, halo + j]
            / grid.sin_sg4.data[halo + i, halo + j - 1]
        )
    else:
        return (
            tf
            / grid.dya.data[halo + i, halo + j]
            / grid.dx.data[halo + i, halo + j]
            / grid.sin_sg2.data[halo + i, halo + j]
        )


def regrid_cx_4d(source, source_grid, dest_grid, dest_factory, N):
    dest_quantity = dest_factory.empty(
        dims=("x", "y", "z", "time"),
        units="",
        dtype='float32',
        allow_mismatch_float_precision=True,
    )
    dest_field = dest_quantity.field
    dest_extent = dest_quantity.extent

    for t in range(dest_extent[3]):
        for k in range(dest_extent[2]):
            for i in range(dest_extent[0]):
                ii = N * i
                for j in range(dest_extent[1]):
                    temp = 0
                    for jj in range(N * j, N * (j + 1)):
                        temp += cx_2_total_flow(
                            source.field[ii, jj, k, t], source_grid, ii, jj, 3
                        )
                    dest_field[i, j, k, t] = total_flow_2_cx(temp, dest_grid, i, j, 3)

    return dest_quantity


def regrid_cy_4d(source, source_grid, dest_grid, dest_factory, N):
    dest_quantity = dest_factory.empty(
        dims=("x", "y", "z", "time"),
        units="",
        dtype='float32',
        allow_mismatch_float_precision=True,
    )
    dest_field = dest_quantity.field
    dest_extent = dest_quantity.extent

    for t in range(dest_extent[3]):
        for k in range(dest_extent[2]):
            for j in range(dest_extent[1]):
                jj = N * j
                for i in range(dest_extent[0]):
                    temp = 0
                    for ii in range(N * i, N * (i + 1)):
                        temp += cy_2_total_flow(
                            source.field[ii, jj, k, t], source_grid, ii, jj, 3
                        )
                    dest_field[i, j, k, t] = total_flow_2_cy(temp, dest_grid, i, j, 3)

    return dest_quantity


def regrid_mfx_4d(source, dest_factory, N):
    dest_quantity = dest_factory.empty(
        dims=("x", "y", "z", "time"),
        units="",
        dtype='float32',
        allow_mismatch_float_precision=True,
    )
    dest_field = dest_quantity.field
    dest_extent = dest_quantity.extent

    for t in range(dest_extent[3]):
        for k in range(dest_extent[2]):
            for i in range(dest_extent[0]):
                ii = N * i
                for j in range(dest_extent[1]):
                    temp = 0
                    for jj in range(N * j, N * (j + 1)):
                        temp += source.field[ii, jj, k, t]
                    dest_field[i, j, k, t] = temp

    return dest_quantity


def regrid_mfy_4d(source, dest_factory, N):
    dest_quantity = dest_factory.empty(
        dims=("x", "y", "z", "time"),
        units="",
        dtype='float32',
        allow_mismatch_float_precision=True,
    )
    dest_field = dest_quantity.field
    dest_extent = dest_quantity.extent

    for t in range(dest_extent[3]):
        for k in range(dest_extent[2]):
            for j in range(dest_extent[1]):
                jj = N * j
                for i in range(dest_extent[0]):
                    temp = 0
                    for ii in range(N * i, N * (i + 1)):
                        temp += source.field[ii, jj, k, t]
                    dest_field[i, j, k, t] = temp

    return dest_quantity
