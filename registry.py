from strategy import FluxStrategy, VectorStrategy
from utils.regrid import regrid_cx_4d, regrid_cy_4d, regrid_mfx_4d, regrid_mfy_4d

STRATEGY_REGISTRY = {
    'CX': VectorStrategy('CX', regrid_cx_4d),
    'CY': VectorStrategy('CY', regrid_cy_4d),
    'MFXC': FluxStrategy('MFXC', regrid_mfx_4d),
    'MFYC': FluxStrategy('MFYC', regrid_mfy_4d),
}
