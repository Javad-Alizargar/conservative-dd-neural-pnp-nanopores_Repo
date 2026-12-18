#!/usr/bin/env python3
"""Run both axisymmetric polarities, a feature-width check and mesh refinement."""
import csv
import os
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import axis_fem as fem, axis_neural as nn


def field_error(pred, ref):
    z,eta = [np.linspace(0,1,n) for n in ref.shape[:2]]
    w = nn.radius(z)[:,None]**2 * eta
    w[[0,-1],:] *= .5
    w[:,[0,-1]] *= .5
    err = np.sqrt(np.sum(w[:,:,None]*(pred-ref)**2,axis=(0,1))
                  /np.sum(w[:,:,None]*ref**2,axis=(0,1)))
    return dict(max_rel_l2=float(max(err)),phi_error=float(err[0]),
                cp_error=float(err[1]),cm_error=float(err[2]))


def main():
    mesh, rows, profiles = [], [], []
    for V in (1,-1):
        states = {n:fem.solve(n,n//2,V) for n in (24,48,96,192)}
        ref = states[192]
        for n,state in states.items():
            f = 192//n
            mesh.append(dict(V=V,nz=n,nr=n//2,
                             **{k:v for k,v in state.items() if k!="fields"},
                             current_error=abs(state["current"]/ref["current"]-1),
                             **field_error(state["fields"],ref["fields"][::f,::f])))
        z = np.linspace(0,1,193)
        eta = np.linspace(0,1,97)
        for broad in (True,False):
            for full in (False,True):
                t,info = nn.train(V,full,broad)
                if not info["success"]:
                    raise RuntimeError(f"Training failed: {V} {broad} {full}")
                vals = nn.evaluate(t,z[:,None],eta,broad)
                diag = nn.diagnostics(t,broad)
                row = dict(V=V,width="broad" if broad else "narrow",
                           coupling="full" if full else "values",**info,**diag,
                           reference=ref["current"],current_error=abs(diag["current"]/ref["current"]-1),
                           **field_error(vals[:,:,:3],ref["fields"]))
                rows.append(row)
                print(row,flush=True)
                if broad:
                    x = (np.arange(120)+.5)/120
                    g,w = np.polynomial.legendre.leggauss(64)
                    e = (g+1)/2
                    q = nn.evaluate(t,x[:,None],e)
                    flux = np.pi*nn.radius(x)**2*((q[:,:,3]-q[:,:,4])@(w*e))
                    for xi,I in zip(x,flux):
                        profiles.append(dict(V=V,coupling=row["coupling"],z=xi,
                                             neural=I,reference=ref["current"]))
    for out in (ROOT / "results", ROOT / "tables"):
        out.mkdir(exist_ok=True)
        for key, data in (("metrics", rows), ("mesh", mesh), ("profiles", profiles)):
            with (out / f"axis_direct_{key}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=data[0].keys(), lineterminator="\n")
                writer.writeheader()
                writer.writerows(data)


if __name__ == "__main__":
    main()
