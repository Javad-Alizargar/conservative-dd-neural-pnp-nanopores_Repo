"""Axisymmetric PNP collocation in physical (z,r) coordinates.

Run with one BLAS thread. No numerical reference enters the loss or initial data.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.linalg import solve_triangular

EPS = 0.18
EDGES = np.linspace(0., 1., 4)


def radius(z):
    return .5 - .15*np.cos(np.pi*z)


def slope(z):
    return .15*np.pi*np.sin(np.pi*z)


def wall_data(z):
    return -.5*np.sin(np.pi*z)**2


def nodes(n):
    return (1.-np.cos(np.pi*(np.arange(n)+.5)/n))/2


def basis(k, z, r, broad=True):
    """Even pairs of physical Gaussian RBFs, plus 1, z, z^2 and r^2."""
    a, b = EDGES[k:k+2]
    z, r = np.broadcast_arrays(z, r)
    z, r = z.reshape(-1,1), r.reshape(-1,1)
    zz, eta = np.meshgrid(np.linspace(a,b,7), np.linspace(0,1,6))
    dz = z - zz.ravel()
    rc = (eta*radius(zz)).ravel()
    o = np.ones_like(z)
    n = np.zeros_like(z)
    poly = (np.hstack([o,z,z*z,r*r]),np.hstack([n,o,2*z,n]),
            np.hstack([n,n,n,2*r]),np.hstack([n,n,2*o,4*o]))
    sz, sr = (.15, .32*radius(b)) if broad else (.115, .23*radius(b))
    matrices = [np.zeros_like(dz) for _ in range(4)]
    for dr in (r-rc, r+rc):
        g = .5*np.exp(-.5*((dz/sz)**2+(dr/sr)**2))
        gr = -g*dr/sr**2
        matrices[0] += g
        matrices[1] -= g*dz/sz**2
        matrices[2] += gr
        matrices[3] += g*((dz/sz**2)**2+(dr/sr**2)**2-1/sz**2-1/sr**2)
    # (1/r) d_r tends to d_rr on the symmetry axis.
    matrices[3] += np.divide(matrices[2],r,out=matrices[0]*((rc/sr**2)**2-1/sr**2),where=r!=0)
    return np.stack([np.hstack((p,m)) for p,m in zip(poly,matrices)])


def fields(B,t):
    q, dz, dr, lap = B @ t
    if np.max(np.abs(q[:,1:])) >= 5:
        raise FloatingPointError("log concentration guard")
    c = np.exp(q[:,1:])
    s = np.array([1.,-1.])
    def grad(f):
        return f[:,1:] + f[:,:1]*s
    jz = -c*grad(dz)
    jr = -c*grad(dr)
    div = -c*(grad(lap)+dz[:,1:]*grad(dz)+dr[:,1:]*grad(dr))
    poisson = -EPS**2*lap[:,0] - (c[:,0]-c[:,1])
    return q, dz, dr, jz, jr, div, poisson


def train(V, full, broad=True):
    # All three subdomains use the same rule in normalized coordinates.
    interior, wall, wz, faces, transforms = [], [], [], [], []
    conditions = []
    for k,(a,b) in enumerate(zip(EDGES,EDGES[1:])):
        z,eta = np.meshgrid(a+(b-a)*nodes(16),nodes(12))
        B = basis(k,z,eta*radius(z),broad)
        # Reparameterize each fixed basis in discrete orthonormal coordinates.
        # The first two columns span the same affine initial potential.
        tri = np.linalg.qr(B[0],mode='r')
        conditions.append(float(np.linalg.cond(tri)))
        if not np.isfinite(conditions[-1]) or conditions[-1] > 1.e12:
            raise ArithmeticError("Ill-conditioned collocation basis")
        def change(m):
            return np.stack([solve_triangular(tri,f.T,trans='T').T for f in m])
        transforms.append(tri)
        interior.append(change(B))
        x = a+(b-a)*nodes(32)
        wall.append(change(basis(k,x,radius(x),broad)))
        wz.append(x)
        faces.append([change(basis(k,x,radius(x)*np.linspace(0,1,32),broad)) for x in (a,b)])
    start = np.zeros((3,interior[0].shape[-1],3))
    start[:,0,0], start[:,1,0] = V/2,-V
    start = np.array(transforms) @ start

    def residual(theta):
        t = theta.reshape(start.shape)
        terms = []
        for k in range(3):
            *_, div, poisson = fields(interior[k],t[k])
            terms.extend([.04*div,poisson])
            z = wz[k]
            _, dz, dr, jz, jr, *_ = fields(wall[k],t[k])
            h = slope(z)[:,None]
            norm = np.sqrt(1+h*h)
            terms.extend([3*(jr-h*jz)/norm,2*((dr-h*dz)[:,:1]/norm-wall_data(z)[:,None])])
        for k,i in [(0,0),(2,1)]:
            q = faces[k][i][0] @ t[k]
            terms.append((q-[V*(.5-i),0,0])*[18,12,12])
        for k in range(2):
            ql, dl, _, jl, *_ = fields(faces[k][1],t[k])
            qr, dr, _, jr, *_ = fields(faces[k+1][0],t[k+1])
            terms.append((ql-qr)*[14,8,8])
            if full:
                terms.extend([4*(dl-dr)[:,0],5*(jl-jr)])
        return np.concatenate([f.ravel() for f in terms])
    fit = least_squares(residual,start.ravel(),method="trf",x_scale="jac",
                        ftol=5e-8,xtol=5e-8,gtol=5e-8,max_nfev=100)
    coeffs = np.stack([solve_triangular(R,p) for R,p in zip(transforms,fit.x.reshape(start.shape))])
    difference = 0.
    for k,(a,b) in enumerate(zip(EDGES,EDGES[1:])):
        z,eta = np.meshgrid(a+(b-a)*nodes(16),nodes(12))
        raw = basis(k,z,eta*radius(z),broad) @ coeffs[k]
        transformed = interior[k] @ fit.x.reshape(start.shape)[k]
        difference = max(difference,float(np.max(np.abs(raw-transformed))))
    if difference > 1.e-6:
        raise ArithmeticError("Unstable QR reconstruction")
    return coeffs, dict(nfev=fit.nfev,success=bool(fit.success),max_condition=max(conditions),
                        qr_difference=difference,
                        cost=float(fit.cost),optimality=float(fit.optimality))


def evaluate(t,z,eta,broad=True):
    z,eta = np.broadcast_arrays(z,eta)
    out = np.empty((*z.shape,5))
    blocks = np.searchsorted(EDGES[1:-1],z,side='left')
    for k in range(3):
        use = blocks==k
        if not np.any(use):
            continue
        x = z[use]
        q, _, _, jz, *_ = fields(basis(k,x,radius(x)*eta[use],broad),t[k])
        out[use] = np.column_stack([q[:,0],np.exp(q[:,1:]),jz])
    return out


def diagnostics(t,broad=True):
    eta = np.linspace(0,1,201)
    jumps, defects, displacements, values, potential_wall = [], [], [], [], []
    for k,z in enumerate(EDGES[1:-1]):
        fl,fr = [fields(basis(i,z,radius(z)*eta,broad),t[i]) for i in (k,k+1)]
        jumps.append(np.max(np.abs(fl[3]-fr[3])))
        displacements.append(EPS**2*np.max(np.abs(fl[1][:,0]-fr[1][:,0])))
        values.append(max(np.max(np.abs(fl[0][:,0]-fr[0][:,0])),
                          np.max(np.abs(np.exp(fl[0][:,1:])-np.exp(fr[0][:,1:])))))
    for k,(a,b) in enumerate(zip(EDGES,EDGES[1:])):
        z = np.linspace(a,b,201)
        _, dz, dr, jz, jr, *_ = fields(basis(k,z,radius(z),broad),t[k])
        h = slope(z)[:,None]
        defects.append(np.max(np.abs(jr-h*jz)/np.sqrt(1+h*h)))
        potential_wall.append(np.max(np.abs(((dr-h*dz)/np.sqrt(1+h*h))[:,0]-wall_data(z))))
    z = (np.arange(120)+.5)/120
    g,w = np.polynomial.legendre.leggauss(64)
    eta = (1+g)/2
    data = evaluate(t,z[:,None],eta,broad)
    current = np.pi*radius(z)**2*((data[:,:,3]-data[:,:,4]) @ (eta*w))
    def species_variation(i):
        flux = np.pi*radius(z)**2*(data[:,:,i] @ (eta*w))
        return float(np.max(np.abs(flux-flux.mean()))/max(abs(flux.mean()),1e-14))
    return dict(jump=float(max(jumps)),wall=float(max(defects)),current=float(current.mean()),
                displacement_jump=float(max(displacements)),value_jump=float(max(values)),
                potential_wall=float(max(potential_wall)),cation_variation=species_variation(3),
                anion_variation=species_variation(4),
                variation=float(np.max(np.abs(current-current.mean()))/abs(current.mean())))


if __name__ == "__main__":
    for voltage in [1.,-1.]:
        for coupled in [True,False]:
            co, info = train(voltage,coupled)
            print(voltage,coupled,info,diagnostics(co),flush=True)
