"""Small independent checks for the synthesis. Python 3.10+ and NumPy only."""
import json
import platform
from pathlib import Path

import numpy as np


def hermite():
    # Reconstruct f from moments and read the moments back independently.
    c = np.array([(x,y) for x in (-1,0,1) for y in (-1,0,1)])
    w = np.prod(np.where(c == 0, 2/3, 1/6), axis=1)
    q = np.einsum('ia,ib->iab',c,c) - np.eye(2)/3
    rng = np.random.default_rng(91)
    rho = rng.uniform(.98,1.02,512)
    u = rng.uniform(-.07,.07,(512,2))
    stress = rng.normal(0,.001,(512,2,2))
    stress = (stress + stress.transpose(0,2,1))/2
    omega = 1.25
    cu = u @ c.T
    eq = rho[:,None]*w*(1 + 3*cu + 4.5*cu**2 - 1.5*(u*u).sum(1)[:,None])
    f = eq + 4.5*w*(1-omega)*np.einsum('iab,nab->ni',q,stress)
    actual = np.einsum('ni,ia,ib->nab',f-eq,c,c)
    errors = [f.sum(1)-rho, f@c-rho[:,None]*u, actual-(1-omega)*stress]
    worst = max(float(np.max(abs(err))) for err in errors)
    assert worst < 1e-12 and f.min()>0
    return dict(states=len(rho), max_moment_error=worst)


def encoding():
    rng = np.random.default_rng(17)
    # Positive control for stress splitting. Identical 16-bit resolution in bits.
    u = rng.uniform(-.2,.2,32768)
    residual = rng.uniform(-.0009,.0009,len(u))
    total = u*u + residual
    def quantize(x, bound):
        code = (x/bound + 1)*32767.5
        assert np.all((code>=0) & (code<=65535))
        return (np.rint(code).astype('uint16')/32767.5 - 1)*bound
    direct = quantize(total,.042)
    split = quantize(residual,.001) + u*u
    rms = lambda x: float(np.sqrt(np.mean((x-total)**2)))
    fp = np.empty((10,4096),dtype='float32').nbytes
    compact = np.empty((10,4096),dtype='uint16').nbytes
    assert rms(split)<rms(direct) and 2*compact==fp
    return dict(fluid_fraction_saved=1-compact/fp, coupled_fraction_saved=1-(compact+fp)/(2*fp),
                direct_rms=rms(direct),split_rms=rms(split))


def balance():
    # Idealized task counts without any communication, never a timing estimate.
    weights = np.ones(64,dtype=int)
    weights[0:8]=16
    initial = weights.reshape(4,-1).sum(1)
    assigned = np.zeros(4,dtype=int)
    for w in sorted(weights,reverse=True):
        assigned[assigned.argmin()] += w
    assert initial.sum()==assigned.sum() and assigned.max()<initial.max()
    return dict(static=initial.tolist(),greedy=assigned.tolist())


def bins():
    # 2D line segments. Compare exact hits, including long segments crossing bins.
    rng = np.random.default_rng(7)
    segments = rng.uniform(.05,.95,(100,1,2)) + rng.uniform(-.05,.05,(100,2,2))
    segments[0] = [[0.,0.],[1.,1.]]
    a,b = segments.transpose(1,0,2)
    direction = b-a
    cells = {}
    radius = .025
    for i,(lo,hi) in enumerate(zip(np.floor(16*(segments.min(1)-radius)).astype(int),
                                    np.floor(16*(segments.max(1)+radius)).astype(int))):
        for x in range(lo[0],hi[0]+1):
            for y in range(lo[1],hi[1]+1):
                cells.setdefault((x,y),[]).append(i)
    queries = rng.random((512,2))
    count = hits = 0
    def near(p,ids):
        d = direction[ids]
        t = np.clip(((p-a[ids])*d).sum(1)/(d*d).sum(1),0,1)
        dist = np.linalg.norm(a[ids]+t[:,None]*d-p,axis=1)
        return set(ids[dist<=radius])
    for p in queries:
        subset = np.array(cells.get(tuple((16*p).astype(int)),[]),dtype=int)
        expected = near(p,np.arange(len(a)))
        assert expected == near(p,subset)
        count += len(subset)
        hits += len(expected)
    assert 0 < hits <= count < len(a)*len(queries)
    return dict(reference_tests=len(a)*len(queries),candidate_tests=count,exact_hits=hits)


def transfer():
    # Li et al. v1, equations 22 and 24. Constant stress, identity interpolation.
    fine = .8
    coarse = .5 + (fine-.5)/2
    up = coarse/(2*fine)
    down_printed = 2*coarse/fine
    down_inverse = 1/up
    assert not np.isclose(up*down_printed,1) and np.isclose(up*down_inverse,1)
    return dict(status="discrepancy",tau_f=fine,tau_c=coarse,
                printed_round_trip=up*down_printed,inverse_control=up*down_inverse)


def tiles():
    rng = np.random.default_rng(5)
    initial = rng.normal(size=(41,53))
    def step(x):
        return .5*x[1:-1,1:-1]+.125*(x[:-2,1:-1]+x[2:,1:-1]+x[1:-1,:-2]+x[1:-1,2:])
    ref = initial
    for _ in range(9):
        ref = step(np.pad(ref,1,mode='wrap'))
    result = initial
    for k in (4,4,1):
        padded = np.pad(result,k,mode='wrap')
        out = np.empty_like(result)
        for i in range(0,len(result),12):
            for j in range(0,result.shape[1],12):
                tile = padded[i:i+12+2*k,j:j+12+2*k]
                for _ in range(k):
                    tile = step(tile)
                out[i:i+12,j:j+12] = tile
        result = out
    assert np.array_equal(result,ref)
    return dict(steps=9,tiles_equal=True)


def film():
    # Solve mu*u'' = dp/dx with fixed wall velocities. Integrate independently.
    n = 128
    lap = np.diag(np.full(n-1,-2.)) + np.diag(np.ones(n-2),1) + np.diag(np.ones(n-2),-1)
    errors = []
    for h in (.25,.5,1.):
        for grad,u0,u1 in [(-2,0,0),(2,.2,.6),(0,-.25,.5)]:
            mu = 1.4
            rhs = np.full(n-1,grad*(h/n)**2/mu)
            rhs[0] -= u0
            rhs[-1] -= u1
            u = np.linalg.solve(lap,rhs)
            flux = h/n*(u.sum()+.5*(u0+u1))
            theory = -h**3*grad/(12*mu)+h*(u0+u1)/2
            errors.append(float(abs(flux/theory-1)))
    assert max(errors)<1e-4
    return dict(cases=len(errors),max_relative_flux_error=max(errors))


def parareal():
    # Scalar nonlinear IVP. Each row of fine work is vectorized over old starts.
    slices = 12
    dt = 3/slices
    def rhs(y):
        return -y-.25*y**3
    def coarse(y):
        return y+dt*rhs(y)
    def fine(y):
        h = dt/32
        for _ in range(32):
            a = rhs(y)
            b = rhs(y+h*a/2)
            c = rhs(y+h*b/2)
            d = rhs(y+h*c)
            y = y+h*(a+2*b+2*c+d)/6
        return y
    def run(gp):
        starts = np.ones(slices+1)
        for j in range(slices):
            starts[j+1]=coarse(starts[j])
        x,y = [],[]
        history = []
        for k in range(slices):
            old = starts.copy()
            forecast = fine(old[k:-1])
            defect = forecast-coarse(old[k:-1])
            starts[k+1] = forecast[0]
            if gp:
                x.extend(old[k:-1])
                y.extend(defect)
                samples = np.array(x)
                def kernel(z):
                    return np.exp(-.5*((z-samples)/.35)**2)
                coeff = np.linalg.solve(kernel(samples[:,None])+1e-12*np.eye(len(x)),y)
            for j in range(k+1,slices):
                correction = kernel(starts[j])@coeff if gp else defect[j-k]
                starts[j+1] = coarse(starts[j])+correction
            update = float(max(abs(starts-old)))
            history.append(update)
            if update<1e-7:
                break
        return starts, history
    trials = {name:run(gp) for name,gp in [('classical',False),('online_gp',True)]}
    # Serial truth is computed only after both predictors stop.
    ref = [1.]
    for _ in range(slices):
        ref.append(fine(ref[-1]))
    records = {}
    for name,(result,history) in trials.items():
        err = float(max(abs(result-ref)))
        assert err < 1e-6
        records[name] = dict(sweeps=len(history),max_endpoint_error=err,update_history=history)
    return records


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so the checks execute")
    results = {"python":platform.python_version(),"numpy":np.__version__}
    for key,check in [('01',hermite),('02',encoding),('03',balance),('04',bins),
                      ('05',transfer),('07',tiles),('08',film),('11',parareal)]:
        results[key] = check()
    output = json.dumps(results,indent=2,allow_nan=False)
    Path(__file__).with_name('checks.json').write_text(output+'\n')
    print(output)
