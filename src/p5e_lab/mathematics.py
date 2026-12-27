"""Shared-generator feasible sets, causal integral regressor and independent controls."""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from scipy.linalg import subspace_angles
from scipy.optimize import linprog,lsq_linear
from src.p5e_lab.protocol import P,OUT,verify
from src.p5_lab.rigid import arm_for
from phase5c.ambiguity import worlds
M=P['mathematics']

def design(seed,static=False):
    rng=np.random.default_rng(seed);arm=arm_for(3,1.05);duration=4.;times=np.linspace(0,duration,801)
    theta=rng.uniform(-.9,.9,3);amp=np.array([.35,.25,.18]) if not static else np.zeros(3)
    w=np.array([1.9,2.8,3.7]);phase=rng.uniform(-2,2,3)
    q=theta+amp*np.sin(times[:,None]*w+phase);v=amp*w*np.cos(times[:,None]*w+phase);a=-amp*w*w*np.sin(times[:,None]*w+phase)
    H=[];B=[];Vs=[];err=[]
    for k in range(20):
        ix=slice(40*k,40*k+41);t=times[ix];qq=q[ix];vv=v[ix];aa=a[ix]
        p=[];g=[];J=[];direct=[]
        for x,y,z in zip(qq,vv,aa):
            mp,mg,Bt=arm.payload_momentum(x,y);p.append(mp);g.append(mg);J.append(Bt);direct.append(arm.payload_inverse(x,y,z))
        dt=t[-1]-t[0]
        h=(p[-1]-p[0]-np.trapezoid(g,x=t,axis=0))/dt
        H.append(h);B.append(np.trapezoid(J,x=t,axis=0)/dt);Vs.append(np.trapezoid(vv,x=t,axis=0)/dt)
        err.append(float(np.max(abs(h*dt-np.trapezoid(direct,x=t,axis=0)))))
    return np.array(H),np.array(B),np.array(Vs),max(err)

def rank_projection(X,N):
    A=np.asarray(X);N=np.asarray(N);s=np.linalg.svd(A,compute_uv=False)
    U,d,_=np.linalg.svd(N,full_matrices=False)
    U=U[:,d>max(1e-10,1e-9*np.linalg.norm(N))]
    projected=A-U@(U.T@A);sv=np.linalg.svd(projected,compute_uv=False)
    r=int(np.sum(sv>max(1e-10,1e-9*np.linalg.norm(A))))
    angles=subspace_angles(A,N) if np.linalg.norm(A)>0 and np.linalg.norm(N)>0 else []
    return dict(rank=r,singular=sv.tolist(),full_singular=s.tolist(),min_angle_deg=float(np.degrees(min(angles))) if len(angles) else None)

def generator(H,B,V,case,reference=None,per_block=False):
    """r_ID = H*m + V*d - B*F, shared m,d, per-block F, optional reference bias."""
    K,n=H.shape;D=2*K if per_block else 2
    A=np.zeros((K*n,D+2*K+(2 if reference is not None else 0)))
    bounds=([(0,.25),(0,.035)]*K if per_block else [(0,.25),(0,.035)])
    if case in ('nominal','external'):bounds=[(0,0)]*D
    force_bounds=[(-.6,.6)]*2*K if case in ('external','both') else [(0,0)]*2*K
    bounds+=force_bounds
    if reference is not None:bounds += [(-.2,.2)]*2
    for k in range(K):
        rows=slice(k*n,(k+1)*n);col=2*k if per_block else 0
        A[rows,col]=H[k];A[rows,col+1]=V[k];A[rows,D+2*k:D+2*k+2]=-B[k]
    return A,bounds,D

def lp(H,B,V,y,case,reference=None,per_block=False):
    A,bounds,D=generator(H,B,V,case,reference,per_block);y=y.ravel();eps=M['bounded_noise_Nm']
    inequalities=np.vstack((A,-A));rhs=np.r_[y+eps,-y+eps]
    if reference is not None:
        eq=np.zeros((len(H)*2,A.shape[1]))
        for k in range(len(H)):eq[2*k:2*k+2,D+2*k:D+2*k+2]=np.eye(2);eq[2*k:2*k+2,-2:]=np.eye(2)
        inequalities=np.vstack((inequalities,eq,-eq));rhs=np.r_[rhs,reference.ravel()+.004,-reference.ravel()+.004]
    def solve(obj):
        result=linprog(obj,A_ub=inequalities,b_ub=rhs,bounds=bounds,method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if not result.success:return dict(success=False,status=int(result.status),message=result.message)
        x=result.x;violation=max(float(np.max(inequalities@x-rhs)),max(lo-v for v,(lo,hi) in zip(x,bounds)),max(v-hi for v,(lo,hi) in zip(x,bounds)),0.)
        if violation>M['solver_primal_gate']:return dict(success=False,status=5,message='primal residual')
        return dict(success=True,x=x.tolist(),violation=violation,value=float(obj@x))
    zero=solve(np.zeros(A.shape[1]));out=dict(feasible=zero['success'],witness=zero)
    if zero['success'] and not per_block and case=='both':
        obj=np.zeros(A.shape[1]);obj[0]=1;lo=solve(obj);hi=solve(-obj)
        if lo['success'] and hi['success']:
            out['mass_interval_kg']=[lo['x'][0],hi['x'][0]];out['mass_diameter_kg']=hi['x'][0]-lo['x'][0]
            out['mass_witnesses']=[lo,hi]
        f=[]
        for axis in (0,1):
            obj=np.zeros(A.shape[1]);obj[D+axis:D+2*len(H):2]=1/len(H)
            lo=solve(obj);hi=solve(-obj)
            if lo['success'] and hi['success']:f.append([lo['value'],-hi['value']])
        out['mean_force_intervals_N']=f
    return out

def verdict(h):
    if not h['both']['feasible']:return 'inconsistent'
    if h['nominal']['feasible']:return 'nominal-compatible'
    if h['internal']['feasible'] and h['external']['feasible']:return 'ambiguous'
    if h['internal']['feasible']:return 'internal-only-compatible'
    if h['external']['feasible']:return 'external-only-compatible'
    return 'combined-or-mismatch'

def fit(H,B,V,y,cut):
    X=np.column_stack((H.ravel(),V.ravel(),-B.reshape(-1,2)));y=y.ravel();n=H.shape[1];i=cut*n
    X0=X[:i];z=y[:i];test=X[i:];actual=y[i:]
    models={}
    def add(name,w,start):models[name]=dict(parameters=w.tolist(),mass_kg=float(w[0]),train_RMSE_Nm=float(np.sqrt(np.mean((X0@w-z)**2))),future_RMSE_Nm=float(np.sqrt(np.mean((test@w-actual)**2))),wall_s=perf_counter()-start)
    add('fixed_nominal',np.zeros(4),perf_counter())
    start=perf_counter();ols=np.linalg.lstsq(X0,z,rcond=1e-9)[0];add('ols',ols,start)
    start=perf_counter();bounded=lsq_linear(X0,z,bounds=([0,0,-.6,-.6],[.25,.035,.6,.6]),tol=1e-10);add('bounded_ls',bounded.x,start)
    start=perf_counter();N=X0[:,2:];U,d,_=np.linalg.svd(N,full_matrices=False);U=U[:,d>max(1e-10,1e-9*np.linalg.norm(N))]
    A=X0[:,:2];p=A-U@(U.T@A);target=z-U@(U.T@z)
    x=lsq_linear(p,target,bounds=([0,0],[.25,.035]),tol=1e-10).x
    f=np.linalg.lstsq(N,z-A@x,rcond=1e-9)[0];add('projected_constant_force',np.r_[x,f],start)
    start=perf_counter();theta=np.zeros(2);w=np.zeros_like(z)
    for _ in range(40):
        theta=lsq_linear(A,z-w,bounds=([0,0],[.25,.035]),tol=1e-10).x
        residual=(z-A@theta).reshape(-1,n);norm=np.linalg.norm(residual,axis=1)
        w=(residual*np.maximum(0,1-M['sparse_penalty_Nm']/np.maximum(norm,1e-15))[:,None]).ravel()
    add('group_sparse',np.r_[theta,0.,0.],start)
    models['group_sparse']['training_sparse_effective_Nm']=w.reshape(-1,n).tolist()
    models['group_sparse']['train_RMSE_with_sparse_Nm']=float(np.sqrt(np.mean((z-A@theta-w)**2)))
    return models,rank_projection(X0[:,:2]*[.05,.02],X0[:,2:]*.2)

def case_data(seed,tag):
    rng=np.random.default_rng(seed+10000);H,B,V,err=design(seed,tag in ('insufficient_excitation','exact_equivalent'))
    mass=.07 if tag in ('payload','combined','common_bias','insufficient_excitation','exact_equivalent') else 0.;d=.025 if tag=='drive_degradation' else 0.
    F=np.zeros((20,2))
    if tag=='transient':F[6:9]=[.3,-.23]
    if tag in ('persistent','combined'):F[:]=[.13,-.28]
    if tag=='common_bias':F[:]=[.12,-.23]
    y=H*mass+V*d-np.einsum('kij,kj->ki',B,F)
    if tag=='exact_equivalent':
        # Observationally identical mass world versus external force-only world.
        # H=J^T [0,g], force change -m*g; 30g inside ±0.6 N.
        mass=.03;F[:]=0.;y=H*mass
    y+=rng.uniform(-.003,.003,y.shape)
    reference=F+rng.uniform(-.002,.002,F.shape)
    if tag=='common_bias':reference += [.16,-.08];y+=H*.025
    return H,B,V,y,reference,dict(mass=mass,damping=d,force=F.tolist(),integral_error_Nms=err)

def controls():
    A=np.array([[1.,1.],[0.,0.],[0.,0.]]);N=np.array([[0.],[1.],[0.]])
    angle=rank_projection(A,N);assert angle['min_angle_deg']>89 and angle['rank']==1
    weak=rank_projection(np.diag([1.,1e-8,0.])[:,:2],np.array([[0.],[0.],[1.]]))
    # Affine box/zonotope membership at each sample vs shared coefficient across time.
    samplewise=all(abs(k)<=1 for k in (1.,-1.));r=linprog([0.],A_eq=[[1.],[1.]],b_eq=[1.,-1.],bounds=[(-1.,1.)],method='highs')
    assert samplewise and not r.success
    # Fixed terminal position: a_tip=0; point mass gravity torque and equivalent force agree.
    rng=np.random.default_rng(6510);J=rng.normal(size=(7,3));p=J@np.array([0.,0.,9.81]);force=J@np.array([0.,0.,-9.81])
    fixed_tool=float(np.max(abs(p+force)));assert fixed_tool<1e-12
    # Nonconstant mass matrix: M=a+bq with q=t,v=1, C=b/2.
    b=.2;true=.5*b;correct=b-.5*b;wrong=b+.5*b
    pair=[]
    for n in (2,3,4):
        w=worlds(n,.03);pair.append(dict(n=n,link_error=w['link_error_Nm'],mesh_error=w['mesh_error_Nm']))
    return dict(principal_rank_counterexample=angle,weak_principal_condition=weak,samplewise_inside=samplewise,shared_feasible=r.success,fixed_tool_payload_force_error_Nm=fixed_tool,
                integral_coriolis=dict(true=true,correct=correct,wrong=wrong),static_gravity_fisher_information=9.81**2*.2**2/.01**2,phase5c_exact_pair=pair)

def main():
    verify();rows=[]
    for seed in M['seeds_dev']+M['seeds_heldout']:
        for tag in M['scenarios']:
            H,B,V,y,reference,truth=case_data(seed,tag);assert truth['integral_error_Nms']<M['integral_gate_Nms']
            models,rank=fit(H,B,V,y,12)
            for v in models.values():v['mass_error_kg']=abs(v['mass_kg']-truth['mass'])
            groups={}
            for tier,ref in [('unreferenced',None),('faultaware_reference',reference)]:
                t=perf_counter();hyp={k:lp(H,B,V,y,k,ref) for k in ('nominal','internal','external','both')}
                envelope=lp(H,B,V,y,'internal',ref,per_block=True)
                groups[tier]=dict(hypotheses=hyp,decision=verdict(hyp),samplewise_internal_feasible=envelope['feasible'],wall_s=perf_counter()-t)
            rows.append(dict(seed=seed,tag=tag,truth=truth,fit=models,rank=rank,groups=groups,H=H.tolist(),B=B.tolist(),V=V.tolist(),y=y.tolist(),reference=reference.tolist()))
    out=dict(controls=controls(),rows=rows)
    (OUT/'mathematical-experiments.json').write_text(json.dumps(out,indent=2))
    print('controls',out['controls'])
    for r in rows:
        if r['seed'] in M['seeds_heldout']:print(r['seed'],r['tag'],r['groups']['unreferenced']['decision'],r['groups']['faultaware_reference']['decision'])
if __name__=='__main__':main()
