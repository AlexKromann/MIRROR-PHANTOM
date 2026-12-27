"""Conditional shared parameter and force regions, equivalent constrained generator LP."""
from time import perf_counter
import numpy as np
from scipy.optimize import linprog,lsq_linear
from src.p5b_lab.regions import construct,extrema
from src.p5f_lab.protocol import P
I=P['identification']

def problem(blocks,points,n,tier):
    K=len(blocks);size=2+2*K+2;bias=2+2*K;N=[];rhs=[]
    bounds=[(0.,.25),(0.,.035)]+[(-.6,.6)]*2*K+[(-.2,.2)]*2
    if tier!='faultaware_reference':bounds[-2:]=[(0.,0.)]*2
    def row():return np.zeros(size)
    def slab(a,y,e):N.extend([a,-a]);rhs.extend([y+e,-y+e])
    for k,b in enumerate(blocks):
        if b['torque'] is None:return None
        seq=int(b['sequence']);start=seq-40
        pts=[p for p in points if start<=p['sequence']<=seq]
        has_ref=tier!='torque_only' and len(pts)==41 and all('force' in p and 'witness' in p for p in pts)
        if tier!='torque_only' and not has_ref:return None
        if has_ref:
            t=np.array([p['t'] for p in pts]);span=t[-1]-t[0]
            product=np.trapezoid(np.array([p['B']@p['force'] for p in pts]),x=t,axis=0)/span
            radius=.004*np.trapezoid(np.array([np.sum(abs(p['B']),axis=1) for p in pts]),x=t,axis=0)/span
        for j in range(n):
            a=row();a[0]=b['H'][j];a[1]=b['v'][j]
            if has_ref:
                a[bias:]=b['B'][j];y=b['torque'][j]-b['b'][j]+product[j];err=.025+.003+radius[j]
            else:
                a[2+2*k:4+2*k]=-b['B'][j];y=b['torque'][j]-b['b'][j]
                err=.025+.003+float(b['force_variation_radius'][j])*15/.8
            slab(a,y,err)
        if has_ref:
            for ref in (b['force'],b['witness']):
                for j in range(2):
                    a=row();a[2+2*k+j]=1.;a[bias+j]=1.;slab(a,float(ref[j]),.004)
    return dict(A=np.array(N),y=np.array(rhs),bounds=bounds,nblocks=K)

def solve(P,obj,sign=1.,generator=False,force_min=False):
    A=P['A'];y=P['y'];bounds=P['bounds'];obj=np.asarray(obj)*sign
    if generator:
        lo,hi=np.array(bounds).T;c=(lo+hi)/2;g=(hi-lo)/2
        res=linprog(obj*g,A_ub=A*g,b_ub=y-A@c,bounds=[(-1,1)]*len(c),method='highs-ipm',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'ipm_optimality_tolerance':1e-10})
        x=c+g*res.x if res.success else None
    else:
        res=linprog(obj,A_ub=A,b_ub=y,bounds=bounds,method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9});x=res.x if res.success else None
    if not res.success:return dict(status=int(res.status),message=str(res.message))
    error=max(float(np.max(A@x-y)),max(lo-v for v,(lo,hi) in zip(x,bounds)),max(v-hi for v,(lo,hi) in zip(x,bounds)),0.)
    if error>1e-7:return dict(status=5,message='independent primal residual failed',error=error)
    return dict(status=0,value=float(obj@x/sign),x=x.tolist(),primal_error=error)

def interval(p,obj):
    a=solve(p,obj);b=solve(p,obj,-1);c=solve(p,obj,generator=True);d=solve(p,obj,-1,True)
    status='feasible' if a['status']==b['status']==0 else ('infeasible' if a['status']==2 or b['status']==2 else 'solver_failure')
    out=dict(status=status,slab=[a,b],generator=[c,d],agree=False)
    if status=='feasible':
        out['interval']=[a['value'],b['value']];out['width']=b['value']-a['value']
        out['agree']=c['status']==d['status']==0 and abs(c['value']-a['value'])<1e-7 and abs(d['value']-b['value'])<1e-7
    else:out['agree']=all(x['status']==2 for x in [a,b,c,d])
    return out

def minimum_force(p):
    A=p['A'];y=p['y'];size=A.shape[1];K=p['nblocks'];rows=[]
    for j in range(2,2+2*K):
        for sign in (-1.,1.):
            r=np.zeros(size+1);r[j]=sign;r[-1]=-1;rows.append(r)
    aug=dict(A=np.vstack((np.column_stack((A,np.zeros(len(A)))),rows)),y=np.r_[y,np.zeros(len(rows))],bounds=p['bounds']+[(0.,.6)])
    obj=np.zeros(size+1);obj[-1]=1
    return solve(aug,obj)

def regions(blocks,points,n):
    out={}
    for tier in ('torque_only','trusted_reference','faultaware_reference'):
        start=perf_counter();p=problem(blocks,points,n,tier)
        if p is None:out[tier]=dict(status='unavailable');continue
        size=p['A'].shape[1];obj=np.zeros(size);obj[0]=1
        mass=interval(p,obj);lo,hi=np.array(p['bounds']).T
        hull_max=np.sum(np.where(p['A']>=0,p['A']*hi,p['A']*lo),axis=1)
        hull_min=np.sum(np.where(p['A']>=0,p['A']*lo,p['A']*hi),axis=1)
        record=dict(status=mass['status'],mass=mass,independent_row_hull_compatible=bool(np.all(hull_min<=p['y']+1e-9)))
        if mass['status']=='feasible':
            force=[];K=p['nblocks']
            for j in range(2):
                obj=np.zeros(size);obj[2+j:2+2*K:2]=1/K;force.append(interval(p,obj))
            minimum=minimum_force(p);ml=mass['interval'][0];fl=minimum.get('value')
            qualified=bool(mass['agree'] and all(x['agree'] and x['status']=='feasible' for x in force) and minimum['status']==0)
            record.update(mean_force=force,minimum_max_abs_force=minimum,conditional_mechanical_required=bool(qualified and ml>.025),
                          conditional_external_required=bool(qualified and fl>.05),certificate_qualified=qualified)
            if not qualified:record['decision']='solver-unqualified'
            elif record['conditional_mechanical_required'] and record['conditional_external_required']:record['decision']='both-required'
            elif record['conditional_mechanical_required']:record['decision']='mechanical-required-other-unresolved'
            elif record['conditional_external_required']:record['decision']='external-required-other-unresolved'
            else:record['decision']='ambiguous-or-nominal'
        else:record['decision']='inconsistent' if mass['status']=='infeasible' else 'solver-unavailable'
        record['wall_s']=perf_counter()-start;out[tier]=record
    # Preserve original Phase5B coupled and torque/fault-aware LP with its stricter slew prior.
    historical={}
    for tier in ('coupled','torque_only','faultaware_torque','torque'):
        start=perf_counter();r=extrema(construct(blocks,n,tier),{'m':1},verify_solver=True);r['wall_s']=perf_counter()-start;historical[tier]=r
    return dict(reduced=out,historical=historical,adaptation='HOLD')

def matrix(blocks,mode):
    X=np.vstack([np.column_stack((b['H'],b['v'],-b['B'])) for b in blocks])
    y=np.concatenate([(b['motor_balance'] if mode=='motor' else b['torque'])-b['b'] for b in blocks])
    return X,y
def fits(blocks,n):
    train=[b for b in blocks if b['t']<=I['fit_cutoff_s']];test=[b for b in blocks if b['start']>=I['fit_cutoff_s']]
    out={}
    if len(train)<3 or not test:return dict(unavailable=True)
    for mode in ('motor','independent_torque'):
        if mode=='independent_torque' and not all(b['torque'] is not None for b in train+test):continue
        X,y=matrix(train,mode);Z,z=matrix(test,mode);scale=np.maximum(np.sqrt(np.mean(X**2,axis=0)),1e-6);A=X/scale
        lo=np.array([0.,0.,-.6,-.6]);hi=np.array([.25,.035,.6,.6]);models={}
        def record(k,x,start):
            models[k]=dict(parameters=x.tolist(),mass_kg=float(x[0]),physical_mass=bool(0<=x[0]<=.25),train_RMSE_Nm=float(np.sqrt(np.mean((X@x-y)**2))),test_RMSE_Nm=float(np.sqrt(np.mean((Z@x-z)**2))),wall_s=perf_counter()-start)
        record('fixed_nominal',np.zeros(4),perf_counter())
        start=perf_counter();ls=np.linalg.lstsq(A,y,rcond=1e-9)[0];record('ols',ls/scale,start)
        start=perf_counter();bounded=lsq_linear(A,y,bounds=(lo*scale,hi*scale),tol=1e-10);record('bounded_ls',bounded.x/scale,start)
        start=perf_counter();x=bounded.x;residual=y-A@x;robust=max(.003,1.4826*np.median(abs(residual-np.median(residual))))
        for _ in range(15):
            w=np.sqrt(np.minimum(1.,1.345*robust/np.maximum(abs(y-A@x),1e-12)));x=lsq_linear(A*w[:,None],y*w,bounds=(lo*scale,hi*scale),tol=1e-10).x
        record('bounded_huber',x/scale,start)
        start=perf_counter();U=X[:,:2];d=np.zeros_like(y);x=np.zeros(2)
        for _ in range(40):
            x=lsq_linear(U,y-d,bounds=(lo[:2],hi[:2]),tol=1e-10).x
            r=(y-U@x).reshape(-1,n);norm=np.linalg.norm(r,axis=1);d=(r*np.maximum(0.,1-.012/np.maximum(norm,1e-15))[:,None]).ravel()
        record('group_sparse',np.r_[x,0.,0.],start)
        start=perf_counter();N=X[:,2:];Q,s,_=np.linalg.svd(N,full_matrices=False);Q=Q[:,s>max(1e-10,1e-9*np.linalg.norm(N))]
        H=X[:,:2];B=H-Q@(Q.T@H);target=y-Q@(Q.T@y);x=lsq_linear(B,target,bounds=(lo[:2],hi[:2]),tol=1e-10).x;f=np.linalg.lstsq(N,y-H@x,rcond=1e-9)[0]
        record('projected_constant_force',np.r_[x,f],start)
        models['projected_constant_force']['scaled_singular_values']=np.linalg.svd(B*np.array([.05,.02]),compute_uv=False).tolist()
        out[mode]=dict(models=models,train_blocks=len(train),test_blocks=len(test))
    return out
