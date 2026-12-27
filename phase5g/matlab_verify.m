% Independent MATLAB symbolic and numerical checks of Phase 5G derivations.
root=fileparts(fileparts(mfilename('fullpath')));
syms a v1 v2 x1 x2 z1 z2 w11 w12 w22 D b0 h gamma alpha0 target e1 e2 e3 real
W=[w11 w12; w12 w22];v=[v1;v2];x=[x1;x2];z=[z1;z2];
delta=simplify((x+a*v-z)'*W*(x+a*v-z)-(x-z)'*W*(x-z)- (a^2*v'*W*v-2*a*v'*W*(z-x)));
assert(isAlways(delta==0));
b=b0;
for k=1:5,b=simplify((1-a)*b+a*D);end
ewma=simplify(D-b-(D-b0)*(1-a)^5);assert(isAlways(ewma==0));
alpha3=alpha0+gamma*(target-e1)+gamma*(target-e2)+gamma*(target-e3);
aci=simplify((alpha0-alpha3)/gamma-(e1+e2+e3-3*target));assert(isAlways(aci==0));
% Independent random box support / worst-corner nonincrease check.
rng(6700);valid=0;bad=0;maxsafe=-inf;maxdelta=0;
for k=1:1000
    lo=-rand(3,1);hi=rand(3,1);theta0=3*rand(3,1)-1.5;A=randn(3);W=A'*A+.1*eye(3);v=randn(3,1);c=W*v;
    support=sum(min(c.*lo,c.*hi));d=v'*W*v;cap=max(0,2*(support-c'*theta0)/d);
    if cap>1e-9
        valid=valid+1;worst=lo;worst(c<0)=hi(c<0);
        q=theta0+.8*cap*v;before=(theta0-worst)'*W*(theta0-worst);after=(q-worst)'*W*(q-worst);
        maxsafe=max(maxsafe,after-before);if after-before>1e-9,bad=bad+1;end
        q2=theta0+1.02*cap*v;maxdelta=max(maxdelta,(q2-worst)'*W*(q2-worst)-before);
    end
end
assert(bad==0);
out=struct('version',version,'symbolic_quadratic_zero',char(delta),'symbolic_EWMA_zero',char(ewma),'symbolic_ACI_zero',char(aci),'tests',1000,'positive_caps',valid,'violations',bad,'maximum_safe_worst_corner_loss_difference',maxsafe,'maximum_overstep_increase',maxdelta);
p=fullfile(root,'results','Phase-5G','matlab-verification.json');f=fopen(p,'w');fprintf(f,'%s',jsonencode(out,'PrettyPrint',true));fclose(f);disp(out);
