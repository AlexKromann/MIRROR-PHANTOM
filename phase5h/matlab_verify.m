% Independent symbolic and finite enumeration verification, no new toolbox dependencies.
root=fileparts(fileparts(mfilename('fullpath')));
syms a b x z w real
quadratic=simplify(w*(x+a*b-z)^2-w*(x-z)^2-(a^2*w*b^2-2*a*w*b*(z-x)));
assert(isAlways(quadratic==0));
syms alpha D c0 h real
c=c0;for k=1:5,c=simplify((1-alpha)*c+alpha*D);end
ewma=simplify(D-c-(D-c0)*(1-alpha)^5);assert(isAlways(ewma==0));
syms H1 H2 theta common n1 n2 t real
e1=H1*theta+common+n1;e2=H2*theta+common+n2;
average=simplify(t*e1+(1-t)*e2-((t*H1+(1-t)*H2)*theta+common+t*n1+(1-t)*n2));assert(isAlways(average==0));
syms f1 f2 bias real
difference=simplify((f2+bias)-(f1+bias)-(f2-f1));assert(isAlways(difference==0));
rng(6809);maxerror=0;maxmean=0;
for k=1:1000
    z=randn(3,1);threshold=rand(3,1);mu=randn(3,1);G=randn(3,2);L=randn(2,3);
    formula=-inf;
    for j=1:2
        for sign=[-1 1]
            l=sign*L(j,:)';
            formula=max(formula,l'*z+abs(l)'*threshold-l'*mu+sum(abs(l'*G)));
        end
    end
    enumeration=-inf;
    for i=0:7
        hbits=2*double(bitget(i,1:3))'-1;
        for j=0:3
            gbits=2*double(bitget(j,1:2))'-1;
            enumeration=max(enumeration,max(abs(L*(z+threshold.*hbits-mu-G*gbits))));
        end
    end
    maxerror=max(maxerror,abs(formula-enumeration));assert(abs(formula-enumeration)<1e-10);
    % Two samples with exactly shared offset and independent interval errors.
    H=randn(2,2);a=rand();weights=[a,1-a];b=rand();n=rand(2,1);
    formula=sum(abs(weights*H))+b+weights*n;
    enumeration=-inf;
    for i=0:31
        v=2*double(bitget(i,1:5))'-1;
        enumeration=max(enumeration,weights*(H*v(1:2)+b*v(3)+n.*v(4:5)));
    end
    maxmean=max(maxmean,abs(formula-enumeration));assert(abs(formula-enumeration)<1e-10);
end
out=struct('version',version,'quadratic_zero',char(quadratic),'EWMA_zero',char(ewma),'shared_error_average_zero',char(average),'constant_bias_difference_zero',char(difference),'random_trials',1000,'maximum_support_enum_error',maxerror,'maximum_joint_mean_error',maxmean);
p=fullfile(root,'results','Phase-5H','matlab-verification.json');f=fopen(p,'w');fprintf(f,'%s',jsonencode(out,'PrettyPrint',true));fclose(f);disp(out);
