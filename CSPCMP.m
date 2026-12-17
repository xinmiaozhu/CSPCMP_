clc,clear,close all

warning('off', 'all');

fc=3e10;
Nx=17;
Ny=17;
N = Nx*Ny;
lambda=3*(10^8)/fc;
delta= lambda/2;
Lx=Nx*delta;
Ly=Ny*delta;
SNR = 15;

NRF = 16;
P = 16;

Nc = 10;
scale = pi/2;
anglespread = 20;
concentrationparameter = (212.9/anglespread)^2;

sigmaoverall = 0;

for nc = 1:Nc
[sigmaR_1D sigmaR_2D Y_huatu, X_huatu AngularspreadR kx_huatu ky_huatu set_of_lRx set_of_lRy matrix_lRx_lRy]=generate_variance(fc,concentrationparameter,1,scale,Lx,Ly);
sigmaoverall = sigmaoverall + sigmaR_1D;
end

xiR = length(sigmaoverall);
rnd = exp(j*2*pi*rand(xiR,1));
h_a = sigmaoverall'.*rnd;
h_a = h_a/max(max(abs(h_a)));

Psi = jieshouDFT(fc,Lx,Ly,delta);

C = exp(j*2*pi*rand(P*NRF,N));

Phi = zeros(P*NRF, P*NRF); 

for p = 1 : P
    phi = 2 * pi * rand();
    block = exp(1j * phi) * eye(NRF);
    idx = (p-1)*NRF + (1:NRF);
    Phi(idx, idx) = block;
end

y = Phi*C*Psi*h_a;
y = AWGN(y,SNR);

[sparsity, main_indices] = sparsityanalysis(h_a,0.997);
            
K = sparsity                 
Ninner = 30;
tol = 1e-6;

A_all = zeros(P*NRF, size(Psi, 2));
for p = 1:P
    idx = (p-1)*NRF + (1:NRF);
    C_p = C(idx, :);                
    A_all(idx, :) = C_p * Psi;      
end

edge_tou=[];
edge_wei=[];
xmaxR = round(Nx-1)/2;
ymaxR = round(Ny-1)/2;

vv=1;

for uu = 1:xiR
        %lRx - 1
        if set_of_lRx(uu) >= 1-xmaxR
            if matrix_lRx_lRy(set_of_lRx(uu)-1+xmaxR+1,set_of_lRy(uu)+ymaxR+1) ~= 0
                edge_tou = [edge_tou,uu+vv*xiR-xiR];
                edge_wei = [edge_wei,matrix_lRx_lRy(set_of_lRx(uu)-1+xmaxR+1,set_of_lRy(uu)+ymaxR+1)+vv*xiR-xiR];
            end
        end
        %lRx + 1
        if set_of_lRx(uu) <= xmaxR-1 
           if matrix_lRx_lRy(set_of_lRx(uu)+1+xmaxR+1,set_of_lRy(uu)+ymaxR+1) ~= 0
                edge_tou = [edge_tou,uu+vv*xiR-xiR];
                edge_wei = [edge_wei,matrix_lRx_lRy(set_of_lRx(uu)+1+xmaxR+1,set_of_lRy(uu)+ymaxR+1)+vv*xiR-xiR];
            end
        end
        %lRy - 1
        if set_of_lRy(uu) >= 1-ymaxR
            if matrix_lRx_lRy(set_of_lRx(uu)+xmaxR+1,set_of_lRy(uu)-1+ymaxR+1) ~= 0
                edge_tou = [edge_tou,uu+vv*xiR-xiR];
                edge_wei = [edge_wei,matrix_lRx_lRy(set_of_lRx(uu)+xmaxR+1,set_of_lRy(uu)-1+ymaxR+1)+vv*xiR-xiR];
            end
        end
        %lRy + 1
        if set_of_lRy(uu) <= ymaxR-1 
           if matrix_lRx_lRy(set_of_lRx(uu)+xmaxR+1,set_of_lRy(uu)+1+ymaxR+1) ~= 0
                edge_tou = [edge_tou,uu+vv*xiR-xiR];
                edge_wei = [edge_wei,matrix_lRx_lRy(set_of_lRx(uu)+xmaxR+1,set_of_lRy(uu)+1+ymaxR+1)+vv*xiR-xiR];
            end
        end
end

binaryha = zeros(size(h_a(:)));
binaryha(main_indices) = 1;

ones_idx = find(binaryha == 1);

G = graph(edge_tou, edge_wei);

G_sub = subgraph(G, ones_idx);

bins = conncomp(G_sub);

cluster_sizes = histcounts(bins, 1:max(bins)+1);

fprintf('There are %d non-zero clusters.\n', length(cluster_sizes));
for i = 1:length(cluster_sizes)
    fprintf('%d-th cluster comprises %d non-zero entries.\n', i, cluster_sizes(i));
end

[x_hat, support_hat, phi_hat, nmse_cspcmp] = cspcmp_partially_coherent(y, A_all, P, NRF, K, Ninner, tol, h_a,edge_tou,edge_wei);

fprintf('CSPCMP NMSE = %f\n', nmse_cspcmp);

[x_hat, support_hat, phi_hat, nmse_cspcmp_unknownk] = cspcmp_partially_coherent(y, A_all, P, NRF, NRF*P/2, Ninner, tol, h_a,edge_tou,edge_wei);

fprintf('CSPCMP NMSEunknownk = %f\n', nmse_cspcmp_unknownk);






function [x_hat, support_hat, phi_hat, nmse] = cspcmp_partially_coherent(y, A_all, P, M, K, Ninner, tol, true_x,edge_tou,edge_wei)
    Niter = 50;
    N = size(A_all, 2);
    MP = P * M;

    A_p = cell(P, 1);
    y_p = cell(P, 1);
    for p = 1:P
        idx = (p-1)*M + (1:M);
        A_p{p} = A_all(idx, :);
        y_p{p} = y(idx);
    end

    support_hat = [];
    support_hat_shangyici = [];
    x_hat = zeros(N, 1);
    phi_hat = zeros(P, 1);
    r_p = y_p; 

    for iter = 1:Niter
        score = zeros(N, 1);
        for k = 1:N
            s = 0;
            for p = 1:P
                s = s + abs(A_p{p}(:, k)' * r_p{p});
            end
            score(k) = s;
        end


        cap_source=score;
        cap_source=cap_source/sum(cap_source)*N;
        cap_sink=1./cap_source;
        set_index_source = [];
        set_index_source = [];
        concentrationrate = 50;
        while length(set_index_source)==N || length(set_index_source)==0
            cap_xianglin=concentrationrate; 
            [set_index_source,set_index_sink]=zuixiaoge(cap_source,cap_sink,cap_xianglin,edge_tou,edge_wei);
            if length(set_index_source)==N || length(set_index_source)==0
                concentrationrate=concentrationrate/2; 
            end
        end
        support_hat=[support_hat;set_index_source];
        support_hat=unique(support_hat); 


        x_Lambda = zeros(length(support_hat), 1);
        phi_hat = zeros(P, 1);

        for ell = 1:Ninner
            x_old = x_Lambda;

            for p = 1:P
                A_p_L = A_p{p}(:, support_hat);
                z = A_p_L * x_Lambda;
                phi_hat(p) = -angle(y_p{p}' * z);
            end

            lhs = zeros(length(support_hat), length(support_hat));
            rhs = zeros(length(support_hat), 1);
            for p = 1:P
                A_p_L = A_p{p}(:, support_hat);
                lhs = lhs + A_p_L' * A_p_L;
                rhs = rhs + exp(-1j * phi_hat(p)) * A_p_L' * y_p{p};
            end
            x_Lambda = lhs \ rhs;

            if norm(x_Lambda - x_old) / (norm(x_old) + eps) < tol
                break;
            end
        end

        w=x_Lambda;
        l=length(support_hat);
        for u = 1:l
            for v = 1:l-1
                if abs(w(v)) < abs(w(v+1))
                    t=support_hat(v);
                    support_hat(v)=support_hat(v+1);
                    support_hat(v+1)=t;
                    t=w(v);
                    w(v)=w(v+1);
                    w(v+1)=t;
                end
            end
        end
        total_energy = sum(abs(w).^2);
        cum_ratio = cumsum(abs(w).^2) / total_energy;
        num_elements = find(cum_ratio >= 0.99, 1, 'first');
        k=min([num_elements,round(MP/2),K]);
        support_hat=support_hat(1:k);
     
        x_Lambda = zeros(length(support_hat), 1);
        phi_hat = zeros(P, 1);

        for ell = 1:Ninner
            x_old = x_Lambda;

            for p = 1:P
                A_p_L = A_p{p}(:, support_hat);
                z = A_p_L * x_Lambda;
                phi_hat(p) = -angle(y_p{p}' * z);
            end

            lhs = zeros(length(support_hat), length(support_hat));
            rhs = zeros(length(support_hat), 1);
            for p = 1:P
                A_p_L = A_p{p}(:, support_hat);
                lhs = lhs + A_p_L' * A_p_L;
                rhs = rhs + exp(-1j * phi_hat(p)) * A_p_L' * y_p{p};
            end
            x_Lambda = lhs \ rhs;

            if norm(x_Lambda - x_old) / (norm(x_old) + eps) < tol
                break;
            end
        end

        w = x_Lambda;
        x_hat=zeros(N,1);
        for u = 1:k
            x_hat(support_hat(u))=w(u);
        end
        
        for p = 1:P
            A_p_L = A_p{p}(:, support_hat);
            r_p{p} = y_p{p} - exp(1j * phi_hat(p)) * A_p_L * x_Lambda;
        end
        
        if isequal(sort(support_hat),sort(support_hat_shangyici))
            fprintf("Stop at %d-th iteration.\n",iter);
            break;
        else
            support_hat_shangyici = support_hat;
        end
    end
    nmse = norm(abs(x_hat) - abs(true_x))^2 / norm(true_x)^2;
end

function [sparsity, main_indices] = sparsityanalysis(A,ratio)
    [r,c]=size(A);
    B=abs(A);
    n=r*c;
    vec=zeros(n,1);
    indices=zeros(n,1);
    
    for j = 1:c
        for i = 1:r
            pos = n+1-(j-1)*r-i;
            vec(pos)=B(i,j);
            indices(pos)=sub2ind([r,c], i, j); 
        end
    end
    
    [vec, sort_idx] = sort(vec);
    indices = indices(sort_idx);
    
    totalenergy=sum(vec.*vec);
    he=0;
    sparsity = 0;
    main_indices = [];
    
    for t = n:-1:1
        he=he+vec(t)*vec(t);
        if he > ratio*totalenergy
            sparsity = n+1-t;
            main_indices = indices(t:n);
            break;
        end
    end
    
    if sparsity == 0
        main_indices = [];
    end
end


function [variance Matrix_varianceR Y X z kx ky set_of_lx set_of_ly matrix_lx_ly] = generate_variance(fc,concentrationparameter,Nc,scale,Lx,Ly)
    if scale > pi/2 || scale <0.001
        error("invalid scale\n");
    end
    k=2*pi*fc/3/(10^8);
    lambda=3*(10^8)/fc;
    thetaR=0:0.0025:pi/2;
    phiR=0:0.01:2*pi;
    [T,P]=meshgrid(thetaR,phiR);
    kx=k*sin(T).*cos(P);
    ky=k*sin(T).*sin(P);
    z=zeros(629,629);
    for i = 1:Nc
        phiRi=unifrnd(0,2*pi);
        thetaRi=unifrnd(0,scale);
        zhishu=sin(T).*cos(P)*sin(thetaRi)*cos(phiRi)+sin(T).*sin(P)*sin(thetaRi)*sin(phiRi)+cos(T)*cos(thetaRi);
        z=z+concentrationparameter/4/pi/sinh(concentrationparameter).*exp(concentrationparameter*zhishu);
    end
    xmax=floor(Lx/lambda);
    ymax=floor(Ly/lambda);
    Matrix_varianceR=zeros(2*xmax+1,2*ymax+1);
    fangkuaineidedianshu=ones(2*xmax+1,2*ymax+1);
    for i = 1:629
        for j = 1:629
            xindex=floor(kx(i,j)*Lx/2/pi)+xmax+1;
            if xindex>2*xmax+1
                xindex=2*xmax+1;
            end
            if xindex<1
                xindex=1;
            end
            yindex=floor(ky(i,j)*Ly/2/pi)+ymax+1;
            if yindex>2*ymax+1
                yindex=2*ymax+1;
            end
            if yindex<1
                yindex=1;
            end
            Matrix_varianceR(xindex,yindex)=Matrix_varianceR(xindex,yindex)+z(i,j);
            fangkuaineidedianshu(xindex,yindex)=fangkuaineidedianshu(xindex,yindex)+1;
        end
    end
    Matrix_varianceR=Matrix_varianceR./fangkuaineidedianshu;
    xtemp=-xmax:xmax;
    ytemp=-ymax:ymax;
    [X,Y]=meshgrid(xtemp,ytemp);
    set_of_lx=[];
    set_of_ly=[];
    xiR=0;
    matrix_lx_ly = zeros(2*xmax+1,2*ymax+1);
    for lx = -xmax:xmax
        for ly = -ymax:ymax
            k_x=lx*lambda/Lx;
            k_y=ly*lambda/Ly;
            if k_x^2+k_y^2<1
                xiR = xiR + 1;
                set_of_lx=[set_of_lx lx];
                set_of_ly=[set_of_ly ly];
                matrix_lx_ly(lx+xmax+1,ly+ymax+1) = length(set_of_lx);
            end
        end
    end
    variance=zeros(1,xiR);
    for l = 1:xiR
        if set_of_lx(l)+xmax>0 && set_of_ly(l)+ymax>0
            variance(l)=Matrix_varianceR(set_of_lx(l)+xmax,set_of_ly(l)+ymax);
        end
    end
end

function x_noise=AWGN(x,SNR)
    [m n]=size(x);
    Eb=norm(x,2)^2/m/n;
    sigma=Eb/10^(SNR/10)/2;
    [size_x size_y]=size(x);
    x_noise=x+sqrt(sigma)*randn(size_x,size_y);
    x_noise=x_noise+j*sqrt(sigma)*randn(size_x,size_y);
end

function [set_index_source, set_index_sink] = zuixiaoge(cap_source, cap_sink, cap_xianglin, edge_tou, edge_wei)
    n_node = length(cap_sink);
    
    s = n_node + 1; 
    t = n_node + 2; 
    
    all_s = [];
    all_t = [];
    all_weights = [];
    
    all_s = [all_s, repmat(s, 1, n_node)];
    all_t = [all_t, 1:n_node];
    all_weights = [all_weights, cap_source'];
    
    all_s = [all_s, 1:n_node];
    all_t = [all_t, repmat(t, 1, n_node)];
    all_weights = [all_weights, cap_sink'];
    
    all_s = [all_s, edge_tou];
    all_t = [all_t, edge_wei];
    all_weights = [all_weights, repmat(cap_xianglin, 1, length(edge_tou))];
    
    G = digraph(all_s, all_t, all_weights);
    
    [~, ~, cs, ct] = maxflow(G, s, t);
    
    set_index_source = cs(cs <= n_node);  
    set_index_sink = ct(ct <= n_node);   
    
    set_index_source = sort(set_index_source);
    set_index_sink = sort(set_index_sink);
end

function PsiR = jieshouDFT(fc,LRx,LRy,delta)
    lambda=3*(10^8)/fc;
    if LRx < 0 || LRy < 0 ||delta < 0
        error('Illegal Input\n');
    end
    NRx=floor(LRx/delta); NRy=floor(LRy/delta); NR=NRx*NRy;
    k=2*pi*fc/3/(10^8);
    xiR=0; xmax=floor(LRx/2/delta); xmin=-xmax;
    ymax=floor(LRy/2/delta); ymin=-ymax;
    set_of_lx=[]; set_of_ly=[];
    for lx = xmin:xmax
        for ly = ymin:ymax
            kx=lx*lambda/LRx; ky=ly*lambda/LRy;
            if kx^2+ky^2<1
                xiR = xiR + 1;
                set_of_lx=[set_of_lx lx]; set_of_ly=[set_of_ly ly];
            end
        end
    end
    PsiR=zeros(NR,xiR);
    for nR = 1:NR
        if mod(nR,NRy)==0
            nRy=NRy; nRx=nR/NRy;
        else
            nRy = mod(nR,NRy); nRx = (nR-nRy)/NRy+1;
        end
        for l = 1:xiR
            lx=set_of_lx(l); ly=set_of_ly(l);
            PsiR(nR,l)=exp(j*(2*pi*lx*nRx*delta/LRx+2*pi*ly*nRy*delta/LRy))/sqrt(NR);
        end
    end
end


