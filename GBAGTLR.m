function [pred_label,B,B_hat,Y,D] = GBAGTLR(paras,transform)
X = paras.X;
gamma = paras.gamma;
lambda = paras.lambda;
cls_num = paras.M;
n_cluster = paras.N;
mu = paras.mu;
theta = paras.theta; % LogDet 参数 Theta
gt = paras.Y; % 注意：这里其实没有用到gt做计算，只作为参数传入，如果有需要可以解注释
isCont = true; 
%------------Initializing parameters--------------
MaxIter = 150; 
innerMax = 10;
display = 0; % 设为0以减少PSO过程中的输出
epson = 1e-4;
BL = 64; % binary length
% [修改] 确保视图数量获取正确，兼容 1xV 或 Vx1
V = length(X); 
N = size(X{1},2);
% 初始化视图权重
weights = ones(1,V) / V; 
% Random initialization
rng('default')
sumB = 0;
for v=1:V
    rng(1);
    B{v}=randn(BL,N);
    C{v}=randn(BL,N);
    Y{v}=randn(BL,N);
    Q1{v}=zeros(BL,N);
    Q2{v}=zeros(BL,N);
    Q3{v}=zeros(BL,N);
    sumB=sumB+B{v};
end
U = cell(1,V);
UX = cell(1,V);
temp_B = cell(1,V);
temp_C = cell(1,V);
temp_Y = cell(1,V);
B_hat = sumB/V; 
rng(500)
D = B_hat(:,randsample(N, n_cluster));
[~,indx] = max( B_hat'*D,[],2);
G = sparse(indx,1:N,1,n_cluster,N,N);
XXT = cell(1,V);
for v= 1:V
    XXT{v} = X{v}*X{v}';
end
%------------End Initialization--------------
beta1 = 1e-3; max_beta1 =1e5; 
beta2 = 1e-3; max_beta2 =1e5; 
beta3 = 1e-4; max_beta3 =mu;
pho = 1.5;
% 预分配收敛记录数组
relChgBPath = zeros(1, MaxIter);
relChgCPath = zeros(1, MaxIter);
relChgYPath = zeros(1, MaxIter);
relChgBhatPath = zeros(1, MaxIter);
nr1_pre = 0; nr2_pre = 0; nr3_pre = 0;
for iter = 1:MaxIter
    B_pre = B;
    %---------Update U_v--------------
    for v = 1:V
        U{v} = B{v}*X{v}'/(XXT{v}+lambda*eye(size(X{v},1)));
        UX{v} = U{v}*X{v}; 
    end 
            
    %---------Update B_v--------------
    for v=1:V
         B{v}=(beta1*B_hat-Q1{v}+beta2*C{v}-Q2{v}+beta3*Y{v}-Q3{v}+UX{v})/(beta1+beta2+beta3+1);
         temp_B{v}=B{v}+Q1{v}/beta1;
         temp_C{v}=B{v}+Q2{v}/beta2;
         temp_Y{v}=B{v}+Q3{v}/beta3;
    end
    %---------Update B_hat (Weighted Fusion)--------------
    B_hat = zeros(BL, N);
    for v=1:V
        B_hat = B_hat + weights(v) * temp_B{v};
    end
    
    %---------Update Weights (Adaptive)--------------
    dist_vals = zeros(1, V);
    for v=1:V
        dist_vals(v) = norm(B_hat - temp_B{v}, 'fro')^2;
    end
    h = 1 ./ (2 * sqrt(dist_vals + eps)); 
    weights = h / sum(h); 
    
    % ================= [核心] Update C (LogDet Tensor Rank) =================
    C_tensor = cat(3, temp_C{:,:});     
    % 调用 LogDet 算子: 输入张量, 惩罚参数, 平滑参数 theta
    [temp_c] = prox_logdet(shiftdim(C_tensor, 2), gamma/beta2, theta);
    c = shiftdim(temp_c,1);
    for v=1:V
        C{v} = c(:,:,v);  
    end
    % ========================================================================
    
    %---------Update Y--------------%% low-frequency
    Fin = transform.L(end-n_cluster+1:end,:); 
    for v=1:V
          Y{v}= temp_Y{v}*Fin'*Fin;
    end
    
    %---------Update Q--------------%% 
    for v=1:V
        Q1{v}=Q1{v}+1.5*beta1*(B{v}-B_hat);  
        Q2{v}=Q2{v}+1.5*beta2*(B{v}-C{v});
        Q3{v}=Q3{v}+1.5*beta3*(B{v}-Y{v});  
    end
    
    % Check Convergence
    relChgB = zeros(1,V); relChgY = zeros(1,V);
    relChgC = zeros(1,V); relChgBhat = zeros(1,V);
    for v=1:V
        relChgB(v) = norm(B{v}- B_pre{v},'fro');
        relChgY(v) = norm(B{v}- Y{v},'fro');
        relChgC(v) = norm(B{v}- C{v},'fro');
        relChgBhat(v) = norm(B{v}- B_hat,'fro');
    end
   
    relChgBPath(iter) = max(relChgB);
    relChgCPath(iter) = max(relChgC);
    relChgYPath(iter) = max(relChgY);
    relChgBhatPath(iter) = max(relChgBhat);
    
    if (iter > 150) || ( relChgBPath(iter) < epson ) 
          if display, disp(' !!!stopped by termination rule!!! '); end
          break;
    end
    
    %- continuation
    if isCont
       nr1=relChgBhatPath(iter);
       nr2=relChgCPath(iter);
       nr3=relChgYPath(iter);  
       if iter >1 && nr1 > 0.95* nr1_pre
          beta1 = min(beta1*pho,max_beta1); 
       end
       if iter >1 && nr2 > 0.95* nr2_pre
          beta2 = min(beta2*pho,max_beta2); 
       end
       if iter >1 && nr3 > 0.95* nr3_pre
          beta3 = min(beta3*pho,max_beta3); 
       end
       nr1_pre =nr1;  nr2_pre =nr2;  nr3_pre =nr3;   
    end    
end
%---------Update D and G--------------
for iterInner = 1:innerMax
    D = fillmissing( normalize(B_hat*G'),'constant',1);        
    mu_inner = .01; 
    for iterIn = 1:3
        grad = -B_hat*G';
        D    = fillmissing(normalize(D-1/mu_inner*grad),'constant',1);             
    end
    
    [~,indx] = max( B_hat'*D,[],2);
    G = sparse(indx,1:N,1,n_cluster,N,N);
end
[~,pred_label] = max(G,[],1);
D = D(:,1:cls_num);
end
% ================= [LogDet Tensor Rank 近端算子] =================
function [X] = prox_logdet(Y, rho, theta)
% 求解: min_X 0.5*||X-Y||_F^2 + rho * ||X||_LogDet
% 策略: 频域 SVD + 迭代加权收缩
[n1,n2,n3] = size(Y);
max12 = max(n1,n2);
X = zeros(n1,n2,n3);
Y_fft = fft(Y,[],3); % 转换到傅里叶域
% 利用共轭对称性减少一半计算量
halfn3 = ceil((n3+1)/2);
for i = 1 : halfn3
    [U, S, V] = svd(Y_fft(:,:,i), 'econ');
    S = diag(S); % 获取奇异值向量
    
    % === 核心: LogDet 加权收缩 ===
    S_new = logdet_shrinkage(S, rho, theta); 
    % ===========================
    
    % 截断微小值以保持数值稳定性
    r = sum(S_new > max12 * eps(max(S_new)));
    
    % 重构切片
    if r > 0
        X_slice = U(:,1:r) * diag(S_new(1:r)) * V(:,1:r)';
    else
        X_slice = zeros(n1, n2);
    end
    X(:,:,i) = X_slice;
    
    % 处理共轭对称
    if i > 1 && i <= ceil((n3-1)/2) + 1
         % 计算对称索引
         conj_idx = n3 - i + 2; 
         if conj_idx <= n3
            X(:,:,conj_idx) = conj(X_slice);
         end
    end
end
X = ifft(X,[],3); % 转回实数域
end

function S_opt = logdet_shrinkage(S, rho, theta)
    % 求解标量问题: min_s 0.5(s - y)^2 + rho * log(1 + s / theta)
    % 使用迭代加权策略 (Reweighted Scheme)
    
    % 迭代求解 (通常 3 次即可达到很高精度)
    S_opt = S; % 初始化为原始奇异值
    for k = 1:3
        % === 根据新公式 log(1 + s/theta) 计算梯度权重 ===
        % 链式法则: f'(s) = (1 / (1 + s/theta)) * (1/theta)
        % 虽然数学上等价于 rho ./ (s + theta)，这里显式写出以对应新公式
        W = rho .* (1 ./ (1 + S_opt ./ theta + eps)) .* (1 ./ theta);
        
        % 加权软阈值收缩 (Weighted Soft Thresholding)
        % s_new = max(s_orig - w, 0)
        S_opt = max(S - W, 0);
    end
end

% ================= [辅助工具函数: tmprod] =================
function X = tmprod(T, U, mode)
    % 张量-矩阵乘积 (Tensor-Matrix Product)
    [n1, n2, n3] = size(T);
    if mode == 1
        % U: m x n1
        X = reshape(U * reshape(T, n1, []), size(U,1), n2, n3);
    elseif mode == 2
        % U: m x n2
        % 先置换到 mode-1，做乘法，再置换回来
        X = permute(tmprod(permute(T, [2 1 3]), U, 1), [2 1 3]);
    elseif mode == 3
        % U: m x n3
        % T: n1 x n2 x n3 -> X: n1 x n2 x m
        m = size(U,1);
        X = zeros(n1, n2, m);
        % 这里简化为循环实现，确保三维通用性
        for i = 1:m
            temp = zeros(n1, n2);
            for j = 1:n3
                temp = temp + T(:,:,j) * U(i,j);
            end
            X(:,:,i) = temp;
        end
    end
end