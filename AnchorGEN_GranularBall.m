function [Z, M] = AnchorGEN_GranularBall(X, numAnchorLog2, ~)
% AnchorGEN_GranularBall_Adaptive
% 修改说明：
% 1. 移除了 numNearestAnchor 的硬性限制。
% 2. 引入 alpha 系数，基于粒球半径自适应构建图。
% 3. 增加保底策略，防止孤立点产生全0行。

    [N, Dim] = size(X);
    target_k = 2^numAnchorLog2;
    
    %% --- 1. 粒球初始化 ---
    Ball_Indices = cell(target_k, 1);
    Ball_Centers = zeros(target_k, Dim); 
    Ball_Radii   = zeros(target_k, 1);
    Ball_Priority= zeros(target_k, 1);
    
    % 初始球
    Ball_Indices{1} = (1:N)';
    Ball_Centers(1,:) = mean(X, 1);
    dists = sum((X - Ball_Centers(1,:)).^2, 2);
    Ball_Radii(1) = sqrt(max(dists));
    Ball_Priority(1) = Ball_Radii(1) * log(length(Ball_Indices{1}) + 1 + eps);
    
    num_balls = 1;
    
    %% --- 2. 迭代分裂 (PCA 主成分分裂) ---
    while num_balls < target_k
        [~, split_idx] = max(Ball_Priority(1:num_balls));
        
        parent_idx = Ball_Indices{split_idx};
        num_parent = length(parent_idx);
        
        if num_parent < 2
            Ball_Priority(split_idx) = -inf; 
            continue;
        end
        
        parent_data = X(parent_idx, :);
        
        % PCA 分裂逻辑
        try
            center_data = parent_data - mean(parent_data, 1);
            if num_parent > Dim
                [eig_vec, ~] = eigs(center_data' * center_data, 1);
            else
                [~, ~, eig_vec] = svds(center_data, 1);
            end
            proj = center_data * eig_vec;
            split_val = median(proj);
            labels = proj > split_val;
            
            if all(labels == 0) || all(labels == 1)
               labels(1:floor(end/2)) = 1; 
            end
        catch
            labels = zeros(num_parent, 1);
            labels(1:floor(end/2)) = 1;
        end
        
        % 更新球信息
        idx1 = parent_idx(labels == 0);
        c1 = mean(X(idx1, :), 1);
        r1 = sqrt(max(sum((X(idx1, :) - c1).^2, 2)));
        
        Ball_Indices{split_idx} = idx1;
        Ball_Centers(split_idx, :) = c1;
        Ball_Radii(split_idx) = r1;
        Ball_Priority(split_idx) = r1 * log(length(idx1) + 1 + eps);
        
        idx2 = parent_idx(labels == 1);
        c2 = mean(X(idx2, :), 1);
        r2 = sqrt(max(sum((X(idx2, :) - c2).^2, 2)));
        
        num_balls = num_balls + 1;
        Ball_Indices{num_balls} = idx2;
        Ball_Centers(num_balls, :) = c2;
        Ball_Radii(num_balls) = r2;
        Ball_Priority(num_balls) = r2 * log(length(idx2) + 1 + eps);
    end
    
    M = Ball_Centers; 
    
    %% --- 3. 自适应构建锚点图 Z (核心修改) ---
    
    % (A) 计算距离矩阵 (N x m)
    D_sq = MyEuDist2_Opt(X, M); 
    DistMatrix = sqrt(D_sq);

    % (B) 自适应连接掩膜
    % 规则：如果 Dist(i, j) <= Radius(j) * alpha，则连接
    % alpha 设为 1.2，允许稍微捕捉球体边缘外的点
    alpha = 1.2; 
    
    % 将 Radii 扩展为 N 行以便比较
    Radii_Mat = repmat(Ball_Radii', N, 1); 
    
    % 生成二值连接矩阵
    IsNeighbor = DistMatrix <= (Radii_Mat * alpha);
    
    % (C) 保底策略：防止死点 (没有任何连接的点)
    num_connections = sum(IsNeighbor, 2);
    no_neighbor_indices = find(num_connections == 0);
    
    if ~isempty(no_neighbor_indices)
        [~, nearest_idx] = min(D_sq(no_neighbor_indices, :), [], 2);
        % 使用线性索引强制连接最近的球
        linear_ind = sub2ind([N, num_balls], no_neighbor_indices, nearest_idx);
        IsNeighbor(linear_ind) = true;
    end
    
    % (D) 计算高斯核权重
    % 带宽策略：使用对应粒球的半径
    sigma_matrix = Radii_Mat;
    avg_R = mean(Ball_Radii);
    sigma_matrix(sigma_matrix < 1e-6) = avg_R; % 防止半径为0
    
    Scale = 2 * sigma_matrix.^2 + eps;
    Z_val = exp(-D_sq ./ Scale);
    
    % 应用连接掩膜 (只保留落入球内的连接)
    Z_val = Z_val .* IsNeighbor;
    
    % (E) 归一化
    sum_vals = sum(Z_val, 2) + eps;
    Z_val = Z_val ./ repmat(sum_vals, 1, num_balls);
    
    % 转为稀疏矩阵
    Z = sparse(Z_val);
end

% 辅助函数：优化的欧氏距离计算
function D = MyEuDist2_Opt(A, B)
    nA = sum(A.^2, 2);
    nB = sum(B.^2, 2);
    D = bsxfun(@plus, nA, nB') - 2 * (A * B');
    D(D < 0) = 0; 
end