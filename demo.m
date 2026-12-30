clear all; 
close all; 
clc;
warning off;

% ================= 路径设置 =================
% 请确保 'datasets', 'transform', 'Utility' 文件夹在当前目录下
addpath('datasets','transform', 'Utility');

% ================= 数据集设置 =================
% 在这里修改你要运行的数据集名称
ds = {'acm'}; 

% ================= [用户配置区] 固定参数设置 =================
% 请在这里为特定数据集设置最优参数 (Lambda, Gamma, Mu, Theta)
function params = get_fixed_params(dataName)
    switch dataName
        case 'CCV'
            params.lambda = 0.1; 
            params.gamma  = 0.001;
            params.mu     = 0.001;
            params.theta  = 1;
        case 'UCI'      
            params.lambda = 1; 
            params.gamma  = 1;
            params.mu     = 0.1;
            params.theta  = 0.1;
        case '100Leaves'      
            params.lambda = 1; 
            params.gamma  = 0.1;
            params.mu     = 0.0001;
            params.theta  = 0.1;
        case 'ACM'      
            params.lambda = 0.1; 
            params.gamma  = 1;
            params.mu     = 0.0001;
            params.theta  = 1;
        case 'Handwritten'   
            params.lambda = 1; 
            params.gamma  = 1;
            params.mu     = 0.001;
            params.theta  = 0.01;
        case 'Reuters-1200'      
            params.lambda = 1; 
            params.gamma  = 1;
            params.mu     = 0.001;
            params.theta  = 0.1;
        case 'Animal'   
            params.lambda = 0.01; 
            params.gamma  = 1;
            params.mu     = 1;
            params.theta  = 0.1;
        case 'Caltech256_fea'      
            params.lambda = 0.1; 
            params.gamma  = 0.1;
            params.mu     = 0.0001;
            params.theta  = 0.1;
    end
end

% 重复运行次数
repeats = 10; 

% ================= 主程序开始 =================

% 定义通用的表头
header_row = {'Dataset', 'Lambda', 'Gamma', 'Mu', 'Theta', ...
              'ACC (Mean±Std)', 'NMI (Mean±Std)', 'Purity (Mean±Std)', ...
              'Fscore (Mean±Std)', 'Precision (Mean±Std)', 'Recall (Mean±Std)', ...
              'ARI (Mean±Std)', 'Entropy (Mean±Std)', 'Time (Mean±Std)'};

for dsi = 1:length(ds)
    dataName = ds{dsi};    
    fprintf('\n======================================================\n');
    fprintf(' Processing Dataset: %s (Running %d times)\n', dataName, repeats);
    fprintf('======================================================\n');
    
    %% 1. 数据加载与预处理
    clear X Y y gt; 
    
    switch dataName
        case 'CCV', load('CCV.mat'); 
        case 'Caltech102', load('Caltech102.mat'); 
        case 'ALOI', load('ALOI.mat'); 
        case 'NUSWIDEOBJ', load('NUSWIDEOBJ.mat');
        case 'AwAfea', load('AwAfea.mat'); 
        case 'cifar10', load('cifar10.mat'); 
        case 'UCI', load('UCI.mat');
        otherwise
            if exist([dataName '.mat'], 'file')
                load([dataName '.mat']);
            else
                error(['Dataset file ' dataName '.mat not found!']);
            end
    end
    
    % --- 标签标准化 ---
    if ~exist('Y', 'var')
        if exist('y', 'var')
            Y = y; fprintf('Notice: Variable "y" -> "Y".\n');
        elseif exist('gt', 'var')
            Y = gt; fprintf('Notice: Variable "gt" -> "Y".\n');
        elseif exist('labels', 'var')
            Y = labels; fprintf('Notice: Variable "labels" -> "Y".\n');
        else
            error('Error: Cannot find label variable.');
        end
    end
    
    % --- 维度检查与转置 ---
    if size(X, 1) > size(X, 2)
        X = X'; 
        fprintf('Notice: Data transposed to 1xV format.\n');
    end
    
    V = length(X);
    N = length(Y);
    cls_num = length(unique(Y));
    X_raw = X; 
    
    %% 2. 图构建 GFT (Graph Fourier Transform)
    if ~exist('transform', 'dir')
        X1 = cell(1,V);
        for v=1:V
            X1{v}=normalize(X_raw{v},2);
        end
        X_pre = cat(2, X1{:,:}); 
        % 预聚类
        pred_label = litekmeans(X_pre, cls_num, 'MaxIter', 1000, 'Replicates', 3);
        options = [];
        options.NeighborMode = 'Supervised';
        options.gnd = pred_label;
        options.WeightMode = 'Binary';
        options.t = 1;
        W = constructW(X_pre, options);
        [Fin,S] = eig(full(W));
    else
        transform_file = strcat(dataName, '_','transform.mat');
        if exist(transform_file, 'file')
            load(transform_file);
        else
            X1 = cell(1,V);
            for v=1:V
                X1{v}=normalize(X_raw{v},2);
            end
            X_pre = cat(2, X1{:,:}); 
            pred_label = litekmeans(X_pre, cls_num, 'MaxIter', 1000, 'Replicates', 3);
            options = [];
            options.NeighborMode = 'Supervised';
            options.gnd = pred_label;
            options.WeightMode = 'Binary';
            options.t = 1;
            W = constructW(X_pre, options);
            [Fin,S] = eig(full(W));
        end
    end
    transform.L = Fin; 
    
    %% 3. 特征生成 (适应性粒球特征)
    fprintf('Generating Adaptive Granular Ball Features...\n');
    X_adaptive = X_raw;
    numAnchorLog2 = 10; 
    
    for it = 1:V
        if exist('AnchorGEN_GranularBall', 'file')
            [Z_gb, M_gb] = AnchorGEN_GranularBall(X_raw{it}, numAnchorLog2, 0);
            dist = EuDist2(X_raw{it}, M_gb, 0); 
            sigma = mean(min(dist, [], 2).^0.5) * 2;
            feaVec = exp(-dist / (2 * sigma * sigma + eps));
            X_adaptive{it} = bsxfun(@minus, feaVec', mean(feaVec', 2));
        else
            if it == 1, fprintf('Warning: AnchorGEN_GranularBall not found, using raw features.\n'); end
            X_adaptive{it} = X_raw{it}; 
        end
    end
    
    %% 4. 运行算法 (10次重复)
    
    % 获取当前数据集的固定参数
    fixed_params = get_fixed_params(dataName);
    
    % 设置参数结构体
    run_paras = [];
    run_paras.X = X_adaptive; 
    run_paras.Y = Y;
    run_paras.M = cls_num;
    run_paras.N = numel(unique(Y));
    run_paras.lambda = fixed_params.lambda;
    run_paras.gamma  = fixed_params.gamma;
    run_paras.mu     = fixed_params.mu;
    run_paras.theta  = fixed_params.theta;
    
    fprintf('Parameters: L=%.1e, G=%.1e, M=%.1e, T=%.1e\n', ...
        run_paras.lambda, run_paras.gamma, run_paras.mu, run_paras.theta);
    
    % 初始化存储矩阵 (行:运行次数, 列:8个指标)
    metrics_log = zeros(repeats, 8); 
    time_log = zeros(repeats, 1);
    
    for run_idx = 1:repeats
        fprintf('Run %2d / %2d ... ', run_idx, repeats);
        t_start = tic;
        try
            % 运行核心函数
            [pred_label] = GBAGTLR(run_paras, transform);
            t_cost = toc(t_start);
            
            % 计算指标
            Result = Clustering8Measure(Y, pred_label);
            
            % 存储结果 (指标乘 100)
            metrics_log(run_idx, :) = Result * 100;
            time_log(run_idx) = t_cost;
            
            fprintf('Done (ACC: %.2f%%, Time: %.2fs)\n', Result(1)*100, t_cost);
            
        catch ME
            fprintf('Error: %s\n', ME.message);
            metrics_log(run_idx, :) = NaN;
            time_log(run_idx) = NaN;
        end
    end
    
    %% 5. 统计与结果保存 (单数据集保存)
    
    % 移除 NaN 行
    valid_indices = ~isnan(time_log);
    
    if sum(valid_indices) > 0
        valid_metrics = metrics_log(valid_indices, :);
        valid_times   = time_log(valid_indices);
        
        % 计算均值和标准差
        avg_res = mean(valid_metrics, 1);
        std_res = std(valid_metrics, 0, 1);
        
        avg_time = mean(valid_times);
        std_time = std(valid_times);
        
        fprintf('\n------------------------------------------------------\n');
        fprintf(' Final Statistics (%s) over %d runs:\n', dataName, sum(valid_indices));
        fprintf('------------------------------------------------------\n');
        fprintf('ACC:       %.2f ± %.2f\n', avg_res(1), std_res(1));
        fprintf('NMI:       %.2f ± %.2f\n', avg_res(2), std_res(2));
        fprintf('Purity:    %.2f ± %.2f\n', avg_res(3), std_res(3));
        fprintf('F-score:   %.2f ± %.2f\n', avg_res(4), std_res(4));
        fprintf('ARI:       %.2f ± %.2f\n', avg_res(7), std_res(7));
        fprintf('Entropy:   %.2f ± %.2f\n', avg_res(8), std_res(8));
        fprintf('Time:      %.2f ± %.2f s\n', avg_time, std_time);
        fprintf('------------------------------------------------------\n');
        
        % --- 准备 Excel 数据 ---
        row_data = cell(1, 14);
        row_data{1} = dataName;
        row_data{2} = fixed_params.lambda;
        row_data{3} = fixed_params.gamma;
        row_data{4} = fixed_params.mu;
        row_data{5} = fixed_params.theta;
        
        for i = 1:8
            row_data{5+i} = sprintf('%.2f ± %.2f', avg_res(i), std_res(i));
        end
        % 时间格式化
        row_data{14} = sprintf('%.2f ± %.2f', avg_time, std_time);
        
        % 合并表头和数据
        final_save_data = [header_row; row_data];
        
        % --- [修改核心] 构建带数据集前缀的文件名并保存 ---
        filename = [dataName, '_FixedParam_Repeated_Results.xlsx'];
        
        if exist(filename, 'file')
            delete(filename); 
        end
        
        writecell(final_save_data, filename);
        fprintf('Results for %s saved to %s\n', dataName, filename);
        
    else
        fprintf('All runs failed for dataset %s. No file saved.\n', dataName);
    end
end