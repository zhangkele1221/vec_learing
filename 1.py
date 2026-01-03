import numpy as np
from scipy.spatial.distance import cdist
import time

def generate_sample_data(num_vectors=1000, vector_dim=64, num_queries=5):
    """
    生成示例向量数据
    :param num_vectors: 数据库向量数量
    :param vector_dim: 向量维度
    :param num_queries: 查询向量数量
    :return: 数据库向量和查询向量
    """
    print("=== 步骤1: 数据生成 ===")
    print(f"生成 {num_vectors} 个 {vector_dim} 维数据库向量和 {num_queries} 个查询向量...")
    
    # 设置随机种子保证结果可重现
    np.random.seed(42)
    
    # 生成数据库向量（模拟已有数据）
    database_vectors = np.random.randn(num_vectors, vector_dim).astype(np.float32)
    
    # 生成查询向量（模拟需要搜索的目标）
    query_vectors = np.random.randn(num_queries, vector_dim).astype(np.float32)
    
    print(f"数据库向量形状: {database_vectors.shape}")
    print(f"查询向量形状: {query_vectors.shape}")
    
    # 显示前3个向量的前5个维度作为示例
    print("\n数据库向量示例（前3个向量的前5维）:")
    for i in range(3):
        print(f"向量{i}: {database_vectors[i, :5]}")
    
    print("数据生成完成!\n")
    
    return database_vectors, query_vectors

def euclidean_distance_manual(vec1, vec2):
    """
    手动计算两个向量之间的欧氏距离（教学演示）
    欧氏距离公式: d = √(Σ(x_i - y_i)²) [3,5](@ref)
    """
    # 确保向量维度相同
    assert len(vec1) == len(vec2), "向量维度必须相同"
    
    # 计算差的平方和
    squared_diff = np.sum((vec1 - vec2) ** 2)
    
    # 开平方根得到欧氏距离
    distance = np.sqrt(squared_diff)
    
    return distance

def brute_force_search_cdist(database_vectors, query_vectors, k=3):
    """
    使用cdist实现暴力搜索[6,7](@ref)
    :param database_vectors: 数据库向量矩阵 (n_samples, n_features)
    :param query_vectors: 查询向量矩阵 (n_queries, n_features)  
    :param k: 返回最近邻的数量
    :return: 距离矩阵和索引矩阵
    """
    print("=== 步骤2: 距离计算（使用cdist） ===")
    print(f"计算 {len(query_vectors)} 个查询向量与 {len(database_vectors)} 个数据库向量的欧氏距离...")
    
    start_time = time.time()
    
    # 使用cdist计算所有查询向量与所有数据库向量的欧氏距离[6](@ref)
    # 返回形状为 (n_queries, n_database) 的距离矩阵
    distance_matrix = cdist(query_vectors, database_vectors, metric='euclidean')
    
    calculation_time = time.time() - start_time
    print(f"距离矩阵计算完成! 耗时: {calculation_time:.4f} 秒")
    print(f"距离矩阵形状: {distance_matrix.shape} (查询数量 × 数据库数量)")
    
    # 对每个查询向量，找到距离最小的k个向量的索引[1](@ref)
    print("\n=== 步骤3: 结果排序 ===")
    sort_start_time = time.time()
    
    # argsort默认按升序排序，前k个就是最小的k个距离
    nearest_indices = np.argsort(distance_matrix, axis=1)[:, :k]
    
    # 提取对应的距离值
    nearest_distances = np.take_along_axis(distance_matrix, nearest_indices, axis=1)
    
    sort_time = time.time() - sort_start_time
    print(f"排序完成! 耗时: {sort_time:.4f} 秒")
    print(f"返回每个查询向量的前 {k} 个最近邻")
    
    total_time = calculation_time + sort_time
    print(f"总耗时: {total_time:.4f} 秒\n")
    
    return distance_matrix, nearest_indices, nearest_distances

def demonstrate_single_calculation(database_vectors, query_vectors):
    """
    演示单个向量的距离计算过程（教学目的）
    """
    print("=== 手动计算演示 ===")
    
    # 使用第一个查询向量和第一个数据库向量进行演示
    query_vec = query_vectors[0]
    db_vec = database_vectors[0]
    
    print("查询向量（前10维）:", query_vec[:10])
    print("数据库向量（前10维）:", db_vec[:10])
    
    # 手动计算距离
    manual_distance = euclidean_distance_manual(query_vec, db_vec)
    
    # 使用cdist计算距离
    cdist_distance = cdist([query_vec], [db_vec], metric='euclidean')[0][0]
    
    print(f"手动计算距离: {manual_distance:.6f}")
    print(f"cdist计算距离: {cdist_distance:.6f}")
    
    # 验证结果是否一致
    if np.isclose(manual_distance, cdist_distance):
        print("✓ 两种方法计算结果一致!")
    else:
        print("⚠ 计算结果存在差异")
    
    print()

def display_search_results(query_vectors, database_vectors, nearest_indices, nearest_distances, k=3):
    """
    显示搜索结果
    """
    print("=== 步骤4: 搜索结果展示 ===")
    
    for i in range(len(query_vectors)):
        print(f"\n查询向量 {i} 的最近邻 (前{k}个):")
        print("-" * 50)
        
        for j in range(k):
            idx = nearest_indices[i][j]
            dist = nearest_distances[i][j]
            
            # 显示向量的一些特征用于验证
            query_preview = query_vectors[i][:3]  # 前3维
            neighbor_preview = database_vectors[idx][:3]  # 前3维
            
            print(f"  最近邻 {j+1}:")
            print(f"    索引: {idx}")
            print(f"    距离: {dist:.6f}")
            print(f"    查询向量预览: {query_preview}...")
            print(f"    最近邻预览: {neighbor_preview}...")
        
        # 验证：手动计算第一个最近邻的距离进行验证
        first_idx = nearest_indices[i][0]
        verification_dist = euclidean_distance_manual(query_vectors[i], database_vectors[first_idx])
        print(f"  验证距离: {verification_dist:.6f} (应与上面一致)")

def performance_analysis(database_vectors, query_vectors):
    """
    性能分析：比较不同数据规模下的计算时间
    """
    print("\n=== 性能分析 ===")
    
    # 测试不同数据规模
    sizes = [100, 500, 1000]
    
    for size in sizes:
        if size > len(database_vectors):
            continue
            
        subset_db = database_vectors[:size]
        subset_query = query_vectors[:min(3, len(query_vectors))]
        
        start_time = time.time()
        distance_matrix = cdist(subset_query, subset_db, metric='euclidean')
        nearest_indices = np.argsort(distance_matrix, axis=1)[:, :3]
        end_time = time.time()
        
        print(f"数据规模: {len(subset_db)} 个向量, 计算时间: {end_time - start_time:.4f} 秒")

def main():
    """
    主函数：演示暴力搜索的完整流程
    """
    print("向量暴力搜索实现 - 使用欧氏距离和cdist函数")
    print("=" * 60)
    
    # 1. 数据生成
    database_vectors, query_vectors = generate_sample_data(
        num_vectors=500000,    # 数据库向量数量
        vector_dim=1024,      # 向量维度
        num_queries=3       # 查询向量数量
    )
    
    # 2. 手动计算演示
    demonstrate_single_calculation(database_vectors, query_vectors)
    
    # 3. 使用cdist进行暴力搜索
    distance_matrix, nearest_indices, nearest_distances = brute_force_search_cdist(
        database_vectors, query_vectors, k=3
    )
    
    # 4. 显示搜索结果
    display_search_results(query_vectors, database_vectors, nearest_indices, nearest_distances)
    
    # 5. 性能分析
    performance_analysis(database_vectors, query_vectors)
    
    print("\n" + "=" * 60)
    print("暴力搜索总结:")
    print("✓ 精度: 100%准确（穷举所有可能性）")
    print("✓ 简单: cdist一行代码完成所有距离计算")
    print("⚠ 缺点: 计算复杂度O(N×M)，不适合大规模数据")
    print("💡 应用场景: 小规模数据集或精度要求极高的场景")

if __name__ == "__main__":
    main()
