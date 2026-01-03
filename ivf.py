import numpy as np
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
import matplotlib.pyplot as plt
import time
from collections import defaultdict
plt.rcParams['font.sans-serif'] = ['Hiragino Sans GB', 'STHeiti', 'PingFang SC', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置随机种子以保证结果可重现
np.random.seed(42)


def generate_sample_data(n_samples=1000, dim=2):
    """生成示例数据：三个明显分离的高斯分布簇"""
    # 第一个簇
    cluster1 = np.random.normal(loc=[2, 2], scale=0.5, size=(n_samples//3, dim))
    # 第二个簇  
    cluster2 = np.random.normal(loc=[8, 3], scale=0.6, size=(n_samples//3, dim))
    # 第三个簇
    cluster3 = np.random.normal(loc=[5, 8], scale=0.4, size=(n_samples - 2*(n_samples//3), dim))
    
    data = np.vstack([cluster1, cluster2, cluster3])
    return data

# 生成数据
data = generate_sample_data()
print(f"数据形状: {data.shape}")



class SimpleKMeans:
    """简化的K-means实现用于IVF聚类"""
    #    n_clusters=3：要创建的簇的数量
    #    max_iters=100：最大迭代次数
    #    centroids：存储质心坐标
    #    labels_：存储每个点的簇标签（scikit-learn 约定，以下划线结尾表示拟合后的属性）
    def __init__(self, n_clusters=3, max_iters=100):
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.centroids = None
        self.labels_ = None
    
    def fit(self, X):
        n_samples, n_features = X.shape
        print(f"训练的数据形状: {X.shape}")
        # 1. 随机初始化质心
        # 详细解释：
        #    np.random.choice(n_samples, self.n_clusters, replace=False)
        #    从 0 到 n_samples-1 中随机选择 n_clusters 个不重复的索引
        #    replace=False确保不会选择重复的索引
        #    X[random_indices]
        #    从数据中选取对应索引的点作为初始质心
        #    这是一种常见的初始化方法（随机点初始化）
        #    示例：如果有 1000 个样本，n_clusters=3
        #    可能选择索引 [42, 789, 15]
        #    将这些点作为初始质心 
        random_indices = np.random.choice(n_samples, self.n_clusters, replace=False)
        self.centroids = X[random_indices]
        print(f"开始的质心: {X[random_indices]}")
        
        for iteration in range(self.max_iters):
            # 2. 分配每个点到最近的质心
                # euclidean_distances(X, self.centroids)​ 计算：
                #    返回形状为 (n_samples, n_clusters) 的矩阵
                #    每个元素是点到质心的欧氏距离
                #    例如：如果有 1000 个点和 3 个质心
                #    distances = [[d11, d12, d13],  # 点1到3个质心的距离
                #                 [d21, d22, d23],  # 点2到3个质心的距离
                #                              ...]
            distances = euclidean_distances(X, self.centroids)
                # 沿着第 1 轴（列方向）找最小值索引
                #    返回每个点最近的质心索引
                #    示例： labels = [0, 2, 1, 0, 2, ...]表示每个点属于哪个簇
            labels = np.argmin(distances, axis=1)
            
            # 3. 更新质心位置
                # X[labels == i]：选择属于簇 i 的所有点
                # .mean(axis=0)：计算这些点在每个特征维度上的平均值
                # 列表推导式：对每个簇 i 重复上述操作
                # np.array()：将结果转换为数组
                #示例：
                #    如果 labels 显示有 300 个点属于簇 0
                #    X[labels == 0]的形状是 (300, n_features)
                #    .mean(axis=0)计算得到形状为 (n_features,) 的质心  对开始随机质心算出来的   每一个簇的每一个特征的均值  这样就可以搞出了新的质心了 这里理解了就OK了
                #    对 3 个簇都计算，得到 3 个质心
            new_centroids = np.array([X[labels == i].mean(axis=0) for i in range(self.n_clusters)])
            
            # 检查收敛
                # np.allclose(a, b)：检查两个数组是否在容差范围内近似相等
                # 如果新旧质心几乎相同，说明算法已收敛，提前终止迭代
                # 避免不必要的迭代，节省计算时间
            if np.allclose(self.centroids, new_centroids):
                break
                
            self.centroids = new_centroids
        
        self.labels_ = labels
        return self


class SimpleIVF:
    """简化的IVF实现"""
    
    def __init__(self, n_clusters=3, n_probe=2):
        self.n_clusters = n_clusters
        self.n_probe = n_probe  # 搜索时探测的簇数量
        self.kmeans = None
        self.inverted_lists = None  # 倒排列表
        self.centroids = None
        self.is_trained = False
    
    def train(self, data):
        """训练IVF索引：对数据进行聚类"""
        print("开始训练IVF索引...")
        self.kmeans = SimpleKMeans(n_clusters=self.n_clusters)
        self.kmeans.fit(data)
        self.centroids = self.kmeans.centroids
        self.is_trained = True
        print(f"训练完成，得到{self.n_clusters}个簇")
    
    def build_index(self, data):
        print("开始构建倒排索引")
        if not self.is_trained:
            self.train(data)
        
        # 初始化倒排列表
        # 就是未来存倒排索引的结构 倒排索引结构：{簇ID: [向量索引1, 向量索引2, ...]}
        self.inverted_lists = defaultdict(list)
        
        # 将每个向量分配到最近的簇
         # data = 1000个点，centroids = 3个质心
         # distances形状: (1000, 3)

         # distances = [[d00, d01, d02],  # 点0到3个质心的距离
         #              [d10, d11, d12],  # 点1到3个质心的距离
         #              ...
         #              [d9990, d9991, d9992]]  # 点999到3个质心的距离
        distances = euclidean_distances(data, self.centroids)
        # np.argmin(distances, axis=1)：在第1轴上（列方向）找最小值索引
        #  ∙返回每个点最近的质心索引
        #  ∙结果 labels形状：(n_samples,)
        #  labels = [0, 2, 1, 0, 2, 0, 1, ...]
        labels = np.argmin(distances, axis=1)
        
        # 构建倒排列表：簇ID -> 该簇中所有向量的索引
        for idx, label in enumerate(labels):
            self.inverted_lists[label].append(idx)
        
        print("倒排索引构建完成:")
        for cluster_id, items in self.inverted_lists.items():
            print(f"  簇{cluster_id}: {len(items)}个向量")
    
    def search(self, query, k=5, data=None):
        """IVF搜索：先找最近的簇，然后在簇内搜索"""
        if data is None:
            data = self.data
            
        # 1. 粗略搜索：找到最近的 n_probe 个簇
        distances_to_centroids = euclidean_distances([query], self.centroids)[0]
        nearest_cluster_indices = np.argsort(distances_to_centroids)[:self.n_probe]
        
        # 2. 精细搜索：在选中的簇内进行暴力搜索
        candidate_indices = []
        for cluster_idx in nearest_cluster_indices:
            candidate_indices.extend(self.inverted_lists[cluster_idx])
        
        if not candidate_indices:
            return [], []
        
        # 在候选向量中计算距离
        candidate_vectors = data[candidate_indices]
        distances = euclidean_distances([query], candidate_vectors)[0]
        
        # 获取最近的k个结果
        if k > len(distances):
            k = len(distances)
            
        nearest_indices_within_candidates = np.argsort(distances)[:k]
        
        # 映射回原始索引
        final_indices = [candidate_indices[i] for i in nearest_indices_within_candidates]
        final_distances = distances[nearest_indices_within_candidates]
        
        return final_indices, final_distances
    
    def brute_force_search(self, query, k=5, data=None):
        """暴力搜索作为对比基准"""
        if data is None:
            data = self.data
            
        distances = euclidean_distances([query], data)[0]
        nearest_indices = np.argsort(distances)[:k]
        return nearest_indices, distances[nearest_indices]



def demonstrate_ivf():
    """完整演示IVF算法"""
    print("=" * 60)
    print("IVF算法演示")
    print("=" * 60)
    
    # 1. 生成数据
    data = generate_sample_data(300, 2)
    print(f"生成{len(data)}个二维数据点")
    
    # 2. 创建并训练IVF索引
    ivf = SimpleIVF(n_clusters=3, n_probe=2)
    ivf.data = data  # 保存数据引用
    ivf.build_index(data)
    
    # 3. 选择一个查询点
    query_point = np.array([5.0, 5.0])
    print(f"\n查询点: {query_point}")
    
    # 4. 使用IVF搜索
    start_time = time.time()
    ivf_indices, ivf_distances = ivf.search(query_point, k=5, data=data)
    ivf_time = time.time() - start_time
    
    # 5. 使用暴力搜索作为对比
    start_time = time.time()
    bf_indices, bf_distances = ivf.brute_force_search(query_point, k=5, data=data)
    bf_time = time.time() - start_time
    
    # 6. 显示结果
    print(f"\n搜索结果对比:")
    print(f"IVF搜索  - 找到{len(ivf_indices)}个最近邻, 耗时: {ivf_time:.6f}秒")
    print(f"暴力搜索 - 找到{len(bf_indices)}个最近邻, 耗时: {bf_time:.6f}秒")
    # 这里因为数据量少 维度少 体现不了 提速  可以提高数据量级 就可以看出来了
    print(f"\n速度提升: {bf_time/ivf_time:.2f}倍")
    
    print(f"\n最近邻索引 (IVF): {ivf_indices}")
    print(f"最近邻索引 (暴力): {bf_indices}")
    
    # 7. 检查召回率
    intersection = set(ivf_indices) & set(bf_indices)
    recall = len(intersection) / len(bf_indices)
    print(f"召回率: {recall:.2%} ({len(intersection)}/{len(bf_indices)})")
    
    return ivf, data, query_point, ivf_indices, bf_indices

# 运行演示
ivf, data, query, ivf_results, bf_results = demonstrate_ivf()



# 可以调节上面的 数据量   还有簇即n_probe的数量
# 基本规律成立​​： n_probe 增大，搜索范围扩大，召回率提高，但耗时增加。
