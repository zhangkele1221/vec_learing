import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
import os

plt.rcParams['font.sans-serif'] = [
    'Noto Sans CJK SC',      # Noto字体（简体中文）
    'WenQuanYi Micro Hei',   # 文泉驿微米黑
    'DejaVu Sans'            # 后备英文字体
]
plt.rcParams['axes.unicode_minus'] = False


def simulate_cosine_similarity(dimensions, n_points=500, seed=42):
    """模拟不同维度下的余弦相似度分布"""
    np.random.seed(seed)
    results = {}
    for d in dimensions:
        # 生成随机向量和查询向量
        data = np.random.randn(n_points, d)  # 使用正态分布生成更真实的向量
        q = np.random.randn(1, d)
        
        # 计算余弦相似度
        similarities = cosine_similarity(data, q).flatten()
        results[d] = similarities
    return results

def plot_cosine_analysis(results):
    """绘制余弦相似度分析图"""
    dims = sorted(results.keys())
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.set_dpi(400)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728", "#17becf"]
    
    # 子图1：不同维度的余弦相似度分布
    for i, (d, sims) in enumerate(results.items()):
        axes[0, 0].hist(sims, bins=30, alpha=0.6, color=colors[i % len(colors)], 
                       label=f"{d}维", density=True)
    axes[0, 0].set_title("不同维度下余弦相似度分布", fontsize=14)
    axes[0, 0].set_xlabel("余弦相似度", fontsize=12)
    axes[0, 0].set_ylabel("密度", fontsize=12)
    axes[0, 0].legend()
    axes[0, 0].grid(True, linestyle="--", alpha=0.6)
    
    # 子图2：相似度均值和中位数随维度变化
    means = [np.mean(results[d]) for d in dims]
    medians = [np.median(results[d]) for d in dims]
    stds = [np.std(results[d]) for d in dims]
    
    axes[0, 1].plot(dims, means, "o-", color="#1f77b4", linewidth=2, 
                   markersize=6, label="均值")
    axes[0, 1].plot(dims, medians, "s-", color="#ff7f0e", linewidth=2, 
                   markersize=6, label="中位数")
    axes[0, 1].set_title("余弦相似度集中趋势随维度变化", fontsize=14)
    axes[0, 1].set_xlabel("维度", fontsize=12)
    axes[0, 1].set_ylabel("相似度值", fontsize=12)
    axes[0, 1].legend()
    axes[0, 1].grid(True, linestyle="--", alpha=0.6)
    
    # 子图3：标准差随维度变化
    axes[1, 0].plot(dims, stds, "^-", color="#2ca02c", linewidth=2, 
                   markersize=6, label="标准差")
    axes[1, 0].set_title("余弦相似度变异性随维度变化", fontsize=14)
    axes[1, 0].set_xlabel("维度", fontsize=12)
    axes[1, 0].set_ylabel("标准差", fontsize=12)
    axes[1, 0].grid(True, linestyle="--", alpha=0.6)
    
    # 子图4：文字解释
    axes[1, 1].axis("off")
    explanation = (
        "余弦相似度高维特性：\n\n"
        "- 方向稳定性：高维空间中随机向量趋于正交\n"
        "- 分布集中：相似度围绕0值附近集中分布\n"
        "- 区分度保持：虽然值域收缩，但相对顺序可能保持\n"
        "- 抗幅度干扰：不受向量长度变化影响\n\n"
        "与欧氏距离相比，余弦相似度更能抵抗维度灾难，\n"
        "但并非完全免疫，仍需结合具体任务评估。"
    )
    axes[1, 1].text(0.05, 0.5, explanation, fontsize=13, va="center")
    
    plt.tight_layout()
    
    # 关键修改：保存图片到文件
    plt.savefig('cosine_similarity_analysis.png', dpi=300, bbox_inches='tight')
    print("✅ 图表已保存为: cosine_similarity_analysis.png")
    
    # 可以尝试显示，但在Docker中通常不行
    try:
        plt.show()
    except:
        print("注意: 无法显示图表窗口，但图片已保存到文件")
    
    # 关闭图形，释放内存
    plt.close()

# 执行模拟
if __name__ == "__main__":
    # 为了快速测试，可以先减少维度和点数
    dimensions = [2, 10, 50, 100]  # 先测试较小的维度
    print("开始计算余弦相似度...")
    print(f"分析的维度: {dimensions}")
    
    # 减少点数加快计算
    n_points = 300
    print(f"每个维度生成 {n_points} 个点")
    
    cosine_results = simulate_cosine_similarity(dimensions, n_points=n_points)
    print("正在绘制图表...")
    plot_cosine_analysis(cosine_results)
    print("完成！请查看当前目录下的 cosine_similarity_analysis.png 文件")


'''
分布集中但非退化​​：随着维度升高，余弦相似度会向0值附近集中（随机向量在高维空间中趋于正交），但其分布范围仍然保持一定的宽度，不像欧氏距离那样所有点变得无法区分。
​方向稳定性​​：余弦相似度只关注向量方向而非绝对位置。即使高维空间变得稀疏，向量的相对方向差异依然存在，这使得基于方向的比较比基于距离的比较更具鲁棒性。
​​幅度不变性​​：这是余弦相似度最大的优势之一。它天然地对向量长度不敏感，因此不需要担心高维空间中数值膨胀带来的问题。
'''