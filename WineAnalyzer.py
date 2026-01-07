class Analyzer:
    """葡萄酒数据分析类"""
    
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.feature_names = X.columns.tolist()
        
    def basic_statistics(self):
        """输出基本统计信息"""
        print("=== 数据基本统计 ===")
        print(f"特征数量: {len(self.feature_names)}")
        print(f"样本数量: {len(self.X)}")
        print("\n特征列表:")
        for i, feat in enumerate(self.feature_names, 1):
            print(f"{i}. {feat}")
        
        print("\n目标变量统计:")
        if self.y.dtype == 'category':
            print(self.y.value_counts().sort_index())
        else:
            print(f"最小值: {self.y.min()}")
            print(f"最大值: {self.y.max()}")
            print(f"平均值: {self.y.mean():.2f}")
            print(f"标准差: {self.y.std():.2f}")
    
    def check_correlations(self, top_n=5):
        """检查特征与目标的相关性"""
        data = self.X.copy()
        data['quality'] = self.y if not hasattr(self.y, 'cat') else self.y.cat.codes
        
        correlations = data.corr()['quality'].drop('quality').abs().sort_values(ascending=False)
        
        print("\n=== 特征与质量相关性Top {} ===".format(top_n))
        for feat, corr in correlations.head(top_n).items():
            print(f"{feat}: {corr:.3f}")
            
        return correlations
    
    def visualize_distributions(self, save_path=None):
        """可视化特征分布"""
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        fig, axes = plt.subplots(3, 4, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, col in enumerate(self.feature_names[:12]):
            axes[i].hist(self.X[col], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
            axes[i].set_title(col)
            axes[i].set_xlabel('Value')
            axes[i].set_ylabel('Frequency')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()