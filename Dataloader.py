import pandas as pd
import warnings
warnings.filterwarnings('ignore')

class WineDataLoader:
    """葡萄酒数据加载器类"""
    
    def __init__(self, wine_type='red'):
        """
        初始化数据加载器
        wine_type: 'red', 'white', 或 'both'
        """
        self.wine_type = wine_type
        self.data = None
        self.red_path = "winequality-red.csv"
        self.white_path = "winequality-white.csv"
        
    def load_data(self):
        """加载数据，支持异常处理"""
        try:
            if self.wine_type == 'red':
                self.data = pd.read_csv(self.red_path, sep=';')
                print(f"成功加载红葡萄酒数据，共{len(self.data)}条记录")
                
            elif self.wine_type == 'white':
                self.data = pd.read_csv(self.white_path, sep=';')
                print(f"成功加载白葡萄酒数据，共{len(self.data)}条记录")
                
            elif self.wine_type == 'both':
                red = pd.read_csv(self.red_path, sep=';')
                white = pd.read_csv(self.white_path, sep=';')
                # 添加类型列
                red['type'] = 0  # 0代表红葡萄酒
                white['type'] = 1  # 1代表白葡萄酒
                self.data = pd.concat([red, white], ignore_index=True)
                print(f"成功加载合并数据，共{len(self.data)}条记录")
                
            else:
                raise ValueError("wine_type必须是'red'、'white'或'both'")
                
            return True
            
        except Exception as e:
            print(f"数据加载失败: {e}")
            # 尝试从本地加载备份数据
            return None
    
    def get_features_target(self, task='regression'):
        """获取特征和目标变量"""
        if self.data is None:
            raise ValueError("请先加载数据")
            
        if 'type' in self.data.columns:
            X = self.data.drop(['quality', 'type'], axis=1)
        else:
            X = self.data.drop('quality', axis=1)
        
        y = self.data['quality']
        
        if task == 'classification':
            # 将质量分为3类
            y = pd.cut(y, bins=[0, 4, 6, 10], 
                      labels=[0, 1, 2])  # 0:低, 1:中, 2:高
            print("质量分布:", y.value_counts().sort_index())
            
        return X, y