from Dataloader import WineDataLoader
from WineAnalyzer import Analyzer
from trainer import ModelTrainer
import pandas as pd

def main():
    """主程序：葡萄酒质量分析"""
    
    print("=" * 50)
    print("葡萄酒质量数据分析系统")
    print("=" * 50)
    
    # 1. 加载数据
    print("\n1. 加载数据...")
    loader = WineDataLoader(wine_type='red')  # 可以改为'white'或'both'
    if not loader.load_data():
        print("数据加载失败，退出程序")
        return
    
    # 2. 选择任务类型
    task_type = 'classification'  # 可以改为'classification'
    print(f"\n2. 任务类型: {task_type}")
    
    # 3. 准备数据
    X, y = loader.get_features_target(task=task_type)
    
    # 4. 数据分析
    print("\n3. 数据分析...")
    analyzer = Analyzer(X, y)
    analyzer.basic_statistics()
    correlations = analyzer.check_correlations(top_n=5)
    analyzer.visualize_distributions(save_path='feature_distributions.png')
    
    # 5. 模型训练
    print("\n4. 模型训练...")
    trainer = ModelTrainer(task=task_type)
    X_train, X_test, y_train, y_test = trainer.prepare_data(X, y)
    
    # 训练随机森林
    rf_model = trainer.train_random_forest(X_train, X_test, y_train, y_test)
    
    # 训练SVM
    svm_model = trainer.train_svm(X_train, X_test, y_train, y_test)
    
    # 6. 模型对比
    comparison_df = trainer.compare_models()
    
    # 7. 特征重要性分析（仅随机森林）
    print("\n5. 特征重要性分析...")
    if hasattr(rf_model, 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n特征重要性排序:")
        print(feature_importance)
        
        # 可视化
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['SimHei']        # Windows系统：黑体（SimHei）
        plt.rcParams['axes.unicode_minus'] = False          # 关闭负号显示为方框的问题
        
        plt.figure(figsize=(10, 6))
        plt.barh(feature_importance['feature'][:10], 
                feature_importance['importance'][:10])
        plt.xlabel('重要性')
        plt.title('Top 10 特征重要性')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    # 8. 保存结果
    print("\n6. 保存结果...")
    comparison_df.to_csv('model_comparison.csv')

    print("执行完成！")

if __name__ == "__main__":
    main()