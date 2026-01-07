import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV
import time

class ModelTrainer:
    """模型训练器类"""
    
    def __init__(self, task='regression'):
        self.task = task
        self.models = {}
        self.results = {}
        self.best_params = {}
        
    def prepare_data(self, X, y, test_size=0.2, random_state=42):
        """准备训练和测试数据"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # 标准化特征
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train_random_forest(self, X_train, X_test, y_train, y_test):
        """训练随机森林模型"""
        print("\n=== 训练随机森林模型 ===")
        start_time = time.time()
        
        if self.task == 'regression':
            model = RandomForestRegressor(random_state=42)
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10]
            }
            scoring = 'neg_mean_squared_error'
        else:
            model = RandomForestClassifier(random_state=42)
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10]
            }
            scoring = 'accuracy'
        
        # 网格搜索调参
        grid_search = GridSearchCV(
            model, param_grid, cv=5, scoring=scoring, n_jobs=-1, verbose=1
        )
        grid_search.fit(X_train, y_train)
        
        # 获取最佳模型
        best_model = grid_search.best_estimator_
        self.best_params['RandomForest'] = grid_search.best_params_
        
        # 预测和评估
        y_pred = best_model.predict(X_test)
        
        if self.task == 'regression':
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            self.results['RandomForest'] = {
                'MSE': mse,
                'RMSE': np.sqrt(mse),
                'R2': r2,
                '训练时间': time.time() - start_time
            }
            print(f"最佳参数: {grid_search.best_params_}")
            print(f"MSE: {mse:.4f}, RMSE: {np.sqrt(mse):.4f}, R2: {r2:.4f}")
        else:
            acc = accuracy_score(y_test, y_pred)
            self.results['RandomForest'] = {
                '准确率': acc,
                '训练时间': time.time() - start_time
            }
            print(f"最佳参数: {grid_search.best_params_}")
            print(f"准确率: {acc:.4f}")
            print("\n分类报告:")
            print(classification_report(y_test, y_pred))
        
        self.models['RandomForest'] = best_model
        return best_model
    
    def train_svm(self, X_train, X_test, y_train, y_test):
        """训练SVM模型"""
        print("\n=== 训练SVM模型 ===")
        start_time = time.time()
        
        if self.task == 'regression':
            model = SVR()
            param_grid = {
                'C': [0.1, 1, 10],
                'kernel': ['linear', 'rbf'],
                'gamma': ['scale', 'auto']
            }
            scoring = 'neg_mean_squared_error'
        else:
            model = SVC()
            param_grid = {
                'C': [0.1, 1, 10],
                'kernel': ['linear', 'rbf'],
                'gamma': ['scale', 'auto']
            }
            scoring = 'accuracy'
        
        # 网格搜索调参（简化版，避免过长时间）
        grid_search = GridSearchCV(
            model, param_grid, cv=3, scoring=scoring, n_jobs=-1, verbose=1
        )
        grid_search.fit(X_train, y_train)
        
        best_model = grid_search.best_estimator_
        self.best_params['SVM'] = grid_search.best_params_
        
        y_pred = best_model.predict(X_test)
        
        if self.task == 'regression':
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            self.results['SVM'] = {
                'MSE': mse,
                'RMSE': np.sqrt(mse),
                'R2': r2,
                '训练时间': time.time() - start_time
            }
            print(f"最佳参数: {grid_search.best_params_}")
            print(f"MSE: {mse:.4f}, RMSE: {np.sqrt(mse):.4f}, R2: {r2:.4f}")
        else:
            acc = accuracy_score(y_test, y_pred)
            self.results['SVM'] = {
                '准确率': acc,
                '训练时间': time.time() - start_time
            }
            print(f"最佳参数: {grid_search.best_params_}")
            print(f"准确率: {acc:.4f}")
            print("\n分类报告:")
            print(classification_report(y_test, y_pred))
        
        self.models['SVM'] = best_model
        return best_model
    
    def compare_models(self):
        """对比模型性能"""
        print("\n=== 模型性能对比 ===")
        comparison_df = pd.DataFrame(self.results).T
        print(comparison_df)
        
        # 可视化对比
        import matplotlib.pyplot as plt
        
        if self.task == 'regression':
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            
            # R2对比
            r2_values = [self.results[model]['R2'] for model in self.results]
            axes[0].bar(self.results.keys(), r2_values, color=['blue', 'orange'])
            axes[0].set_title('R²分数对比')
            axes[0].set_ylabel('R²')
            axes[0].set_ylim(0, 1)
            
            # RMSE对比
            rmse_values = [self.results[model]['RMSE'] for model in self.results]
            axes[1].bar(self.results.keys(), rmse_values, color=['blue', 'orange'])
            axes[1].set_title('RMSE对比')
            axes[1].set_ylabel('RMSE')
            
        else:
            fig, ax = plt.subplots(figsize=(8, 5))
            acc_values = [self.results[model]['准确率'] for model in self.results]
            print("results:", self.results)
            print("results.keys:", self.results.keys())
            ax.bar(self.results.keys(), acc_values)
            ax.set_title('准确率对比')
            ax.set_ylabel('准确率')
            ax.set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return comparison_df