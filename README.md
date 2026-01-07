# 🍷 葡萄酒质量数据分析与预测

## 📋 项目简介

本项目基于UCI机器学习仓库的葡萄酒质量数据集，进行探索性数据分析(EDA)和机器学习建模，预测葡萄酒的质量评分。项目涵盖了数据清洗、可视化、特征工程、模型训练与调参的全流程，并对比了不同机器学习算法的性能。

### 主要任务
1. **回归任务**：预测葡萄酒的具体质量评分(0-10分)
2. **分类任务**：将葡萄酒分为低、中、高质量三类
3. **特征分析**：识别影响葡萄酒质量的关键化学指标

## 📊 数据集

### 数据来源
- UCI机器学习仓库：葡萄酒质量数据集
- 红葡萄酒：https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv
- 白葡萄酒：https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv

### 数据特征
- 所有特征均为数值型，无需文本处理
- 11个化学特征：固定酸度、挥发性酸度、柠檬酸、残留糖分、氯化物、游离二氧化硫、总二氧化硫、密度、pH值、硫酸盐、酒精度
- 1个目标变量：质量评分(0-10分整数)
- 数据规模：红葡萄酒(1599条)，白葡萄酒(4898条)

## 🗂️ 项目结构
wine-quality-analysis/
│
├── data/ # 数据目录
│ ├── winequality-red.csv # 红葡萄酒原始数据
│ └── winequality-white.csv # 白葡萄酒原始数据
│
├── src/ # 源代码
│ ├── Dataloader.py # 数据加载类（OOP示例）
│ ├── WineAnalyzer.py # 数据分析类
│ ├── trainer.py # 模型训练类
│ └── main.py # 主程序入口
│
├── results/ # 输出结果
│ ├── feature_distributions.png # 特征分布图
│ ├── correlation_heatmap.png # 相关性热图
│ ├── feature_importance.png # 特征重要性图
│ ├── model_comparison.png # 模型对比图
│ └── model_comparison.csv # 模型性能对比表
│
├── requirements.txt # 项目依赖
├── README.md # 项目说明
