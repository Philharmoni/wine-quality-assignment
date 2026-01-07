from Dataloader import WineDataLoader
from trainer import ModelTrainer


dataloader = WineDataLoader("red")
dataloader.load_data()
data = dataloader.data

X, y = dataloader.get_features_target(task="classification")
# print(data.head()) # type: ignore
# print(X.head())
# print(y.head())


# from WineAnalyzer import Analyzer
# analyzer = Analyzer(X, y)
# analyzer.basic_statistics()
# corr = analyzer.check_correlations()
# analyzer.visualize_distributions()

modeltrainer = ModelTrainer(task="classification")

X_train_scaled, X_test_scaled, y_train, y_test = modeltrainer.prepare_data(X,y)


random_forest = modeltrainer.train_random_forest(X_train_scaled, X_test_scaled, y_train, y_test)

svm = modeltrainer.train_svm(X_train_scaled, X_test_scaled, y_train, y_test)

modeltrainer.compare_models()