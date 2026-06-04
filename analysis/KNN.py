import pandas as pd
import numpy as np
from hyperopt import hp, fmin, tpe, Trials, STATUS_OK
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import make_scorer, root_mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from load_config import ConfigHandler
import time


def load_data(file_path):
    try:
        return pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return None


def prepare_data(df):
    if df is not None:
        y = df['Nr. FWPM next Semester']
        X = df.drop(['ID', 'Enrolled At', "Nr. FWPM next Semester"], axis=1)
        return X, y
    else:
        return None, None


def train_model(X_train, y_train, params):
    model = KNeighborsRegressor(**params)
    model.fit(X_train, y_train)
    return model


def predict_and_evaluate(model, X_test, y_test, string=""):
    y_pred = model.predict(X_test)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"{string}Prediction Sum: {sum(y_pred)}, True Value Sum: {sum(y_test)} || RMSE: {rmse} || R^2: {r2}")


def hyper_param_grid_knn(X_train, y_train):
    start_time = time.time()
    param_grid = {
        'n_neighbors': [3, 5, 7, 10, 15, 25, 50, 100],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'minkowski', "cityblock"],
        'algorithm': ['ball_tree', 'kd_tree']}
    knn_model = KNeighborsRegressor()
    rmse_scorer = make_scorer(root_mean_squared_error, greater_is_better=False)
    grid_search = GridSearchCV(estimator=knn_model, param_grid=param_grid, cv=10, scoring=rmse_scorer, verbose=0)
    grid_search.fit(X_train, y_train)

    end_time = time.time()
    duration = end_time - start_time
    print(f"KNN Grid Search Duration: {duration:.2f} seconds")
    return grid_search.best_params_, -grid_search.best_score_


def knn_objective(space, X, y, n_folds):
    model = KNeighborsRegressor(**space)
    kf = KFold(n_splits=n_folds, random_state=42, shuffle=True)
    rmse_scores = cross_val_score(model, X, y, cv=kf, scoring="neg_root_mean_squared_error")
    mean_rmse = -np.mean(rmse_scores)

    return {"loss": mean_rmse, "status": STATUS_OK}


def hyper_param_bayesian_knn(X, y, n_folds=10):
    start_time = time.time()
    space = {
        'n_neighbors': hp.choice('n_neighbors', range(3, 100)),
        'weights': hp.choice('weights', ['uniform', 'distance']),
        'metric': hp.choice('metric', ['euclidean', 'minkowski', "cityblock"]),
        'algorithm': hp.choice('algorithm', ['ball_tree', 'kd_tree'])
    }

    # Wrap the objective function to include data
    objective_with_data = lambda space: knn_objective(space, X, y, n_folds)

    best_hyperparams = fmin(fn=objective_with_data, space=space, algo=tpe.suggest, max_evals=100, trials=Trials())
    # Convert indices to actual parameter values
    best_hyperparams['n_neighbors'] = range(3, 100)[best_hyperparams['n_neighbors']]
    best_hyperparams['weights'] = ['uniform', 'distance'][best_hyperparams['weights']]
    best_hyperparams['metric'] = ['euclidean', 'minkowski', "cityblock"][best_hyperparams['metric']]
    best_hyperparams['algorithm'] = ['ball_tree', 'kd_tree'][best_hyperparams['algorithm']]

    end_time = time.time()
    duration = end_time - start_time
    print(f"KNN Bayesian Optimisation Duration: {duration:.2f} seconds")
    return best_hyperparams


def main():
    ch = ConfigHandler()
    config = ch.load_config()
    base_directory = config['baseDirectory']
    file_names1 = config['fileNamesV1']
    file_names2 = config['fileNamesV2']
    paths1 = ch.construct_full_paths(base_directory, file_names1)
    students_csv_path_minus_one_train = paths1['studentsCsvTranMinusOne']
    paths2 = ch.construct_full_paths(base_directory, file_names2)
    students_csv_path_minus_one_test = paths2['studentsCsvTranMinusOne']

    # Load and prepare data
    df_train = load_data(students_csv_path_minus_one_train)
    X_train, y_train = prepare_data(df_train)
    df_test = load_data(students_csv_path_minus_one_test)
    X_test, y_test = prepare_data(df_test)

    #Calc best params
    params_grid, rmse_grid = hyper_param_grid_knn(X_train, y_train)
    params_bayesian = hyper_param_bayesian_knn(X_train, y_train)
    print(f"Grid Search: params: {params_grid} rmse: {rmse_grid}")
    print(f"Bayesian Optimisation: params: {params_bayesian}")

    if X_train is not None and X_test is not None:
        model = train_model(X_train, y_train, {})
        predict_and_evaluate(model, X_train, y_train, "KNN Basic model Train")
        predict_and_evaluate(model, X_test, y_test, "KNN Basic model Test")
        model = train_model(X_train, y_train, params_grid)
        predict_and_evaluate(model, X_train, y_train, "KNN Grid search Train")
        predict_and_evaluate(model, X_test, y_test, "KNN Grid search Test")
        model = train_model(X_train, y_train, params_bayesian)
        predict_and_evaluate(model, X_train, y_train, "KNN Bayesian search Train")
        predict_and_evaluate(model, X_test, y_test, "KNN Bayesian search Test")


if __name__ == "__main__":
    main()
