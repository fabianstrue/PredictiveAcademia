import os
import sys
from contextlib import contextmanager
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import root_mean_squared_error, r2_score
from hyperopt import hp, fmin, tpe, Trials, STATUS_OK
from catboost import CatBoostRegressor, Pool, cv
import xgboost as xgb
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from load_config import ConfigHandler
import time

@contextmanager
def suppress_stdout_stderr():
    """A context manager to suppress stdout and stderr."""
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = devnull
        sys.stderr = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr


class TqdmGridSearchCV(GridSearchCV):
    def fit(self, X, y=None, **fit_params):
        self._tqdm = None
        return super().fit(X, y, **fit_params)

    def _run_search(self, evaluate_candidates):
        self._evaluate_candidates = evaluate_candidates
        super()._run_search(self._tqdm_wrapper)

    def _tqdm_wrapper(self, param_grid):
        if self._tqdm is None:
            self._n_iter = len(param_grid)
            self._tqdm = tqdm(total=self._n_iter, desc='Grid Search Progress', unit='iteration', leave=False)

        results = []
        for candidate_params in param_grid:
            self._tqdm.update(1)
            results.append(self._evaluate_candidates([candidate_params]))

        self._tqdm.close()
        return results


def load_data(file_path):
    """Load data from a CSV file into a pandas DataFrame."""
    return pd.read_csv(file_path)


def prepare_data(df):
    """Prepare data for modeling, dropping unimportant dimensions and spliting target"""
    y = df['Nr. FWPM next Semester']
    X = df.drop(['ID', 'Enrolled At', "Nr. FWPM next Semester"], axis=1)
    return X, y


def hyper_param_grid_catboost(X_train, y_train, X_valid, y_valid):
    """Perform hyperparameter tuning for CatBoost using GridSearchCV."""
    start_time = time.time()
    param_grid = {
        'max_depth': [1, 5, 10],
        'learning_rate': [0.01, 0.05, 0.1],
        'l2_leaf_reg': [1, 10, 25, 50],
        'leaf_estimation_iterations': [1, 5, 10],
        "random_strength": [1, 5, 10, 25],
        #"boosting_type": ["Ordered"],
        "random_state": [42]
    }
    cat_model = CatBoostRegressor(loss_function='RMSE', eval_metric='RMSE', verbose=0)
    grid_search = TqdmGridSearchCV(estimator=cat_model, param_grid=param_grid, cv=10, scoring='neg_root_mean_squared_error', verbose=0)
    grid_search.fit(X_train, y_train, early_stopping_rounds=10, eval_set=[(X_valid, y_valid)])
    end_time = time.time()
    duration = end_time - start_time
    print(f"CatBoost Grid Search Duration: {duration:.2f} seconds")
    return grid_search.best_params_, -grid_search.best_score_


def catboost_objective(space, X_train, y_train, X_valid, y_valid):
    """Objective function for hyperparameter tuning using hyperopt with cross-validation."""
    model = CatBoostRegressor(
        learning_rate=space["learning_rate"],
        max_depth=space["max_depth"],
        leaf_estimation_iterations=space["leaf_estimation_iterations"],
        l2_leaf_reg=space["l2_leaf_reg"],
        loss_function='RMSE',
        eval_metric='RMSE',
        random_seed=42,
        verbose=0,
        #boosting_type="Ordered",
        early_stopping_rounds=10
    )
    # Perform 10-fold cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=10, scoring='neg_root_mean_squared_error', params={'eval_set': [(X_valid, y_valid)]})
    rmse = -cv_scores.mean()
    return {'loss': rmse, 'status': STATUS_OK}


def hyper_param_bayesian_catboost(X_train, y_train, X_valid, y_valid):
    """Perform hyperparameter tuning for CatBoost using Bayesian optimization with cross-validation."""
    start_time = time.time()
    space = {
        'max_depth': hp.choice('max_depth', range(1, 10)),
        'learning_rate': hp.uniform('learning_rate', 0.001, 0.2),
        'leaf_estimation_iterations': hp.choice('leaf_estimation_iterations', range(1, 10)),
        'l2_leaf_reg': hp.uniform('l2_leaf_reg', 5, 100),
        "random_strength": hp.uniform("random_strength", 1, 25)
    }
    objective_with_data = lambda space: catboost_objective(space, X_train, y_train, X_valid, y_valid)
    trials = Trials()
    best_hyperparams = fmin(fn=objective_with_data, space=space, algo=tpe.suggest, max_evals=100, trials=trials)
    end_time = time.time()
    duration = end_time - start_time
    print(f"CatBoost Bayesian Optimization Duration: {duration:.2f} seconds")
    return best_hyperparams


def cross_validate_catboost(X_train, y_train, X_valid, y_valid, params, n_fold=10, early_stopping_rounds=10):
    """Perform cross-validation for CatBoost model."""
    cv_data = Pool(data=X_train, label=y_train)
    if "loss_function" not in params:
        params["loss_function"] = 'RMSE'
    params["logging_level"] = "Silent"
    params["eval_metric"] = 'RMSE'
    params["random_state"] = 42
    params["thread_count"] = 8
    params["early_stopping_rounds"] = early_stopping_rounds
    cv_results = cv(pool=cv_data, params=params, fold_count=n_fold, verbose=0)
    mean_rmse = np.mean(cv_results['test-RMSE-mean'])

    params.pop("logging_level", None)
    model = CatBoostRegressor(**params, logging_level="Silent")
    model.fit(X_train, y_train, early_stopping_rounds=early_stopping_rounds, eval_set=(X_valid, y_valid))
    return mean_rmse, model


def hyper_param_grid_xgboost(X_train, y_train, X_valid, y_valid):
    """Perform hyperparameter tuning for XGBoost using GridSearchCV."""
    start_time = time.time()
    param_grid = {
        'max_depth': [1, 5, 10],
        'learning_rate': [0.01, 0.05, 0.1],
        'gamma': [0.1, 0.25, 0.5, 5],
        "lambda": [1, 1.5, 2],
        'subsample': [0.1, 0.5, 1],
        "colsample_bylevel": [0.1, 0.5, 1.0]
    }
    xgb_model = XGBRegressor(objective='reg:squarederror', early_stopping_rounds=10)
    grid_search = TqdmGridSearchCV(estimator=xgb_model, param_grid=param_grid, cv=10, scoring='neg_root_mean_squared_error',
                                   verbose=0)
    grid_search.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=0)

    end_time = time.time()
    duration = end_time - start_time
    print(f"XGBoost Grid Search Duration: {duration:.2f} seconds")
    return grid_search.best_params_, -grid_search.best_score_


def xgboost_objective(space, X_train, y_train, X_valid, y_valid):
    """Objective function for hyperparameter tuning using hyperopt with cross-validation."""
    model = xgb.XGBRegressor(
        max_depth=int(space['max_depth']),
        learning_rate=space['learning_rate'],
        gamma=space['gamma'],
        reg_lambda=space['lambda'],
        subsample=space['subsample'],
        colsample_bylevel=space['colsample_bylevel'],
        objective='reg:squarederror',
        early_sstopping_rounds=10,
        random_state=42
    )
    cv_scores = cross_val_score(model, X_train, y_train, cv=10, scoring='neg_root_mean_squared_error', verbose=0, params={'eval_set': [(X_valid, y_valid)]})
    rmse = -cv_scores.mean()
    return {'loss': rmse, 'status': STATUS_OK}


def hyper_param_bayesian_xgboost(X_train, y_train, X_valid, y_valid):
    """Perform hyperparameter tuning for XGBoost using Bayesian optimization with cross-validation."""
    start_time = time.time()
    space = {
        'max_depth': hp.choice('max_depth', range(1, 10)),
        'learning_rate': hp.uniform('learning_rate', 0.001, 0.2),
        'gamma': hp.uniform('gamma', 0.25, 100),
        'lambda': hp.uniform('lambda', 0.25, 100),
        'subsample': hp.uniform('subsample', 0.1, 1.0),
        'colsample_bylevel': hp.uniform('colsample_bylevel', 0, 1.0)
    }
    objective_with_data = lambda space: xgboost_objective(space, X_train, y_train, X_valid, y_valid)
    trials = Trials()
    with suppress_stdout_stderr():
        best_hyperparams = fmin(fn=objective_with_data, space=space, algo=tpe.suggest, max_evals=100, trials=trials, verbose=0)
    end_time = time.time()
    duration = end_time - start_time
    print(f"XGBoost Bayesian Optimization Duration: {duration:.2f} seconds")
    return best_hyperparams


def cross_validate_xgboost(X_train, y_train, X_valid, y_valid, params, n_fold=10, n_boost_round=100, early_stopping_rounds=10):
    """Perform cross-validation for XGBoost model."""
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dvalid = xgb.DMatrix(X_valid, label=y_valid)
    cv_results = xgb.cv(dtrain=dtrain, params=params, nfold=n_fold, num_boost_round=n_boost_round,
                        early_stopping_rounds=early_stopping_rounds, metrics="rmse", as_pandas=True, seed=42)
    mean_rmse = cv_results['test-rmse-mean'].mean()

    model = xgb.XGBRegressor(**params)
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
    return mean_rmse, model


def plot_regression_results(y_test, predictions):
    """Plot scatter plot of actual vs. predictions and a residual plot."""
    plt.figure(figsize=(14, 6))

    # Actual vs. Predicted scatter plot
    plt.subplot(1, 2, 1)
    sns.scatterplot(x=y_test, y=predictions)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=3)
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title('Actual vs. Predicted')

    # Residual plot
    plt.subplot(1, 2, 2)
    sns.residplot(x=predictions, y=y_test-predictions, lowess=True, color="g")
    plt.xlabel('Predicted')
    plt.ylabel('Residuals')
    plt.title('Residuals of Predictions')

    plt.tight_layout()
    plt.show()


def predict_on_full_dataset(full_df, model, df_name, model_name):
    """Predict FWPM on the full dataset and print the results."""
    total_fwpm_actual = np.sum(full_df["Nr. FWPM next Semester"])
    x_next_semester = full_df.drop(['ID', 'Enrolled At', "Nr. FWPM next Semester"], axis=1)
    predictions = model.predict(x_next_semester)
    total_fwpm_predicted = np.sum(predictions)
    rmse = root_mean_squared_error(full_df["Nr. FWPM next Semester"], predictions)
    r2 = r2_score(full_df["Nr. FWPM next Semester"], predictions)
    print(f"{model_name} || Prediction of FWPM for {df_name}: {total_fwpm_predicted} actual is: {total_fwpm_actual} || RMSE: {rmse:.4f} || R²: {r2:.4f}")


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
    try:
        df_train = load_data(students_csv_path_minus_one_train)
        df_test = load_data(students_csv_path_minus_one_test)
        x_train, y_train = prepare_data(df_train)
        x_test, y_test = prepare_data(df_test)
        print("Data loaded and prepared successfully")
    except Exception as e:
        print(f"Error loading or preparing data: {e}")
        return

    # Train models without hyper-parameter optimisation
    try:
        cat_basic_rmse, cat_basic_model = cross_validate_catboost(x_train, y_train, x_test, y_test, {})
        xgb_basic_rsme, xgb_basic_model = cross_validate_xgboost(x_train, y_train, x_test, y_test, {})
    except Exception as e:
        print(f"Error during basic model training: {e}")

    # Calculate best params from grid search
    try:
        cat_best_grid_params, cat_grid_rmse = {'l2_leaf_reg': 1, 'leaf_estimation_iterations': 1, 'learning_rate': 0.1, 'max_depth': 10, 'random_state': 42, 'random_strength': 5}, 0.5542326998800492
        cat_best_grid_params, cat_grid_rmse = hyper_param_grid_catboost(x_train, y_train, x_test, y_test)
        # print(f"CatBoost Grid Search || Best params: {cat_best_grid_params} Best RMSE: {cat_grid_rmse}")
        xgb_best_grid_params, xgb_grid_rmse = {'colsample_bylevel': 0.1, 'gamma': 0.1, 'lambda': 2, 'learning_rate': 0.1, 'max_depth': 5, 'subsample': 1}, 0.5656339262492529
        xgb_best_grid_params, xgb_grid_rmse = hyper_param_grid_xgboost(x_train, y_train, x_test, y_test)
        # print(f"XGBoost Grid Search || Best params: {xgb_best_grid_params} Best RMSE: {xgb_grid_rmse}")
    except Exception as e:
        print(f"Error during hyperparameter tuning: {e}")
        return

    # Calculate best params from bayesian optimisation
    try:
        cat_best_bayes_params = {'l2_leaf_reg': 23.22917177509638, 'leaf_estimation_iterations': 5, 'learning_rate': 0.1819326632454919, 'max_depth': 3, 'random_strength': 20.34816241357694}
        cat_best_bayes_params = hyper_param_bayesian_catboost(x_train, y_train, x_test, y_test)
        # print(f"CatBoost Bayesian Optimisation || Best params: {cat_best_bayes_params}")
        xgb_best_bayes_params = {'colsample_bylevel': 0.6176457836790397, 'gamma': 0.6385903643733482, 'lambda': 1.240399567833503, 'learning_rate': 0.10484252948485864, 'max_depth': 3, 'subsample': 0.488844680535995}
        xgb_best_bayes_params = hyper_param_bayesian_xgboost(x_train, y_train, x_test, y_test)
        # print(f"XGBoost Bayesian Optimisation || Best params: {xgb_best_bayes_params}")
    except Exception as e:
        print(f"Error during Bayesian optimisation: {e}")
        return

    # Train models on grid search and calculate RMSE
    try:
        cat_grid_rmse, cat_grid_model = cross_validate_catboost(x_train, y_train, x_test, y_test, cat_best_grid_params)
        print(f"Grid search CatBoost RMSE: {cat_grid_rmse}")
        xgb_grid_rmse, xgb_grid_model = cross_validate_xgboost(x_train, y_train, x_test, y_test, xgb_best_grid_params)
        print(f"Grid search XGBoost RMSE: {xgb_grid_rmse}")
    except Exception as e:
        print(f"Error during grid model training: {e}")
        return

    # Train models on bayesian optimisation and calculate RMSE
    try:
        cat_bayes_rmse, cat_bayes_model = cross_validate_catboost(x_train, y_train, x_test, y_test, cat_best_bayes_params)
        print(f"Bayes Optimisation CatBoost RMSE: {cat_bayes_rmse}")
        xgb_bayes_rmse, xgb_bayes_model = cross_validate_xgboost(x_train, y_train, x_test, y_test, xgb_best_bayes_params)
        print(f"Bayes Optimisation XGBoost RMSE: {xgb_bayes_rmse}")
    except Exception as e:
        print(f"Error during Bayesian model training: {e}")
        return

    # Predict FWPM count
    try:
        predict_on_full_dataset(df_train, cat_basic_model, "Train", "CatBoost Basic Search Model")
        predict_on_full_dataset(df_train, xgb_basic_model, "Train", "XGBoost Basic Search Model")
        predict_on_full_dataset(df_train, cat_grid_model, "Train", "CatBoost Grid Search Model")
        predict_on_full_dataset(df_train, xgb_grid_model, "Train", "XGBoost Grid Search Model")
        predict_on_full_dataset(df_train, cat_bayes_model, "Train", "CatBoost Bayes Optimisation Model")
        predict_on_full_dataset(df_train, xgb_bayes_model, "Train", "XGBoost Bayes Optimisation Model")
        predict_on_full_dataset(df_test, cat_basic_model, "Test", "CatBoost Basic Search Model")
        predict_on_full_dataset(df_test, xgb_basic_model, "Test", "XGBoost Basic Search Model")
        predict_on_full_dataset(df_test, cat_grid_model, "Test", "CatBoost Grid Search Model")
        predict_on_full_dataset(df_test, xgb_grid_model, "Test", "XGBoost Grid Search Model")
        predict_on_full_dataset(df_test, cat_bayes_model, "Test", "CatBoost Bayes Optimisation Model")
        predict_on_full_dataset(df_test, xgb_bayes_model, "Test", "XGBoost Bayes Optimisation Model")
    except Exception as e:
        print(f"Error during prediction: {e}")
        return

    try:
        xgboost_predictions_test = xgb_grid_model.predict(x_test)
        plot_regression_results(y_test, xgboost_predictions_test)
    except Exception as e:
        print(f"Error during plotting results: {e}")


if __name__ == "__main__":
    main()
