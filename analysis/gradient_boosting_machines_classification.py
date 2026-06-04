import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from hyperopt import hp, fmin, tpe, Trials, STATUS_OK
from sklearn.metrics import accuracy_score, classification_report
from catboost import CatBoostClassifier, Pool, cv
import xgboost as xgb
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from load_config import ConfigHandler


def load_data(file_path):
    """Load data from a CSV file into a pandas DataFrame."""
    return pd.read_csv(file_path)


def prepare_data(df):
    """Prepare data for modelling (dropping unimportant dimensions), and return an 80/20 training test dataset."""
    x = df.drop(['ID', 'Enrolled At', "Nr. FWPM next Semester"], axis=1)
    y = df['Nr. FWPM next Semester']
    y = (y > 0).astype(int)  # Convert target to binary classification
    return train_test_split(x, y, test_size=0.2, random_state=42)


def train_catboost(X_train, y_train, X_test, y_test, depth, iterations, learning_rate, leaf_estimation_iterations, l2_leaf_reg):
    """Train a CatBoost model and return the accuracy."""
    model = CatBoostClassifier(
        iterations=iterations,
        learning_rate=learning_rate,
        depth=depth,
        leaf_estimation_iterations=leaf_estimation_iterations,
        l2_leaf_reg=l2_leaf_reg,
        loss_function='Logloss',
        eval_metric='Accuracy',
        random_seed=42,
        verbose=False
    )
    model.fit(X_train, y_train, eval_set=(X_test, y_test), use_best_model=True)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    return accuracy, model


def hyper_param_grid_catboost(X_train, y_train):
    param_grid = {
        'depth': [4, 5, 6, 7, 8],
        'learning_rate': [0.005, 0.01, 0.02, 0.05],
        'iterations': [400, 500, 600, 700, 800],
        'l2_leaf_reg': [1, 3, 6, 9],
        'leaf_estimation_iterations': [1, 3, 10]
    }
    cat_model = CatBoostClassifier(loss_function='Logloss', verbose=False)
    grid_search = GridSearchCV(estimator=cat_model, param_grid=param_grid, cv=3, scoring='accuracy', verbose=0)
    grid_search.fit(X_train, y_train)
    best_params = grid_search.best_params_
    best_accuracy = grid_search.best_score_
    return best_params, best_accuracy


def catboost_objective(space, X_train, y_train, X_test, y_test):
    accuracy, _ = train_catboost(X_train, y_train, X_test, y_test, space['depth'], space['iterations'], space['learning_rate'], space['leaf_estimation_iterations'], space['l2_leaf_reg'])
    return {'loss': -accuracy, 'status': STATUS_OK}  # We minimize -accuracy


def hyper_param_bayesian_catboost(X_train, y_train, X_test, y_test):
    space = {
        'depth': hp.choice('depth', range(1, 5)),
        'iterations': hp.choice('iterations', range(1, 1000)),
        'learning_rate': hp.uniform('learning_rate', 0.001, 0.5),
        'leaf_estimation_iterations': hp.choice('leaf_estimation_iterations', range(1, 100)),
        'l2_leaf_reg': hp.uniform('l2_leaf_reg', 1, 100)
    }
    objective_with_data = lambda space: catboost_objective(space, X_train, y_train, X_test, y_test)
    best_hyperparams = fmin(fn=objective_with_data, space=space, algo=tpe.suggest, max_evals=50, trials=Trials())
    return best_hyperparams


def cross_validate_catboost(X, y, params, n_fold=5):
    cv_data = Pool(data=X, label=y)
    params['loss_function'] = 'Logloss'
    cv_results = cv(pool=cv_data, params=params, fold_count=n_fold, verbose=False)
    best_accuracy = np.max(cv_results['test-Accuracy-mean'])
    return best_accuracy


def train_xgboost(X_train, y_train, X_test, y_test, learning_rate, max_depth, n_estimators):
    """Train an XGBoost model and return the accuracy."""
    model = XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        objective='binary:logistic',
        eval_metric='error',
        seed=42
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False, early_stopping_rounds=10)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    return accuracy, model


def hyper_param_grid_xgboost(X_train, y_train):
    param_grid = {
        'max_depth': [1, 2, 3, 4],
        'learning_rate': [0.05, 0.075, 0.1],
        'n_estimators': [75, 100, 125]
    }
    xgb_model = XGBClassifier(objective='binary:logistic')
    grid_search = GridSearchCV(estimator=xgb_model, param_grid=param_grid, cv=3, scoring='accuracy', verbose=0)
    grid_search.fit(X_train, y_train)
    best_params = grid_search.best_params_
    best_accuracy = grid_search.best_score_
    return best_params, best_accuracy


def cross_validate_xgboost(X, y, params, n_fold=5, n_boost_round=100):
    dtrain = xgb.DMatrix(X, label=y)
    params['objective'] = 'binary:logistic'
    cv_results = xgb.cv(dtrain=dtrain, params=params, nfold=n_fold, num_boost_round=n_boost_round,
                        early_stopping_rounds=10, metrics="error", as_pandas=True, seed=42)
    best_accuracy = (1 - cv_results['test-error-mean']).max()
    return best_accuracy


def plot_classification_results(y_test, predictions):
    """Plot confusion matrix and classification report."""
    from sklearn.metrics import confusion_matrix
    conf_matrix = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.show()

    print("Classification Report:")
    print(classification_report(y_test, predictions))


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

    df_train = load_data(students_csv_path_minus_one_train)
    df_test = load_data(students_csv_path_minus_one_test)
    total_fwpm_actual = np.sum(df_test["Nr. FWPM next Semester"])
    print(f"FWPM next semester = {total_fwpm_actual}")
    x_train, x_test, y_train, y_test = prepare_data(df_train)
    df_test["Nr. FWPM next Semester"] = np.nan
    x_next_semester = df_train.drop(['ID', 'Enrolled At', "Nr. FWPM next Semester"], axis=1)

    #a, b = hyper_param_grid_catboost(x_train, y_train)
    #c, d = hyper_param_grid_xgboost(x_train, y_train)
    grid_bparams = {'depth': 6, 'iterations': 600, 'learning_rate': 0.01, 'leaf_estimation_iterations': 3, 'l2_leaf_reg': 3}
    b = 0.85
    c = {'learning_rate': 0.075, 'max_depth': 2, 'n_estimators': 100}
    d = 0.84

    params_catboost = {
        'iterations': grid_bparams['iterations'],
        'depth': grid_bparams['depth'],
        'learning_rate': grid_bparams['learning_rate'],
        'leaf_estimation_iterations': grid_bparams['leaf_estimation_iterations'],
        'l2_leaf_reg': grid_bparams['l2_leaf_reg'],
        'loss_function': 'Logloss',
        'eval_metric': 'Accuracy',
        'random_seed': 42,
        'verbose': False
    }

    cat_accuracy, cat_model = train_catboost(x_train, y_train, x_test, y_test, grid_bparams['depth'], grid_bparams['iterations'], grid_bparams['learning_rate'], grid_bparams['leaf_estimation_iterations'], grid_bparams['l2_leaf_reg'])
    xgb_accuracy, xgb_model = train_xgboost(x_train, y_train, x_test, y_test, c['learning_rate'], c['max_depth'], c['n_estimators'])

    best_catboost_params = hyper_param_bayesian_catboost(x_train, y_train, x_test, y_test)
    print(f"Best Bayesian CatBoost Hyperparameters: {best_catboost_params}")

    cat_cv_accuracy = cross_validate_catboost(x_train, y_train, params_catboost)
    xgb_cv_accuracy = cross_validate_xgboost(x_train, y_train, c)

    catboost_predictions_actual = cat_model.predict(x_next_semester)
    xgboost_predictions_actual = xgb_model.predict(x_next_semester)
    # Sum total
    total_fwpm_catboost_actual = np.sum(catboost_predictions_actual)
    total_fwpm_xgboost_actual = np.sum(xgboost_predictions_actual)

    print(f"CatBoost || Best params: {grid_bparams} Best Accuracy: {b}")
    print(f"XGBoost || Best params: {c} Best Accuracy: {d}")
    print(f"CatBoost Accuracy: {cat_accuracy}")
    print(f"XGBoost Accuracy: {xgb_accuracy}")
    print(f"CatBoost Cross-Validation Accuracy: {cat_cv_accuracy}")
    print(f"XGBoost Cross-Validation Accuracy: {xgb_cv_accuracy}")
    print(f"CatBoost Predictions Total FWPM on actual: {total_fwpm_catboost_actual}")
    print(f"XGBoost Predictions Total FWPM on actual: {total_fwpm_xgboost_actual}")

    xgboost_predictions_test = xgb_model.predict(x_test)
    plot_classification_results(y_test, xgboost_predictions_test)


if __name__ == "__main__":
    main()
