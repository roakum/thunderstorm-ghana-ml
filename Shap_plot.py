import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from lightgbm import LGBMRegressor, plot_importance
from lightgbm.callback import early_stopping, log_evaluation
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.feature_selection import RFE
from sklearn.utils import resample

from bayes_opt import BayesianOptimization


data = pd.read_excel("data.xlsx")

# Extracting the year and month from the 'year' column
data['time'] = pd.to_datetime(data['year'], format='%m/%y')

# Set the 'time' column as the index
data.set_index('time', inplace=True)

# Add seasonal and long-term trend covariates
data['month'] = data.index.month
data['year'] = data.index.year
data['time_trend'] = data['year'] - data['year'].min()

# Define the cutoff dates for splitting the data
train_cutoff = pd.to_datetime('2008-01', format='%Y-%m')
val_cutoff = pd.to_datetime('2011-01', format='%Y-%m')

# Split the data manually
train_data = data[data.index < train_cutoff]
val_data = data[(data.index >= train_cutoff) & (data.index < val_cutoff)]
test_data = data[data.index >= val_cutoff]

# Define the feature set and target variable


features = ["CAPE", "SI10", "TISR", "CIN", "Lon"]
target = "thunderstorm"

X_train = train_data[features]
y_train = train_data[target]

X_val = val_data[features]
y_val = val_data[target]

X_test = test_data[features]
y_test = test_data[target]


# Define the low and high value thresholds
low_threshold = y_train.quantile(0.05)
high_threshold = y_train.quantile(0.95)

# Separate the low and high value samples
low_samples = train_data[y_train < low_threshold]
high_samples = train_data[y_train > high_threshold]

# Combine the low and high value samples
extreme_samples = pd.concat([low_samples, high_samples])

# Separate features and target for extreme samples
X_extreme = extreme_samples[features]
y_extreme = np.log1p(extreme_samples[target])  # Log-transform the target

# Resample the extreme samples to balance the dataset
def oversample_extreme(X, y, ratio=2.0):
    X_resampled, y_resampled = resample(
        X, y,
        replace=True,  # Sample with replacement
        n_samples=int(len(X) * ratio),  # Oversample by the ratio
        random_state=42
    )
    return X_resampled, y_resampled

# Oversample the low and high values
X_resampled, y_resampled = oversample_extreme(X_extreme, y_extreme)

# Combine the resampled data with the original training data
X_train_augmented = pd.concat([X_train, pd.DataFrame(X_resampled, columns=features)])
y_train_augmented = pd.concat([y_train, pd.Series(y_resampled)])

# Feature selection using RFE with cross-validation
def rfe_selection(X, y, n_features):
    model = LGBMRegressor(random_state=42)
    rfe = RFE(model, n_features_to_select=n_features)
    kf = KFold(n_splits=5, shuffle=False)
    cv_scores = []
    for train_idx, test_idx in kf.split(X):
        X_train_cv, X_test_cv = X.iloc[train_idx], X.iloc[test_idx]
        y_train_cv, y_test_cv = y.iloc[train_idx], y.iloc[test_idx]
        rfe.fit(X_train_cv, y_train_cv)
        y_pred_cv = rfe.predict(X_test_cv)
        cv_scores.append(mean_squared_error(y_test_cv, y_pred_cv))
    print(f"RFE with {n_features} features, CV MSE: {np.mean(cv_scores)}")
    rfe.fit(X, y)
    selected_features = X.columns[rfe.support_]
    return selected_features

# Determine the optimal number of features using RFE
optimal_features = rfe_selection(X_train_augmented, y_train_augmented, n_features=5)

# Update the feature set based on RFE results
X_train_augmented = X_train_augmented[optimal_features]
X_val = X_val[optimal_features]
X_test = X_test[optimal_features]

# Define a function to evaluate the LightGBM model using the validation set
def lightgbm_regression(num_leaves, max_depth, learning_rate, n_estimators, reg_alpha, reg_lambda, min_child_weight):
    model = LGBMRegressor(
        num_leaves=int(num_leaves),
        max_depth=int(max_depth),
        learning_rate=learning_rate,
        n_estimators=int(n_estimators),
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        min_child_weight=min_child_weight,
        objective='regression',  # Use regression for general model
        random_state=42
    )
    model.fit(X_train_augmented, y_train_augmented, eval_set=[(X_val, y_val)], eval_metric='rmse', callbacks=[early_stopping(10), log_evaluation(0)])
    y_val_pred = model.predict(X_val)
    val_mse = mean_squared_error(y_val, y_val_pred)
    return -val_mse

# Hyperparameter bounds for Bayesian optimization

bounds = {
    'num_leaves': (2, 255),
    'max_depth': (2, 20),
    'learning_rate': (0.001, 0.5),
    'n_estimators': (50, 500),
    'reg_alpha': (0, 10),  # Regularization parameters
    'reg_lambda': (0, 10),  # Regularization parameters
    'min_child_weight': (0.01, 10)
}


# Perform Bayesian optimization for the general model
optimizer = BayesianOptimization(
    f=lightgbm_regression,
    pbounds=bounds,
    random_state=42
)
optimizer.maximize(init_points=5, n_iter=100)

# Get the best parameters
best_params = optimizer.max['params']
best_params['num_leaves'] = int(best_params['num_leaves'])
best_params['max_depth'] = int(best_params['max_depth'])
best_params['n_estimators'] = int(best_params['n_estimators'])

# Train the final model with the optimized hyperparameters for the general model
final_model = LGBMRegressor(
    num_leaves=best_params['num_leaves'],
    max_depth=best_params['max_depth'],
    learning_rate=best_params['learning_rate'],
    n_estimators=best_params['n_estimators'],
    reg_alpha=best_params['reg_alpha'],
    reg_lambda=best_params['reg_lambda'],
    min_child_weight=best_params['min_child_weight'],
    objective='regression',
    random_state=42
)

# Train the final model on the combined training and validation sets
X_train_val = pd.concat([X_train_augmented, X_val])
y_train_val = pd.concat([y_train_augmented, y_val])
final_model.fit(X_train_val, y_train_val)

# Make predictions on the test set
y_final_pred = final_model.predict(X_test)

# Transform predictions back to the original scale
#y_final_pred = y_final_pred
#y_test = np.expm1(y_test)

# Calculate and print the mean squared error
final_mse = mean_squared_error(y_test, y_final_pred)
print("Final mean squared error: ", final_mse)

# Calculate and print the R-squared score
r2 = r2_score(y_test, y_final_pred)
print("R-squared:", r2)

# Use SHAP to create summary plot
explainer = shap.TreeExplainer(final_model)
shap_values = explainer.shap_values(X_test)

shap.summary_plot(shap_values, X_test, show=False)

plt.savefig("Ghana_Shap_plot.png", format="png", bbox_inches='tight', pad_inches=0.2, dpi=500)

