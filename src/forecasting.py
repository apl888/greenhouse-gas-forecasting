import numpy as np
from scipy import stats
from scipy.stats import norm
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.stats.diagnostic import acorr_ljungbox

from .model_evaluation import residual_diagnostics 

# ---------------------------------------------------------
# Single-origin forecasting
# ---------------------------------------------------------

def single_origin_forecast(
    fitted_result,
    forecast_index,
    model_name,
    exog=None,
    target_coverage=0.95,
):
    """
    Generate uncalibrated single-origin forecasts and Gaussian prediction intervals over a specified horizon.

    Parameters
    ----------
    fitted_result : fitted statsmodels or sktime model
        Fitted forecasting model.
    forecast_index : pandas Index
        Dates corresponding to the forecast horizon.
    model_name : str
        Name of the fitted model.
    exog : pandas DataFrame or None
        Future exogenous variables, if required.
    target_coverage : float, default=0.95
        Nominal prediction interval coverage.

    Returns
    -------
    pandas DataFrame
        Forecast means, standard deviations, and prediction
        interval limits.
    """

    n_forecast = len(forecast_index)
    
    # Validate forecast index.
    if not isinstance(forecast_index, pd.DatetimeIndex):
        raise TypeError('forecast_index must be a pandas DatetimeIndex.')

    if not forecast_index.is_unique:
        raise ValueError('Forecast dates must be unique.')

    if not forecast_index.is_monotonic_increasing:
        raise ValueError('Forecast dates must be in chronological order.')

    if n_forecast == 0:
        raise ValueError('Forecast index cannot be empty.')

    if not 0 < target_coverage < 1:
        raise ValueError('target_coverage must be between 0 and 1.')
    
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError('model_name must be a non-empty string.')

    # Validate future exogenous variables.
    if exog is not None:

        if len(exog) != n_forecast:
            raise ValueError(
                'Exogenous variables must match the forecast horizon.'
            )

        if not isinstance(exog, (pd.DataFrame, pd.Series, np.ndarray)):
            raise TypeError(
                'exog must be a pandas DataFrame, Series, NumPy array, or None.'
            )

        if not np.isfinite(np.asarray(exog, dtype=float)).all():
            raise ValueError(
                'Exogenous variables contain non-finite values.'
            )

        if isinstance(exog, (pd.DataFrame, pd.Series)):
            if not exog.index.equals(forecast_index):
                raise ValueError(
                    'Exogenous-variable index must match forecast_index '
                    'in the same order.'
                )

    # Generate point forecasts and predictive variances

    # Statsmodels-style models
    if hasattr(fitted_result, 'get_forecast'):

        forecast_kwargs = {'steps': n_forecast}

        if exog is not None:
            forecast_kwargs['exog'] = exog

        fc = fitted_result.get_forecast(**forecast_kwargs)

        mu = np.asarray(fc.predicted_mean).reshape(-1)

        # Extract predictive variance
        if hasattr(fc, 'var_pred_mean'):
            variance = np.asarray(fc.var_pred_mean).reshape(-1)
        
        elif hasattr(fc, 'se_mean'):
            sigma_native = np.asarray(fc.se_mean).reshape(-1)
            variance = sigma_native ** 2

        else:
            raise AttributeError(
                'Forecast result does not provide predictive variance '
                'or standard errors.'
            )

    # Sktime-style models
    elif hasattr(fitted_result, 'predict') and hasattr(fitted_result, 'predict_var'):

        fh = np.arange(1, n_forecast + 1)

        predict_kwargs = {'fh': fh}
        if exog is not None:
            predict_kwargs['X'] = exog

        y_pred = fitted_result.predict(**predict_kwargs)
        pred_var = fitted_result.predict_var(**predict_kwargs)

        mu = np.asarray(y_pred).reshape(-1)
        variance = np.asarray(pred_var).reshape(-1)

    else:
        raise TypeError(
            f"Unsupported forecasting object: {type(fitted_result).__name__}. "
            "Expected a statsmodels result with get_forecast() or a "
            "sktime forecaster with predict() and predict_var()."
        )

    # Validate forecast output dimensions and values.

    mu = np.asarray(mu).reshape(-1)
    variance = np.asarray(variance).reshape(-1)

    if len(mu) != n_forecast or len(variance) != n_forecast:
        raise ValueError(
            'Forecast output length does not match forecast horizon.'
        )

    if not np.isfinite(mu).all():
        raise ValueError('Non-finite point forecasts detected.')

    if not np.isfinite(variance).all():
        raise ValueError('Non-finite predictive variances detected.')

    # Validate predictive variances.
    # Allow only tiny negative values attributable to numerical precision.

    variance_tol = 1e-10

    if np.any(variance < -variance_tol):
        raise ValueError(
            'Substantially negative predictive variances detected.'
        )

    # Correct tiny negative numerical values to zero.
    variance = np.where(variance < 0, 0.0, variance)

    sigma = np.sqrt(variance)

    # Calculate Gaussian prediction intervals

    alpha = 1 - target_coverage
    z_value = norm.ppf(1 - alpha / 2)

    lower = mu - z_value * sigma
    upper = mu + z_value * sigma
    
    # Validate prediction intervals.
    if not (
        np.isfinite(lower).all()
        and np.isfinite(upper).all()
        and (lower < upper).all()
    ):
        raise ValueError('Invalid prediction intervals detected.')

    # Construct forecast dataframe
    
    suffix = int(round(target_coverage * 100))

    forecast_df = pd.DataFrame({
        'date'           : forecast_index,
        'horizon'        : np.arange(1, n_forecast + 1),
        'mu'             : mu,
        'sigma'          : sigma,
        f'lower_{suffix}': lower,
        f'upper_{suffix}': upper,
        'model'          : model_name,
    })

    return forecast_df


# ---------------------------------------------------------
# Original single-origin forecasting
# ---------------------------------------------------------

# def single_origin_forecast(
#     fitted_result,
#     test_series,
#     exog_test,
#     scale_factors,
#     final_alpha,
#     target_coverage=0.95,
# ):
#     """
#     Generate single-origin forecast over full test period with
#     variance scaling and ACI initialization from training.
    
#     Parameters
#     ----------
#     fitted_result  : fitted statsmodels or sktime model result
#     test_series    : pd.Series — test observations with DatetimeIndex
#     exog_test      : pd.DataFrame or None — exogenous variables for test period
#     scale_factors  : pd.Series indexed by horizon — variance scaling factors
#     final_alpha    : pd.Series indexed by horizon — ACI alpha at end of training
#     target_coverage: float — nominal coverage level (default 0.95)

#     Returns
#     -------
#     pd.DataFrame with one row per test week
#     """
#     n_test     = len(test_series)
    
#     # --- generate point forecasts and standard errors ----------
    
#     # statsmodels-style models
#     if hasattr(fitted_result, "get_forecast"):
#         fc = fitted_result.get_forecast(
#             steps=n_test,
#             exog=exog_test
#         )
#         mu = np.asarray(fc.predicted_mean).flatten()
#         sigma = np.asarray(fc.se_mean).flatten()
    
#     # sktime-style models, including AutoETS
#     elif hasattr(fitted_result, "predict"):
#         fh = np.arange(1, n_test + 1)
        
#         # Only pass X if exog_test is not None
#         predict_kwargs = {'fh': fh}
#         if exog_test is not None:
#             predict_kwargs['X'] = exog_test
    
#         y_pred = fitted_result.predict(**predict_kwargs)
#         mu = np.asarray(y_pred).flatten()
    
#         var_kwargs = {'fh': fh}
#         if exog_test is not None:
#             var_kwargs['X'] = exog_test
    
#         pred_var = fitted_result.predict_var(**var_kwargs)
        
#         # predict_var is available in sktime's AutoETS but its output format can vary.
#         # It sometimes returns a DataFrame with a MultiIndex column rather than a simple array. 
#         # Add a defensive flatten:
#         if hasattr(pred_var, 'values'):
#             var = pred_var.values.flatten()
#         else:
#             var = np.asarray(pred_var).flatten()
    
#         # numerical safety
#         var = np.maximum(var, 0)
#         sigma = np.sqrt(var)
    
#     else:
#         raise TypeError(
#             f"Unsupported forecasting object: "
#             f"{type(fitted_result).__name__}"
#         )

#     # --- pre-compute horizon caps once outside the loop ----------
#     sf_horizons    = sorted(scale_factors.index.tolist())
#     alpha_horizons = sorted(final_alpha.index.tolist())
    
#     # --- build per-horizon results ----------
#     rows = []
#     for i in range(n_test):
#         h = i + 1
        
#         # Scale factor: use largest evaluation horizon <= h
#         h_sf      = max([x for x in sf_horizons if x <= h], default=sf_horizons[0])
#         sf        = scale_factors.loc[h_sf]
#         sigma_cal = sigma[i] * sf

#         # ACI alpha: use largest evaluation horizon <= h
#         h_alpha = max([x for x in alpha_horizons if x <= h], default=alpha_horizons[0])
#         alpha_t = final_alpha.loc[h_alpha]
#         z_t = stats.norm.ppf(1 - alpha_t / 2)
        
#         lower = mu[i] - z_t * sigma_cal
#         upper = mu[i] + z_t * sigma_cal
#         y_true = test_series.iloc[i]
        
#         covered = float(lower <= y_true <= upper)

#         # analytical normal CRPS
#         z_score = (y_true - mu[i]) / sigma_cal
#         phi = stats.norm.pdf(z_score)
#         Phi = stats.norm.cdf(z_score)
#         crps = sigma_cal * (
#             z_score*(2*Phi-1) 
#             + 2*phi 
#             - 1/np.sqrt(np.pi)
#             )

#         rows.append({
#             'horizon'          : h,
#             'date'             : test_series.index[i],
#             'y_true'           : y_true,
#             'y_pred'           : mu[i],
#             'sigma'            : sigma[i],
#             'sigma_calibrated' : sigma_cal,
#             'lower_aci'        : lower,
#             'upper_aci'        : upper,
#             'covered_aci'      : covered,
#             'alpha_t'          : alpha_t,
#             'crps'             : crps,
#             'error'            : mu[i] - y_true,
#             'abs_error'        : abs(mu[i] - y_true),
#         })

#     return pd.DataFrame(rows)

# ---------------------------------------------------------
# Evaluate forecasts
# ---------------------------------------------------------

def evaluate_forecasts(
    forecast_df,
    test_series,
    coverages=(0.80, 0.90, 0.95),
    require_consecutive_horizons=True
):
    """
    Evaluate a single-origin forecast against observed test data.
    
    Parameters
    ----------
    forecast_df : pd.DataFrame
        Single-origin forecasts with dates, horizons, forecast
        means, model identity, and optional predictive
        standard deviations.

    test_series : pd.Series
        Observed test values indexed by forecast date.

    coverages : tuple, default=(0.80, 0.90, 0.95)
        Nominal prediction interval coverage levels.

    require_consecutive_horizons : bool, default=True
        If True, require forecast horizons to be consecutive
        integers starting at 1. If False, permit subsets of
        forecast horizons, such as forecasts corresponding
        only to measured observations. Original forecast
        lead times must be preserved.

    Returns
    -------
    evaluated_df : pd.DataFrame
        Individual forecasts with observed values and evaluation metrics.
    point_summary_df : pd.DataFrame
        Point-forecast metrics overall and by horizon group.
    interval_summary_df : pd.DataFrame
        Probabilistic metrics for forecasts with predictive standard deviations.
    """
    # Validate forecast object
    if not isinstance(forecast_df, pd.DataFrame):
        raise TypeError('forecast_df must be a pandas DataFrame.')

    if not isinstance(test_series, pd.Series):
        raise TypeError('test_series must be a pandas Series.')
    
    if forecast_df.empty:
        raise ValueError('forecast_df cannot be empty.')

    if test_series.empty:
        raise ValueError('test_series cannot be empty.')
    
    # Validate horizon-validation mode.
    if not isinstance(require_consecutive_horizons, (bool, np.bool_)):
        raise TypeError(
            'require_consecutive_horizons must be a Boolean.'
    )

    required_cols = {'date', 'horizon', 'mu', 'model'}

    missing_cols = required_cols.difference(forecast_df.columns)
    if missing_cols:
        raise ValueError(f"Missing forecast columns: {missing_cols}")
    
    # Validate forecast date column.
    if not pd.api.types.is_datetime64_any_dtype(forecast_df['date']):
        raise TypeError(
            "Forecast 'date' column must contain datetime values."
        )

    if forecast_df['date'].isna().any():
        raise ValueError('Forecast dates cannot contain missing values.')
    
    # Validate model identity
    if forecast_df['model'].isna().any():
        raise ValueError('Forecast model names cannot be missing.')

    if not forecast_df['model'].map(
        lambda name: isinstance(name, str) and bool(name.strip())
    ).all():
        raise ValueError('Forecast model names must be non-empty strings.')

    if forecast_df['model'].nunique() != 1:
        raise ValueError(
            'forecast_df must contain forecasts from exactly one model.'
        )

    has_uncertainty = 'sigma' in forecast_df.columns

    if forecast_df['date'].duplicated().any():
        raise ValueError("Forecast dates must be unique.")

    if test_series.index.duplicated().any():
        raise ValueError("Test-series dates must be unique.")
    
    if not isinstance(test_series.index, pd.DatetimeIndex):
        raise TypeError('test_series must have a DatetimeIndex.')

    if len(forecast_df) != len(test_series):
        raise ValueError(
            "Forecast and test series must contain the same number of dates."
        )
        
    # Validate forecast-date alignment.
    # Forecast dates must match the test-series dates in exactly the same order.
    if not pd.DatetimeIndex(forecast_df['date']).equals(
        test_series.index
    ):
        raise ValueError(
            'Forecast dates must match the test-series index '
            'in the same order.'
        )

    # Validate chronological ordering of forecast dates.
    if not forecast_df['date'].is_monotonic_increasing:
        raise ValueError(
            'Forecast dates must be in chronological order.'
        )

    # Validate requested coverage levels.
    if not isinstance(coverages, (tuple, list, np.ndarray)):
        raise TypeError(
            'coverages must be a tuple, list, or NumPy array.'
        )

    if len(coverages) == 0:
        raise ValueError('At least one coverage level must be provided.')

    if not all(
        isinstance(c, (int, float, np.integer, np.floating))
        and np.isfinite(c)
        and 0 < c < 1
        for c in coverages
    ):
        raise ValueError(
            'Coverage levels must be finite numeric values between 0 and 1.'
        )

    if len(set(coverages)) != len(coverages):
        raise ValueError('Coverage levels must be unique.')
    
    # Ensure coverage levels generate unique column suffixes.
    suffixes = [int(round(c * 100)) for c in coverages]

    if len(set(suffixes)) != len(suffixes):
        raise ValueError(
            'Coverage levels must generate unique integer percentage suffixes.'
        )

    # Add observed values to the forecast DataFrame.
    evaluated_df = forecast_df.copy()
    evaluated_df['y_true'] = test_series.to_numpy()

    # Validate numeric forecast values.
    # Forecast means and horizons
    numeric_cols = ['mu', 'horizon']

    # Include predictive standard deviations when available
    if has_uncertainty:
        numeric_cols.append('sigma')

    for col in numeric_cols:
        if not pd.api.types.is_numeric_dtype(forecast_df[col]):
            raise TypeError(f"Forecast column '{col}' must be numeric.")

    # Observed values
    if not pd.api.types.is_numeric_dtype(test_series):
        raise TypeError('test_series must contain numeric values.')
    
    if forecast_df[numeric_cols].isna().any().any():
        raise ValueError('Forecast values contain missing values.')

    if test_series.isna().any():
        raise ValueError('Observed values contain missing values.')

    # Check for non-finite values
    if not np.isfinite(
        forecast_df[numeric_cols].to_numpy(dtype=float)
    ).all():
        raise ValueError('Forecast values contain non-finite values.')

    if not np.isfinite(test_series.to_numpy(dtype=float)).all():
        raise ValueError('Observed values contain non-finite values.')

    # Predictive standard deviations must be positive
    if has_uncertainty and (forecast_df['sigma'] <= 0).any():
        raise ValueError(
            'All predictive standard deviations must be positive.'
        )

    # Validate forecast horizons.
    horizons = evaluated_df['horizon']

    if not (horizons > 0).all():
        raise ValueError('Forecast horizons must be positive.')

    if not pd.api.types.is_integer_dtype(horizons):
        raise TypeError('Forecast horizons must contain integers.')

    if horizons.duplicated().any():
        raise ValueError('Forecast horizons must be unique.')

    if not horizons.is_monotonic_increasing:
        raise ValueError('Forecast horizons must be in chronological order.')
    
    if require_consecutive_horizons:
        if not np.array_equal(
            horizons.to_numpy(),
            np.arange(1, len(horizons) + 1)
        ):
            raise ValueError(
                'Forecast horizons must be consecutive integers starting at 1.'
            )
            
    # Validate consistency between forecast dates and weekly horizons.
    date_gaps = evaluated_df['date'].diff().iloc[1:]
    horizon_gaps = horizons.diff().iloc[1:]

    expected_date_gaps = pd.to_timedelta(
        horizon_gaps * 7,
        unit='D'
    )

    if not (date_gaps == expected_date_gaps).all():
        raise ValueError(
            'Forecast date spacing is inconsistent with weekly forecast horizons.'
        )

    # Point forecast errors: positive values indicate underprediction.
    evaluated_df['error'] = evaluated_df['y_true'] - evaluated_df['mu']
    evaluated_df['absolute_error'] = evaluated_df['error'].abs()
    evaluated_df['squared_error'] = evaluated_df['error'] ** 2
    
    if not np.isfinite(
        evaluated_df[['error', 'absolute_error', 'squared_error']].to_numpy()
    ).all():
        raise ValueError('Non-finite point-forecast metrics detected.')

    # Calculate Gaussian CRPS when predictive standard deviations are available.
    if has_uncertainty:
        z = evaluated_df['error'] / evaluated_df['sigma']

        evaluated_df['crps'] = evaluated_df['sigma'] * (
            z * (2 * norm.cdf(z) - 1)
            + 2 * norm.pdf(z)
            - 1 / np.sqrt(np.pi)
        )
    
        # check that CRPS is not negative
        if not np.isfinite(evaluated_df['crps']).all():
            raise ValueError('Non-finite CRPS values detected.')

        if (evaluated_df['crps'] < 0).any():
            raise ValueError('Negative CRPS values detected.')

    # Group forecasts by lead time.
    evaluated_df['horizon_group'] = pd.cut(
        evaluated_df['horizon'],
        bins=[0, 13, 26, 52, np.inf],
        labels=['1-13', '14-26', '27-52', '53+']
    )

    # Helper for calculating summary metrics.
    def summarize_point(group, group_label):
        return {
            'model': group['model'].iloc[0],
            'horizon_group': group_label,
            'n_forecasts': len(group),
            'mae': group['absolute_error'].mean(),
            'rmse': np.sqrt(group['squared_error'].mean()),
            'bias': group['error'].mean()
        }

    def get_groups():
        groups = [('Overall', evaluated_df)]

        for group_label in ['1-13', '14-26', '27-52', '53+']:
            group = evaluated_df[
                evaluated_df['horizon_group'] == group_label
            ]

            if not group.empty:
                groups.append((group_label, group))

        return groups

    # Point forecast summaries.
    point_summary_df = pd.DataFrame([
        summarize_point(group, group_label)
        for group_label, group in get_groups()
    ])

    # Return point metrics only for forecasts without predictive variance.
    if not has_uncertainty:
        return evaluated_df, point_summary_df, pd.DataFrame()

    # Calculate prediction intervals at each requested coverage level.
    interval_rows = []

    for coverage in coverages:

        alpha = 1 - coverage
        z_value = norm.ppf(1 - alpha / 2)

        suffix = int(round(coverage * 100))

        lower_col   = f'lower_{suffix}'
        upper_col   = f'upper_{suffix}'
        covered_col = f'covered_{suffix}'
        width_col   = f'interval_width_{suffix}'
        score_col   = f'interval_score_{suffix}'

        evaluated_df[lower_col] = (
            evaluated_df['mu'] - z_value * evaluated_df['sigma']
        )

        evaluated_df[upper_col] = (
            evaluated_df['mu'] + z_value * evaluated_df['sigma']
        )
        
        # Validate prediction intervals.
        lower = evaluated_df[lower_col].to_numpy()
        upper = evaluated_df[upper_col].to_numpy()

        if not (
            np.isfinite(lower).all()
            and np.isfinite(upper).all()
            and (lower < upper).all()
        ):
            raise ValueError(
                'Invalid prediction intervals detected.'
            )

        evaluated_df[covered_col] = (
            (evaluated_df['y_true'] >= evaluated_df[lower_col])
            & (evaluated_df['y_true'] <= evaluated_df[upper_col])
        )

        evaluated_df[width_col] = (
            evaluated_df[upper_col] - evaluated_df[lower_col]
        )

        evaluated_df[score_col] = (
            evaluated_df[width_col]
            + (2 / alpha)
            * (evaluated_df[lower_col] - evaluated_df['y_true']).clip(lower=0)
            + (2 / alpha)
            * (evaluated_df['y_true'] - evaluated_df[upper_col]).clip(lower=0)
        )
        
        if not np.isfinite(evaluated_df[score_col]).all():
            raise ValueError(f"Non-finite interval scores detected at {suffix}% coverage.")

        # Summarize interval performance overall and by horizon group.
        for group_label, group in get_groups():

            interval_rows.append({
                'model'              : group['model'].iloc[0],
                'horizon_group'      : group_label,
                'coverage_level'     : coverage,
                'n_forecasts'        : len(group),
                'mean_crps'          : group['crps'].mean(),
                'coverage'           : group[covered_col].mean(),
                'mean_interval_width': group[width_col].mean(),
                'mean_interval_score': group[score_col].mean()
            })

    interval_summary_df = pd.DataFrame(interval_rows)

    return evaluated_df, point_summary_df, interval_summary_df

# ---------------------------------------------------------
# sanity check for refitting model on full series
# ---------------------------------------------------------

def sanity_check_model_fit(
    result, 
    series, 
    model_name
    ):
        """
        Perform basic sanity checks on a refitted forecasting model.

        Checks the optimizer convergence status and validates the input
        time series for numeric, finite observations and a unique,
        chronological weekly DatetimeIndex.

        Parameters
        ----------
        result : statsmodels results object
            Fitted model results. The function checks the optimizer
            convergence status using the `mle_retvals` attribute.
        full_series : pandas.Series
            Complete weekly time series used to fit the model. Must
            contain at least two finite numeric observations and have
            a unique, chronological DatetimeIndex with seven-day
            intervals.
        model_name : str
            Name of the fitted model, used in the diagnostic output.

        Returns
        -------
        bool
            True if optimizer convergence is explicitly reported as
            successful and the weekly index passes validation.
            False if convergence information is unavailable or
            unsuccessful, or if a non-weekly gap is detected.

        Raises
        ------
        TypeError
            If `full_series` is not a pandas Series, its index is not
            a DatetimeIndex, or its values are not numeric.
        ValueError
            If `full_series` is empty, contains fewer than two
            observations, contains non-finite values, has duplicate
            dates, or is not chronologically ordered.

        Notes
        -----
        This function performs basic refit and time-index checks.
        It does not assess residual autocorrelation, parameter
        stability, forecast accuracy, or predictive uncertainty.
        Those diagnostics are evaluated separately.
        """
        # validate full series
        if not isinstance(series, pd.Series):
            raise TypeError('series must be a pandas Series.')

        if series.empty:
            raise ValueError('series must not be empty.')
        
        if len(series) < 2:
            raise ValueError('series must contain at least two observations.')
        
        # DatetimeIndex check
        if not isinstance(series.index, pd.DatetimeIndex):
            raise TypeError('series must have a DatetimeIndex.')
        
        # validate the series values
        if not pd.api.types.is_numeric_dtype(series):
            raise TypeError('series must contain numeric values.')

        if not np.isfinite(series.to_numpy(dtype=float)).all():
            raise ValueError('series contains non-finite values.')
        
        print(f"\n{'='*50}\nSanity check: {model_name} refit on {series.index[0].date()} "
            f"to {series.index[-1].date()}\n{'='*50}")

        issues = []

        # Validate optimizer convergence.
        if not hasattr(result, 'mle_retvals'):
            issues.append('Optimizer convergence information is unavailable.')
        else:
            converged = result.mle_retvals.get('converged')

            if not isinstance(converged, (bool, np.bool_)) or not converged:
                issues.append('Optimizer did not report successful convergence.')

        # Validate weekly time-series index.
        if not series.index.is_unique:
            raise ValueError('series index must contain unique dates.')

        if not series.index.is_monotonic_increasing:
            raise ValueError('series index must be chronological.')

        gap = series.index.to_series().diff().dropna()

        if not (gap == pd.Timedelta(days=7)).all():
            issues.append('Non-weekly gap detected in series index.')

        if issues:
            print("⚠ ISSUES FOUND:")
            for i in issues:
                print(f"  - {i}")
        else:
            print("✓ No issues detected — convergence and weekly-index checks passed.")

        return len(issues) == 0

# example usage:

# ucm_check_refit = sanity_check_model_fit(
    # model_fits_full_series['UCM'], 
    # full_series, 
    # 'UCM'
    # )


def fit_and_check_full_series(
    name, 
    model_spec_dict, 
    model_class, 
    start_params,
    full_series
):
    """
    Fit a forecasting model to the full historical time series and
    perform basic model and residual diagnostics.

    The fitted model is intended for generating operational forecasts
    beyond the end of the available historical data.

    Parameters
    ----------
    name : str
        Name of the model, used in diagnostic output.
    model_spec_dict : dict
        Dictionary of model specification parameters passed to
        the model constructor.
    model_class : callable
        Forecasting model class used to instantiate the model.
    start_params : array-like or pandas.Series
        Initial parameter estimates supplied to the optimizer.
        Typically obtained from the corresponding model fitted
        on the historical training data.
    full_series : pandas.Series
        Complete historical time series used to fit the model.
        Must contain finite numeric observations with a valid
        weekly DatetimeIndex.

    Returns
    -------
    result : statsmodels results object
        Fitted model results estimated using the full historical
        series.
    diag : dict or other diagnostic results
        Results returned by residual_diagnostics(), including
        applicable residual diagnostic statistics.
    ok : bool
        True if the refit passes the convergence and weekly-index
        checks performed by sanity_check_refit(); False otherwise.

    Notes
    -----
    Residual diagnostics are performed on historical in-sample
    residuals, not on future forecast errors.

    The returned model can subsequently be used to generate
    forecasts and native prediction intervals for unobserved
    future observations.

    A successful sanity check does not guarantee good forecasting
    performance or well-calibrated prediction intervals. Those
    properties must be assessed separately using held-out data.
    """
    
    model = model_class(
        full_series, 
        **model_spec_dict
    )
    result = model.fit(
        start_params=start_params,
        method='lbfgs',
        maxiter=2000,
        disp=False,
        optim_score='approx'
    )

    print(f"\n{name} Results Summary Table")
    print(result.summary().tables[1])
    diag = residual_diagnostics(
        result.resid,
        burnin=52,
        title=f"{name} - full series",
        plot=True,
        return_results=True
    )
    ok = sanity_check_refit(
        result,
        full_series,
        name
    )

    return result, diag, ok


# ---------------------------------------------------------
# final operational forecast following model fit on full series
# ---------------------------------------------------------

# NOTE: to be used when intervals are calibrated via variance scaling, API, etc.  

def operational_forecast(
    name, 
    model_fits_dict,
    calibration_dict,
    full_series,
    n_forecast=52, 
    target_coverage=0.95
    ):
    result = model_fits_dict[name]
    cal = calibration_dict[name]
    final_alpha = cal['calibrations'][target_coverage]['final_alpha']

    alpha_h = np.array(sorted(final_alpha.index)); alpha_v = final_alpha.loc[alpha_h].values
    sf_h = np.array(sorted(cal['scale_factors'].index)); sf_v = cal['scale_factors'].loc[sf_h].values
    
    fc = result.get_forecast(steps=n_forecast)
    mu, sigma = fc.predicted_mean, fc.se_mean
    last_date = full_series.index[-1]

    rows = []
    for i in range(n_forecast):
        h = i + 1
        alpha_t = np.interp(h, alpha_h, alpha_v)
        sf = np.interp(h, sf_h, sf_v)
        sigma_cal = sigma.iloc[i] * sf
        z_t = stats.norm.ppf(1 - alpha_t / 2)
        rows.append({
            'model'           : name, 
            'horizon'         : h, 
            'date'            : last_date + pd.Timedelta(weeks=h),
            'y_pred'          : mu.iloc[i], 
            'sigma_calibrated': sigma_cal,
            'lower'           : mu.iloc[i] - z_t*sigma_cal,
            'upper'           : mu.iloc[i] + z_t*sigma_cal
        })
    return pd.DataFrame(rows)