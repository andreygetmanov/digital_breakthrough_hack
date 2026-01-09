import numpy as np


def wmsfe(y_true: np.array, y_pred: np.array, features: np.array) -> float:
    """
    Compute the Weighted Mean Squared Forecast Error (WMSFE) metric for multi-series time series predictions.
    
    This metric normalizes forecast errors by the variance of historical features across the dataset,
    providing a scale-invariant measure of prediction accuracy that accounts for the inherent variability
    in each time series. This enables fair comparison of forecast performance across series with different
    scales and volatility patterns.
    
    Args:
        y_true (np.ndarray): Ground truth values matrix of shape (num_of_series, horizon) containing
            actual observed values for each series across the forecast horizon.
        y_pred (np.ndarray): Predicted values matrix of shape (num_of_series, horizon) containing
            model forecasts for each series across the forecast horizon.
        features (np.ndarray): Historical feature matrix of shape (num_of_series, len_of_series)
            used to compute variance scaling factors for normalization.
    
    Returns:
        float: The WMSFE metric value, representing the normalized mean squared error across all
            series and forecast steps. Lower values indicate better forecast accuracy.
    """
    h = y_true.shape[0]
    K = h * y_true.shape[1]

    D = np.array([np.var(features[:, i]) for i in range(features.shape[1])])
    wmsfe = (np.sum((y_true - y_pred) ** 2 / (h * D))) / K
    return wmsfe


def score(wmse_arr: np.array) -> float:
    """
    Compute final aggregated forecast quality score across multiple time series datasets.
        
        Applies a sigmoid-based transformation to individual weighted mean squared errors,
        then averages the results to produce a normalized performance metric. This approach
        emphasizes model performance differences while maintaining bounded output suitable
        for multi-series forecast evaluation.
        
        :param wmse_arr: Array of weighted mean squared error values computed for each time series dataset
        :type wmse_arr: np.array
        :return: Aggregated forecast quality score normalized across all datasets
        :rtype: float
    """
    alpha = 12
    return np.sum([(1.8 - 1.6 / (1 + np.exp(-alpha * el))) for el in wmse_arr]) / len(wmse_arr)


def test_wmsfe_metric():
    """
    Validates the weighted mean squared forecast error metric for multi-series forecasting.
    
    This test ensures that the wmsfe function accurately computes the weighted mean squared
    forecast error across multiple time series, incorporating feature-based weighting to
    reflect the importance of different dimensions in the prediction task. By verifying
    the metric against known test data, this test confirms the correctness of the error
    calculation used for model performance evaluation and comparison.
    
    Args:
        None
    
    Returns:
        None. Asserts that the wmsfe metric computation returns the expected
        value of approximately 0.0024141677188552198.
    """

    features = np.array([[1, 1, 1],
                        [2, 2, 2],
                        [3, 4, 5],
                        [8, 9, 6],
                        [4, 5, 7],
                        [5, 2, 1],
                        [5, 5, 8]])

    y_true = np.array([[2, 3, 4],
                      [3, 2, 3],
                      [4, 1, 2],
                      [5, 0, 1]])

    y_pred = np.array([[2.1, 3.3, 4.2],
                      [3.1, 2.2, 3.1],
                      [4.2, 1.4, 2.5],
                      [5.2, 0.1, 1.2]])

    assert np.equal(wmsfe(y_true, y_pred, features), 0.0024141677188552198)