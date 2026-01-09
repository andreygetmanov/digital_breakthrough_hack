import json
from copy import deepcopy
from os.path import exists

import numpy as np
import pandas as pd
import os

from fedot.core.data.multi_modal import MultiModalData
from fedot.core.pipelines.pipeline_builder import PipelineBuilder
from joblib import Parallel, delayed
from scipy.spatial import distance

from fedot.core.composer.metrics import MAE
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.data.data import InputData
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import TaskTypesEnum, Task, TsForecastingParams
from fedot.core.data.data_split import train_test_data_setup
from examples.advanced.time_series_forecasting.nemo_multiple import mean_absolute_percentage_error as mape
from typing import Union, Tuple, Dict

from matplotlib import pyplot as plt

from metric import wmsfe

ROOT_PATH_DATA = os.path.join(os.getcwd(), 'data')


class FedotWrapper:
    """
    Wrapper class for FEDOT-based time series forecasting with quantile and correlation-based approaches.
    
        This class provides a comprehensive interface for training and evaluating time series forecasting
        models using the FEDOT framework. It supports both meta-forecasting (without exogenous variables)
        and exogenous forecasting (with additional external variables). The class handles data loading,
        pipeline construction, model training with fine-tuning, prediction generation, and result
        visualization. It implements two selection strategies for choosing appropriate forecasting
        pipelines: quantile-based matching and correlation-based matching.
    
        Attributes:
            approach: The forecasting methodology used, either 'quantile' or 'correlation' for selecting
                appropriate reference time series.
            train_ts: A pandas DataFrame containing the training time series data loaded from the training
                data source.
            path_to_models_params: The file system path to the directory containing pipeline and model
                parameter configurations.
    
        Methods:
            - __init__
            - get_quantiles_vector_for_ts
            - _get_horizons_to_predict
            - get_nearest_ts_quantile_name
            - _cut_train_from_test
            - get_ts_name_with_most_correlation
            - predict_train
            - predict
            - eval_file
            - make_meta_forecast
            - make_exog_forecast
            - _complete_column_with_preds
            - _get_test_number
            - _get_pipeline
            - _save_result
            - _visualize_preds
            - return_exog_pipeline
            - is_exogenous_df
            - return_exogenous_df
    """

    def __init__(self):
        """
        Initialize the forecasting model wrapper for time series prediction evaluation.
        
        This constructor sets up the quantile-based forecasting approach and prepares
        the necessary data and configuration paths for model evaluation and metric computation
        across multiple time series datasets.
        
        Args:
            None
        
        Attributes:
            approach (str): The forecasting methodology, set to 'quantile' for quantile-based 
                predictions that enable probabilistic forecasting and weighted error metrics.
            train_ts (pd.DataFrame): Training time series data loaded from 'Train.xlsx' in the 
                data directory, used as reference for model evaluation and metric calculation.
            path_to_models_params (str): File system path to the directory containing pipeline 
                and model parameter configurations for standardized model integration.
        
        Returns:
            None
        """
        self.approach = 'quantile'
        self.train_ts = pd.read_excel(os.path.join(ROOT_PATH_DATA, 'Train.xlsx'))
        self.path_to_models_params = os.path.join(os.getcwd(), 'pipelines')

    @staticmethod
    def get_quantiles_vector_for_ts(time_series: np.ndarray) -> np.ndarray:
        """
        Extract quantile-based features from a time series to create a compact statistical representation.
        
        This method divides the time series into equal segments and computes multiple quantiles
        across each segment, generating a feature vector that captures the distribution characteristics
        of the data. This statistical summary enables efficient comparison and evaluation of time series
        patterns without requiring the full raw data.
        
        Args:
            time_series (np.ndarray): Input time series data as a 1D numpy array.
        
        Returns:
            np.ndarray: A 1D array of quantile values (length = 18) containing the 0.25, 0.5, and 0.75
                        quantiles computed for each of the 6 segments of the input time series.
        """
        quantiles_vector = []
        windows_num = 6
        ts_parts = np.array_split(time_series, windows_num)
        for q in [0.25, 0.5, 0.75]:
            for part in ts_parts:
                quantile = np.quantile(part, q)
                quantiles_vector.append(quantile)
        return np.array(quantiles_vector)

    @staticmethod
    def _get_horizons_to_predict(df: Union[pd.DataFrame, pd.Series]):
        """
        Determine the forecast horizon for each column by counting 'Forecast' labels.
        
        This method analyzes the input dataframe to identify how many forecast steps
        are designated for each column, which is essential for validating and structuring
        multi-series predictions. It counts occurrences of 'Forecast' markers that indicate
        the prediction range for each time series.
        
        Args:
            df (Union[pd.DataFrame, pd.Series]): Input dataframe or series containing columns
                with 'Forecast' labels marking the prediction horizon.
        
        Returns:
            dict: A dictionary mapping column names to their respective forecast counts,
                where the value represents the number of steps ahead designated for prediction
                in each column. Columns with no 'Forecast' labels are assigned a count of 0.
        """
        forecast_count = {}
        for column in df.columns:
            if type(column) == str and "Unnamed" in column:
                continue
            value_column = df[column].value_counts()
            if "Forecast" not in value_column:
                value_column = 0
            else:
                value_column = value_column['Forecast']
            forecast_count[column] = value_column

        return forecast_count

    def get_nearest_ts_quantile_name(self, ts: np.ndarray):
        """
        Find the training time series with the most similar quantile distribution to the current series.
        
        Compares quantile vectors across all training time series using cosine distance to identify
        the training series with the closest statistical distribution. This enables selection of
        relevant reference series for multi-series forecasting evaluation and model assessment.
        
        Args:
            ts (np.ndarray): Input time series array to match against training data.
        
        Returns:
            str: Column name of the training time series with minimum cosine distance to the input series.
        """
        distances = []
        time_series = self._cut_train_from_test(time_series=ts)
        cur_vector = self.get_quantiles_vector_for_ts(time_series)
        for column in range(1, self.train_ts.shape[1]):
            train_vector = self.get_quantiles_vector_for_ts(self.train_ts.iloc[:, column].values[1:])
            distances.append(distance.cosine(cur_vector, train_vector))

        # for testing on train to delete column from general sample
        for i in range(len(distances)):
            if distances[i] == 0:
                distances[i] = 1

        index_min_cosine_dist = distances.index(min(distances))
        nearest_ts_quantile_name = self.train_ts.columns[index_min_cosine_dist]
        return nearest_ts_quantile_name

    def _cut_train_from_test(self, time_series: np.ndarray):
        """
        Remove the forecast horizon from test data to align it with the training period.
        
        This method trims the test time series by removing the number of future steps
        that the model is configured to predict, ensuring the test data matches the
        historical period used for model training and evaluation.
        
        Args:
            time_series (np.ndarray): The test time series data to be trimmed.
        
        Returns:
            np.ndarray: The trimmed time series with forecast horizon elements removed.
        """
        horizont = self._get_horizons_to_predict(df=pd.DataFrame(time_series))[0]
        if horizont == 0:
            return time_series
        time_series = time_series[:-horizont]
        return time_series

    def get_ts_name_with_most_correlation(self, time_series: np.ndarray) -> Tuple[str, pd.Series]:
        """
        Identify the most correlated time series from the training dataset to support multi-series forecasting analysis.
        
        This method finds the training time series that exhibits the strongest correlation with a given input series,
        enabling better feature selection and model validation across related time series. The correlation analysis
        helps identify which historical patterns are most relevant for prediction tasks.
        
        Args:
            time_series (np.ndarray): The input time series to compare against training data.
        
        Returns:
            Tuple[str, pd.Series]: A tuple containing:
                - str: The name/column identifier of the training time series with maximum correlation
                - pd.Series: The corresponding time series values with highest correlation coefficient
        """
        horizont = self._get_horizons_to_predict(df=pd.DataFrame(time_series))
        cur_ts_len = len(time_series) - horizont[0]
        if self.train_ts.shape[0] > cur_ts_len:
            ts = self.train_ts.head(cur_ts_len)
        else:
            ts = self.train_ts
            time_series = time_series[:self.train_ts.shape[0]]
        ts['cur_ts'] = time_series[:cur_ts_len].astype(np.float)

        # calculate correlation
        corr = ts.corr()
        cor_coefs = list(corr.iloc[-1].values)[:-1]

        # for testing on train to delete column from general sample
        for i in range(len(cor_coefs)):
            if cor_coefs[i] == 1:
                cor_coefs[i] = -1

        ts_index_with_max_corr = cor_coefs.index(max(cor_coefs))
        ts_name_with_max_corr = ts.columns[ts_index_with_max_corr]
        ts_column_with_max_corr = ts.iloc[:, ts_index_with_max_corr]
        return ts_name_with_max_corr, ts_column_with_max_corr

    @staticmethod
    def _get_horizons_to_predict(df: Union[pd.DataFrame, pd.Series]) -> Dict[int, int]:
        """
        Determine the forecast horizon for each column by counting 'Forecast' labels.
        
        This method analyzes the input dataframe to identify how many forecast steps
        are required for each time series column, enabling proper evaluation of 
        multi-series predictions across varying forecast horizons.
        
        Args:
            df (Union[pd.DataFrame, pd.Series]): Input dataframe or series containing
                columns with 'Forecast' labels indicating forecast steps.
        
        Returns:
            Dict[int, int]: Dictionary mapping column names to their respective forecast
                horizon counts (number of 'Forecast' occurrences per column).
        """
        forecast_count = {}
        for column in df.columns:
            value_column = df[column].value_counts()
            if "Forecast" not in value_column:
                value_column = 0
            else:
                value_column = value_column['Forecast']
            forecast_count[column] = value_column
        return forecast_count

    def predict_train(self):
        """
        Evaluates forecasting model performance across multiple time series using weighted error metrics.
        
        This method processes each time series in the training dataset by selecting an appropriate
        reference series (based on quantile or correlation approach), training and fine-tuning a
        forecasting pipeline, generating predictions, and computing standardized evaluation metrics.
        The weighted error calculations enable fair performance comparison across series with different
        variance characteristics, supporting comprehensive model validation in multi-series scenarios.
        
        Args:
            self: The instance of the FedotWrapper class containing training data and configuration
                parameters (train_ts, approach, etc.).
        
        Returns:
            None. The method persists computed metrics (MAPE and WMSFE scores) to a JSON file
            named 'metrics_{approach}_with_tune_{iterations}.json' and generates visualizations
            for each time series prediction.
        """
        all_features = []
        all_target = []
        all_forecast = []
        df = self.train_ts.fillna(0)
        df = df.drop([0])

        metrics = {}
        metrics['mape'] = {}
        metrics['wmsfe'] = {}

        for column in df.columns:
            if 'Unnamed' in column:
                continue

            if self.approach == 'quantile':
                column_name = self.get_nearest_ts_quantile_name(ts=df[column].values)
            elif self.approach == 'correlation':
                column_name, _ = \
                    self.get_ts_name_with_most_correlation(time_series=df[column].values)
            else:
                raise NotImplementedError()

            pipeline = self._get_pipeline(column_name=column_name)

            horizon = 12

            task = Task(TaskTypesEnum.ts_forecasting,
                        TsForecastingParams(forecast_length=horizon))

            time_series = df[column].values

            train_input = InputData(idx=np.arange(len(time_series)),
                                    features=time_series,
                                    target=time_series,
                                    task=task,
                                    data_type=DataTypesEnum.ts)

            train_data, test_data = train_test_data_setup(train_input)

            pipeline.fit(input_data=train_data)
            iter_num = 10
            pipeline.fine_tune_all_nodes(
                loss_function=MAE.metric,
                input_data=train_data,
                timeout=1,
                iterations=iter_num)

            forecast = np.ravel(pipeline.predict(test_data).predict)

            target = np.ravel(test_data.target)

            self._visualize_preds(time_series=df[column].values, forecast=forecast,
                                  horizon=horizon, test_number=-1, column=column)
            all_features.append(test_data.features)
            all_target.append(target)
            all_forecast.append(forecast)
            mape_score = mape(target, forecast)
            metrics['mape'][column] = mape_score
            metrics['wmsfe'][column] = wmsfe(target.reshape(-1, 1),
                                             forecast.reshape(-1, 1),
                                             test_data.features.reshape(-1, 1))

        metrics['wmsfe']['total'] = wmsfe(np.array(all_target).transpose(),
                                          np.array(all_forecast).transpose(),
                                          np.array(all_features).transpose())
        with open(f'metrics_{self.approach}_with_tune_{iter_num}.json', 'w') as fp:
            json.dump(metrics, fp)

    def predict(self, root_data_path: str):
        """
        Generates predictions for all time series files in a directory using parallel processing.
        
        This method evaluates multiple time series datasets by applying the trained forecasting model
        to each file in the specified directory concurrently. Parallel execution with 4 jobs enables
        efficient batch prediction across large collections of time series data, which is essential
        for comprehensive model validation and performance assessment across diverse forecasting scenarios.
        
        Args:
            root_data_path: The path to the root directory containing time series files to be predicted.
        
        Returns:
            None
        """
        pool = Parallel(n_jobs=4)
        pool([delayed(self.eval_file)(root_data_path, file)
              for file in os.listdir(root_data_path)])

    def eval_file(self, root_data_path, file):
        """
        Processes a test data file to generate time series forecasts across multiple temporal granularities.
        
        This method reads an Excel file containing test data, extracts both 'Monthly' and 'Quarterly' 
        sheets, identifies the presence of exogenous variables, and applies appropriate forecasting 
        strategies accordingly. Forecasts are generated for each sheet, results are persisted, and 
        the source file is removed upon completion.
        
        The method enables systematic evaluation of forecast models by handling multi-sheet datasets 
        and automatically selecting between univariate and multivariate forecasting approaches based 
        on data characteristics.
        
        Args:
            root_data_path (str): The root directory path where the data file is located.
            file (str): The name of the Excel file to be evaluated. Only files containing 'Test' 
                        in their name are processed.
        
        Returns:
            None. The method processes the file in-place, persists results via _save_result, 
            and removes the original file from disk.
        """
        print(file)
        file_path = os.path.join(root_data_path, file)
        sheet_list = ['Monthly', 'Quarterly']
        df_list = []
        if 'Test' not in file:
            return
        for sheet in sheet_list:
            try:
                df_orig = pd.read_excel(file_path, sheet_name=sheet, index_col=[0])
                df = deepcopy(df_orig).fillna(0)
                exog_series = self.is_exogenous_df(df)
                if exog_series.empty:
                    res_df = self.make_meta_forecast(df, file)
                else:
                    res_df = self.make_exog_forecast(df, file, exog_series)
                res_df[df_orig.isna()] = np.nan
                df_list.append((res_df, sheet))

            except ValueError as e:
                print(f'Current excel file does not have data per {sheet}')
                continue
        print(file)
        self._save_result(test_number=self._get_test_number(file_name=file), df_list=df_list)
        os.remove(file_path)
        print(f'File {file} finished and deleted')

    def make_meta_forecast(self, df, file):
        """
        Generates ensemble-based forecasts for time series data by leveraging pre-trained pipelines 
        adapted to individual series characteristics.
        
        This method evaluates each column in the input dataframe to identify similar reference time series,
        retrieves a corresponding pre-trained pipeline, and applies fine-tuning to optimize predictions for
        the specific forecast horizon. By matching each series to the most relevant pipeline through quantile
        or correlation-based similarity, the method enables accurate multi-series forecasting while reducing
        computational overhead. Predictions are then combined with original data to produce complete forecasts.
        
        Args:
            df: A dataframe containing time series data where each column represents a separate
                time series to forecast.
            file: The file identifier or path used to extract test number information for
                visualization and tracking purposes.
        
        Returns:
            A dataframe with the same structure as the input dataframe, where each column contains
            the original time series values extended with forecasted values for the specified horizon.
        """
        result_df = deepcopy(df)
        for column in df.columns:
            if 'Unnamed' in column:
                continue

            test_number = self._get_test_number(file_name=file)

            if self.approach == 'quantile':
                column_name = self.get_nearest_ts_quantile_name(ts=df[column].values)
            elif self.approach == 'correlation':
                column_name, _ = \
                    self.get_ts_name_with_most_correlation(time_series=df[column].values)

            pipeline = self._get_pipeline(column_name=column_name)

            horizon = self._get_horizons_to_predict(pd.DataFrame(df[column].values))[0]

            # relative time series
            if horizon == 0:
                result_df[column] = df[column].values
                continue

            task = Task(TaskTypesEnum.ts_forecasting,
                        TsForecastingParams(forecast_length=horizon))

            time_series = df[column].values

            train_ts = time_series[:-horizon]

            train_data = InputData(idx=np.arange(len(train_ts)),
                                   features=train_ts,
                                   target=train_ts,
                                   task=task,
                                   data_type=DataTypesEnum.ts)

            test_data = InputData(idx=np.arange(len(train_ts)),
                                  features=train_ts,
                                  target=None,
                                  task=task,
                                  data_type=DataTypesEnum.ts)

            pipeline.fit(input_data=train_data)
            iter_num = 10
            pipeline.fine_tune_all_nodes(
                loss_function=MAE.metric,
                input_data=train_data,  # TODO: check if there will be overfitting
                iterations=iter_num)

            forecast = np.ravel(pipeline.predict(test_data).predict)

            result = self._complete_column_with_preds(df[column], forecast)
            result_df[column] = result

            self._visualize_preds(time_series=df[column].values, forecast=forecast,
                                  horizon=horizon, test_number=test_number, column=column)
        return result_df

    def make_exog_forecast(self, df, file, df_exog):
        """
        Generates forecasts for time series data by leveraging exogenous variables as additional predictive features.
        
        This method processes each column in the input dataframe and constructs a multimodal forecasting pipeline
        that combines the primary time series with carefully selected exogenous variables to improve prediction accuracy.
        By integrating external time series data, the method enhances the model's ability to capture complex temporal
        patterns and dependencies that influence forecast outcomes. The most relevant exogenous variable is identified
        through either quantile matching or correlation-based selection to ensure optimal feature utilization.
        
        Args:
            df: DataFrame containing the time series data to forecast, with columns representing
                individual time series.
            file: File identifier or name used to extract test number information for tracking
                and visualization purposes.
            df_exog: DataFrame containing exogenous variables that will be used as additional
                features in the forecasting pipeline.
        
        Returns:
            DataFrame with the same structure as the input dataframe, where each column contains
            the original time series values followed by forecasted values for the specified horizon.
        """

        result_df = deepcopy(df)
        for column in df.columns:
            if 'Unnamed' in column:
                continue

            test_number = self._get_test_number(file_name=file)

            if self.approach == 'quantile':
                column_name = self.get_nearest_ts_quantile_name(ts=df[column].values)
            elif self.approach == 'correlation':
                column_name, _ = \
                    self.get_ts_name_with_most_correlation(time_series=df[column].values)

            horizon = self._get_horizons_to_predict(pd.DataFrame(df[column].values))[0]

            # relative time series
            if horizon == 0:
                result_df[column] = df[column].values
                continue

            task = Task(TaskTypesEnum.ts_forecasting,
                        TsForecastingParams(forecast_length=horizon))

            time_series = df[column].values

            train_ts = time_series[:-horizon]

            train_data = InputData(idx=np.arange(len(train_ts)),
                                   features=train_ts,
                                   target=train_ts,
                                   task=task,
                                   data_type=DataTypesEnum.ts)

            test_data = InputData(idx=np.arange(len(train_ts)),
                                  features=train_ts,
                                  target=None,
                                  task=task,
                                  data_type=DataTypesEnum.ts)

            train_dataset = MultiModalData({'data_source_ts/1': train_data,
                                            **{f'exog_ts':

                                                   train_test_data_setup(InputData(
                                                       idx=np.arange(len(df_exog.iloc[:, m])),
                                                       features=df_exog.iloc[:, m].values,
                                                       target=df[column].replace('Forecast', 0),
                                                       task=task, data_type=DataTypesEnum.ts))[0]

                                               for m in
                                               range(len(df_exog.columns))}})
            test_dataset = MultiModalData({
                'data_source_ts/1': test_data,
                **{f'exog_ts':

                       train_test_data_setup(InputData(idx=np.arange(len(df_exog.iloc[:, m])),
                                                       features=df_exog.iloc[:, m].values,
                                                       target=df[column].replace('Forecast', 0),
                                                       task=task, data_type=DataTypesEnum.ts))[1]

                   for m in
                   range(len(df_exog.columns))}})

            pipeline = self.return_exog_pipeline(df_exog, task)

            # df.fillna(0)
            # pipeline.show()
            pipeline.fit_from_scratch(train_dataset)

            # Predict
            forecast = np.ravel(pipeline.predict(test_dataset).predict)
            result = self._complete_column_with_preds(df[column], forecast)
            result_df[column] = result.values

            self._visualize_preds(time_series=df[column].values, forecast=forecast,
                                  horizon=horizon, test_number=test_number, column=column)

        return result_df

    def _complete_column_with_preds(self, start_data: pd.Series, forecast: np.ndarray):
        """
        Replace the most recent values in the input series with forecasted values to maintain temporal continuity for subsequent prediction steps.
        
        This method updates the tail of the historical data with predictions, enabling iterative forecasting where each prediction step uses the previous forecast as part of its input context. This approach is essential for multi-step ahead forecasting where future predictions depend on previously generated forecast values.
        
        Args:
            start_data (pd.Series): Historical time series data whose recent values will be replaced with predictions.
            forecast (np.ndarray): Array of predicted values to append to the series.
        
        Returns:
            pd.Series: The updated series with the most recent values replaced by the forecast values.
        """
        horizon = self._get_horizons_to_predict(pd.DataFrame(start_data.values))[0]
        start_data.values[-horizon:] = forecast
        return start_data

    @staticmethod
    def _get_test_number(file_name: str) -> int:
        """
        Extract the test dataset identifier from the input file name.
        
        This method parses the test file naming convention to retrieve the unique test number,
        which is essential for organizing and tracking multiple forecasting evaluation datasets
        during the model validation process.
        
        Args:
            file_name (str): The name of the test input file following the naming pattern 'Test_input_<number>.xlsx'
        
        Returns:
            int: The numeric identifier of the test dataset extracted from the file name
        """
        number = file_name.split('.xlsx')[0].split('Test_input_')[1]
        # number = file_name.split('.xlsx')[0].split('Test_example')[1]  # for local testing
        return int(number)

    def _get_pipeline(self, column_name: str) -> Pipeline:
        """
        Retrieve the serialized forecasting pipeline model associated with a specific time series column.
        
        This method locates and deserializes the pre-trained pipeline configuration that was previously
        optimized for predicting the given time series, enabling model reuse for inference on new data.
        
        Args:
            column_name (str): The name of the time series column for which to retrieve the corresponding
                               trained pipeline model.
        
        Returns:
            Pipeline: The deserialized pipeline object configured for forecasting the specified time series,
                      or None if no matching model is found.
        """
        pipeline = None
        for file in os.listdir(self.path_to_models_params):
            column_name = column_name.replace('/', '')[:-1]
            if column_name in file:
                model_dir = os.path.join(self.path_to_models_params, file)
                for model_file in os.listdir(model_dir):
                    if model_file.endswith('.json'):
                        pipeline = Pipeline.from_serialized(source=os.path.join(model_dir, model_file))
        return pipeline

    def _save_result(self, test_number: int, df_list: list):
        """
        Exports time series predictions to an Excel file organized by sheets for model evaluation and result archival.
        
        This method persists forecasting results in a structured format, enabling systematic storage and review of model predictions across multiple time series datasets. Results are organized hierarchically by approach and test type (training vs. test), facilitating easy access and comparison of forecasting outcomes.
        
        Args:
            test_number (int): Identifier for the test run. Use -1 for training results, positive integers for test results.
            df_list (list): List of tuples where each tuple contains (DataFrame, sheet_name) pairs to be written to separate Excel sheets.
        
        Returns:
            None. Creates an Excel file at the constructed path and prints the save location.
        """
        result_file_name = f'Test_output_{test_number}.xlsx'

        result_path = os.path.join(ROOT_PATH_DATA, 'results', self.approach)
        if test_number == -1:
            result_path = os.path.join(result_path, 'train')
        else:
            result_path = os.path.join(result_path, 'test')
        if not exists(result_path):
            os.makedirs(result_path)

        path_to_file = os.path.join(result_path, result_file_name)

        print(f'Results were saved to: {path_to_file}')
        with pd.ExcelWriter(path_to_file) as writer:
            for df in df_list:
                df[0].to_excel(writer, sheet_name=df[1])

    def _visualize_preds(self, time_series: np.ndarray, forecast: np.ndarray, horizon: int,
                         test_number: int, column: str):
        """
        Visualizes time series predictions and saves the plot to disk.
        
        This method creates a visualization comparing historical time series data with 
        forecasted values to assess prediction accuracy. It plots the historical portion 
        of the time series and overlays the forecast starting from the last historical 
        point, enabling visual evaluation of model performance. The resulting plot is 
        saved to a directory structure organized by approach type and test/train 
        designation, facilitating systematic storage and review of forecast results 
        across multiple test cases.
        
        Args:
            time_series: A numpy array containing the complete time series data 
                including both historical and forecast periods.
            forecast: A numpy array containing the predicted values for the forecast 
                horizon.
            horizon: An integer specifying the number of time steps ahead that were 
                forecasted.
            test_number: An integer identifier for the test case. Use -1 to indicate 
                training data, otherwise use the test case number.
            column: A string representing the name of the column or feature being 
                visualized.
        
        Returns:
            None. The method saves the visualization as a PNG file to the appropriate 
            directory and clears the plot buffer.
        """
        plt.plot(time_series[:-horizon])
        plt.plot(np.arange(len(time_series) - horizon-1, len(time_series)), [time_series[:-horizon][-1]]+list(forecast))
        plt.grid()
        plt.title(f"{test_number}_{column.replace('/', '')}")
        path_to_save = os.path.join(os.getcwd(), 'visualizations', f'{self.approach}')
        if test_number == -1:
            path_to_save = os.path.join(path_to_save, 'train')
        else:
            path_to_save = os.path.join(path_to_save, 'test')
        if not exists(path_to_save):
            os.makedirs(path_to_save)
        plt.savefig(os.path.join(path_to_save, f"{test_number}_{column.replace('/', '')}.png"))
        plt.clf()

    def return_exog_pipeline(self, df_exog, task):
        """
        Constructs and returns an exogenous variable processing pipeline for time series forecasting.
        
        This method builds a multi-branch pipeline for handling exogenous time series variables by creating
        individual processing nodes for each exogenous column, applying lagging transformations to capture
        temporal dependencies, and combining all branches through ridge regression to integrate exogenous
        information into the forecasting model.
        
        Args:
            df_exog: DataFrame containing exogenous variables with multiple columns, where each column
                is processed as a separate pipeline branch to preserve independent feature information.
            task: The task specification or configuration for the pipeline context.
        
        Returns:
            Pipeline: A configured Pipeline object that processes exogenous variables through individual
                nodes for each column, applies lagging transformations to encode temporal patterns, and
                merges all branches using ridge regression to produce integrated exogenous features for
                time series prediction.
        """
        pipeline = PipelineBuilder()
        m_i = 0
        for i in range(len(df_exog.columns)):
            pipeline = pipeline.add_node(f'exog_ts', branch_idx=i)
            m_i = i
        pipeline = pipeline.add_node(f'data_source_ts/1', branch_idx=m_i + 1).add_node('lagged', branch_idx=m_i + 1)
        pipeline = pipeline.join_branches('ridge').to_pipeline()
        return pipeline

    def is_exogenous_df(self, df: pd.DataFrame):
        """
        Extracts exogenous variables from the provided DataFrame to support multi-series forecasting evaluation.
        
        This method isolates external features that influence time series predictions but are not part of the target variable, enabling proper metric calculation across multiple forecast scenarios.
        
        Args:
            df: A pandas DataFrame containing both endogenous and exogenous variables.
        
        Returns:
            pd.DataFrame: A DataFrame containing only the exogenous variables extracted from the input.
        """
        return self.return_exogenous_df(df)

    def return_exogenous_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extracts exogenous variables from a DataFrame for time series forecasting evaluation.
        
        This method isolates columns representing exogenous variables (those with a prediction 
        horizon of 0) from the input DataFrame. These variables are essential for accurate 
        forecast assessment as they represent external factors that influence predictions but 
        are known at forecast time. Unnamed columns are excluded to ensure clean data for 
        metric computation.
        
        Args:
            df: A DataFrame containing both endogenous and exogenous variables,
                where columns represent different variables and rows represent
                observations.
        
        Returns:
            A DataFrame containing only the exogenous variables (columns with
            horizon value of 0) from the input DataFrame, excluding any unnamed
            columns.
        """
        f_c = self._get_horizons_to_predict(df)
        df_res = pd.DataFrame()

        for k, v in f_c.items():
            if type(k) == str and 'Unnamed' in k:
                continue
            if v == 0:
                df_res = pd.concat([df_res, pd.DataFrame({k: df[k]})], axis=1)
        return df_res


if __name__ == '__main__':
    wrap = FedotWrapper()
    root_data_path = os.path.join(ROOT_PATH_DATA)
    wrap.predict(root_data_path=root_data_path)
