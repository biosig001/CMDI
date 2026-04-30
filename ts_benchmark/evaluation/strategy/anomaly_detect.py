# -*- coding: utf-8 -*-
import base64
import pickle
import time
import traceback
from typing import List, Any

import numpy as np
import pandas as pd

from ts_benchmark.data.data_pool import DataPool
from ts_benchmark.evaluation.evaluator import Evaluator
from ts_benchmark.evaluation.metrics import classification_metrics_label
from ts_benchmark.evaluation.metrics import classification_metrics_score
from ts_benchmark.evaluation.strategy.constants import FieldNames
from ts_benchmark.evaluation.strategy.strategy import Strategy
from ts_benchmark.models import ModelFactory
from ts_benchmark.utils.data_processing import split_before
from ts_benchmark.utils.random_utils import fix_random_seed
from ts_benchmark.common.constant import RESOURCE_PATH




class AnomalyDetect(Strategy):
    """
    异常检测类，用于在时间序列数据上执行异常检测。
    """
    REQUIRED_CONFIGS = ["seed", "using_pretrain"]
    def __init__(self, strategy_config: dict, evaluator: Evaluator):
        """
        初始化子类实例。

        :param strategy_config: 模型评估配置。
        """
        super().__init__(strategy_config, evaluator)
        self.model = None
        self.data_lens = None
        self.model_save_path = RESOURCE_PATH + '/model'#strategy_config.get("model_save_path", "saved_models")
        self.eva_type = 'label'
        fix_random_seed(self.strategy_config["seed"])

    def execute(self, series_name: str, model_factory: ModelFactory) -> Any:
        """
        执行异常检测策略。

        :param series_name: 要执行异常检测的序列名称。
        :param model_factory: 模型对象的构造/工厂函数。
        :return: 评估结果。
        """
        #fix_random_seed(self.strategy_config["seed"])
        model_name = self.model_save_path + '/' +series_name +'_'+ model_factory.model_name  + '_' + str(self.strategy_config["seed"])#+ '_' + self.strategy_config["strategy_name"]
        using_pretrain =  self.strategy_config["using_pretrain"]

        model = model_factory()
        self.model = model
        if hasattr(self.model, 'set_pretrain'):
            self.model.set_pretrain(using_pretrain, model_name)
      #  try:
        train_data, train_label, test_data, test_label = self.split_data(series_name)
        
        # 只有在没有加载模型的情况下才进行训练
   #     if not hasattr(self, '_model_loaded') or not self._model_loaded:
        start_fit_time = time.time()
        if hasattr(self.model, "detect_fit"):
            self.model.detect_fit(train_data, train_label)
        else:
            self.model.fit(train_data, train_label)
        end_fit_time = time.time()


            

        single_series_results = self._evaluate_test_data( test_data, test_label, series_name, start_fit_time, end_fit_time)
      
        return single_series_results #[combine]



    def _evaluate_test_data(self,  test_data: pd.DataFrame, test_label: pd.DataFrame, 
                        series_name: str, start_fit_time: float, end_fit_time: float) -> List[Any]:
        """
        评估测试数据并返回结果。

        :param test_data: 测试数据
        :param test_label: 测试标签
        :param series_name: 序列名称
        :param start_fit_time: 开始拟合时间
        :param end_fit_time: 结束拟合时间
        :return: 评估结果列表
        """

        predict_labels, another = self.detect(test_data)
    #    print(len(predict_labels), predict_labels,)

        if not isinstance(predict_labels, dict):
            predict_labels = {"None": predict_labels}

        actual_label = test_label.to_numpy().flatten()
        end_inference_time = time.time()


        
        single_series_results_list = []
        for ratio, predict_label in predict_labels.items():
            remaining_length = len(actual_label) - len(predict_label)
      #      print(remaining_length)
            # Pad the predict_label array with zeros at the end
            if remaining_length > 0:
                predict_label = np.pad(
                    predict_label,
                    (0, remaining_length),
                    mode="constant",
                    constant_values=0,
                )
                another = np.pad(
                    another,
                    (0, remaining_length),
                    mode="constant",
                    constant_values=0,
                )

            single_series_results, log_info = self.evaluator.evaluate_with_log(
                actual=actual_label.astype(float),
                predicted=predict_label.astype(float)
            )

            inference_data = [predict_label, another]
            actual_data_pickle = pickle.dumps(test_label)
            actual_data_pickle = base64.b64encode(actual_data_pickle).decode("utf-8")

            inference_data_pickle = pickle.dumps(inference_data)
            inference_data_pickle = base64.b64encode(inference_data_pickle).decode(
                "utf-8"
            )
            single_series_results += [
                series_name,
                end_fit_time - start_fit_time,
                end_inference_time - end_fit_time,
                ratio,
                '',
                '',
                log_info,
            ]
            single_series_results_list.append(single_series_results)
      #  print(single_series_results_list)
        return single_series_results_list

    def split_data(self, data: str):
        raise NotImplementedError

    def detect(self, test_data: pd.DataFrame):
        raise NotImplementedError

    @staticmethod
    def accepted_metrics():
        raise NotImplementedError

    @property
    def field_names(self) -> List[str]:
        return self.evaluator.metric_names + [
            FieldNames.FILE_NAME,
            FieldNames.FIT_TIME,
            FieldNames.INFERENCE_TIME,
            FieldNames.ANOMALY_RATIO,
            FieldNames.ACTUAL_DATA,
            FieldNames.INFERENCE_DATA,
            FieldNames.LOG_INFO,
        ]


class FixedDetectScore(AnomalyDetect):
    REQUIRED_FIELDS = ["train_test_split"]

    def split_data(self, series_name):
        data = DataPool().get_pool().get_series(series_name)
        self.data_lens = len(data)
        train_length = int(self.strategy_config["train_test_split"] * self.data_lens)
        train, test = split_before(data, train_length)
        train_data, train_label = (
            train.loc[:, train.columns != "label"],
            train.loc[:, ["label"]],
        )

        test_data, test_label = (
            test.loc[:, train.columns != "label"],
            test.loc[:, ["label"]],
        )
        return train_data, train_label, test_data, test_label

    def detect(self, test_data):
        return self.model.detect_score(test_data)

    @staticmethod
    def accepted_metrics():
        return classification_metrics_score.__all__


class FixedDetectLabel(AnomalyDetect):
    REQUIRED_FIELDS = ["train_test_split"]

    def split_data(self, series_name: str):
        data = DataPool().get_pool().get_series(series_name)
        self.data_lens = len(data)
        train_length = int(self.strategy_config["train_test_split"] * self.data_lens)
        train, test = split_before(data, train_length)
        train_data, train_label = (
            train.loc[:, train.columns != "label"],
            train.loc[:, ["label"]],
        )
        test_data, test_label = (
            test.loc[:, train.columns != "label"],
            test.loc[:, ["label"]],
        )
        return train_data, train_label, test_data, test_label

    def detect(self, test_data):
        return self.model.detect_label(test_data)

    @staticmethod
    def accepted_metrics():
        return classification_metrics_label.__all__


class UnFixedDetectScore(AnomalyDetect):
    def split_data(self, series_name: str):
        data = DataPool().get_pool().get_series(series_name)
        data = data.reset_index(drop=True)
        train_length = int(
            DataPool().get_pool().get_series_meta_info(series_name)["train_lens"].item()
        )
        train, test = split_before(data, train_length)
        train_data, train_label = (
            train.loc[:, train.columns != "label"],
            train.loc[:, ["label"]],
        )
        normal_mask = (train_label["label"] == 0)

        train_data = train_data[normal_mask.values].copy()
        train_label = train_label[normal_mask.values].copy()
        test_data, test_label = (
            test.loc[:, train.columns != "label"],
            test.loc[:, ["label"]],
        )
        return train_data, train_label, test_data, test_label

    def detect(self, test_data):
        return self.model.detect_score(test_data)

    @staticmethod
    def accepted_metrics():
        return classification_metrics_score.__all__


class UnFixedDetectLabel(AnomalyDetect):
    def split_data(self, series_name):
        data = DataPool().get_pool().get_series(series_name)
        data = data.reset_index(drop=True)
        train_length = int(
            DataPool().get_pool().get_series_meta_info(series_name)["train_lens"].item()
        )
        train, test = split_before(data, train_length)
        train_data, train_label = (
            train.loc[:, train.columns != "label"],
            train.loc[:, ["label"]],
        )
        test_data, test_label = (
            test.loc[:, train.columns != "label"],
            test.loc[:, ["label"]],
        )
        return train_data, train_label, test_data, test_label

    def detect(self, test_data):
        return self.model.detect_label(test_data)


    @staticmethod
    def accepted_metrics():
        return classification_metrics_label.__all__


class AllDetectScore(AnomalyDetect):
    def split_data(self, series_name):
        data = DataPool().get_pool().get_series(series_name)
        train = data
        test = data
        train_data, train_label = train.loc[:, train.columns != "label"], None
        test_data, test_label = (
            test.loc[:, train.columns != "label"],
            test.loc[:, ["label"]],
        )
        return train_data, None, test_data, test_label

    def detect(self, test_data):
        return self.model.detect_score(test_data)

    @staticmethod
    def accepted_metrics():
        return classification_metrics_score.__all__


class AllDetectLabel(AnomalyDetect):
    def split_data(self, series_name):
        data = DataPool().get_pool().get_series(series_name)
        train = data
        test = data
        train_data, train_label = train.loc[:, train.columns != "label"], None
        test_data, test_label = (
            test.loc[:, train.columns != "label"],
            test.loc[:, ["label"]],
        )
        return train_data, None, test_data, test_label

    def detect(self, test_data):
        return self.model.detect_label(test_data)

    @staticmethod
    def accepted_metrics():
        return classification_metrics_label.__all__
