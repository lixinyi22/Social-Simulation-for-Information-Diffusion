# -*- coding: UTF-8 -*-

import os
import gc
import torch
import torch.nn as nn
import logging
import numpy as np
from time import time
from tqdm import tqdm
from torch.utils.data import DataLoader
from typing import Dict, List

from utils import utils
from BaseModel import BaseModel
from helper.BaseRunner import BaseRunner


class SeedRunner(BaseRunner):

	@staticmethod
	def evaluate_method(predictions: torch.Tensor, target_items: list, metrics: list) -> Dict[str, float]:
		"""
		:param predictions: (batch_size, n_candidates) shape, prediction scores for all candidates
		:param target_items: (batch_size) shape, multiple target items for each sample
		:return: a result dict, the keys are metric@topk
		"""
		evaluations = dict()
		batch_size = len(predictions)
		
		# 向量化寻找prediction中值为1的item作为被预测的item
		# 创建布尔掩码，标记所有值为1的位置		
		acc_matrix = []
		recall_matrix = []
		precision_matrix = []
		prediction_result = []
		f1_matrix = []
		# 批量处理每个样本
		for i in range(batch_size):
			# 获取当前样本的target items
			current_targets = target_items[i].cpu().data.numpy()
			valid_targets = set([int(target) for target in current_targets[current_targets > 0]])
			if len(valid_targets) == 0:
				acc_matrix.append(np.nan)
				precision_matrix.append(np.nan)
				recall_matrix.append(np.nan)
				prediction_result.append(None)
				f1_matrix.append(np.nan)
				continue
			
			# 获取预测结果：寻找prediction中值为1的item
			predicted_items = set(int(item) for item in predictions[i])
			prediction_result.append(predicted_items)

			TP = len(predicted_items & valid_targets)
			TN = 100 - len(valid_targets) - len(predicted_items) + TP
			
			for metric in metrics:
				if metric == 'ACC':
					acc_matrix.append((TP + TN) / 100)
		
				if metric == 'PRECISION':
					if len(predicted_items) > 0:
						precision_matrix.append(TP / len(predicted_items))
					else:
						precision_matrix.append(0.0)

				if metric == 'RECALL':
					recall_matrix.append(TP / len(valid_targets))
     
				if metric == 'F1':
					if precision_matrix[-1] + recall_matrix[-1] > 0:
						f1_matrix.append(2 * precision_matrix[-1] * recall_matrix[-1] / (precision_matrix[-1] + recall_matrix[-1]))
					else:
						f1_matrix.append(0.0)

		for metric in metrics:
			if metric == 'ACC':
				evaluations[metric] = np.nanmean(np.array(acc_matrix))
			elif metric == 'PRECISION':
				evaluations[metric] = np.nanmean(np.array(precision_matrix))
			elif metric == 'RECALL':
				evaluations[metric] = np.nanmean(np.array(recall_matrix))
			elif metric == 'F1':
				evaluations[metric] = np.nanmean(np.array(f1_matrix))
			else:
				raise ValueError('Undefined evaluation metric: {}.'.format(metric))
		
		return evaluations, prediction_result

	def __init__(self, args):
		self.train_models = args.train
		self.epoch = args.epoch
		self.check_epoch = args.check_epoch
		self.test_epoch = args.test_epoch
		self.early_stop = args.early_stop
		self.learning_rate = args.lr
		self.batch_size = args.batch_size
		self.eval_batch_size = args.eval_batch_size
		self.l2 = args.l2
		self.optimizer_name = args.optimizer
		self.num_workers = args.num_workers
		self.pin_memory = args.pin_memory
		self.topk = [int(x) for x in args.topk.split(',')]
		self.metrics = [m.strip().upper() for m in args.metric.split(',')]
		self.main_metric = '{}@{}'.format(self.metrics[0], self.topk[0]) if not len(args.main_metric) else args.main_metric # early stop based on main_metric
		self.main_topk = int(self.main_metric.split("@")[1])
		self.time = None  # will store [start_time, last_step_time]

		self.log_path = os.path.dirname(args.log_file) # path to save predictions
		self.save_appendix = args.log_file.split("/")[-1].split(".")[0] # appendix for prediction saving

	def _check_time(self, start=False):
		if self.time is None or start:
			self.time = [time()] * 2
			return self.time[0]
		tmp_time = self.time[1]
		self.time[1] = time()
		return self.time[1] - tmp_time

	def eval_termination(self, criterion: List[float]) -> bool:
		if len(criterion) > self.early_stop and utils.non_increasing(criterion[-self.early_stop:]):
			return True
		elif len(criterion) - criterion.index(max(criterion)) > self.early_stop:
			return True
		return False

	def evaluate(self, dataset: BaseModel.Dataset, topks: list, metrics: list) -> Dict[str, float]:
		"""
		Evaluate the results for an input dataset.
		:return: result dict (key: metric@k)
		"""
		predictions, target_items, prediction_reasons = self.predict(dataset)
		return self.evaluate_method(predictions, target_items, metrics), target_items, prediction_reasons

	def predict(self, dataset: BaseModel.Dataset, save_prediction: bool = False) -> np.ndarray:
		"""
		The returned prediction is a 2D-array, each row corresponds to all the candidates,
		and the ground-truth item poses the first.
		Example: ground-truth items: [1, 2], 2 negative items for each instance: [[3,4], [5,6]]
				 predictions like: [[1,3,4], [2,5,6]]
		"""
		dataset.model.eval()
		predictions = list()
		target_items = list()
		prediction_reasons = list()
		dl = DataLoader(dataset, batch_size=self.eval_batch_size, shuffle=False, num_workers=self.num_workers,
						collate_fn=dataset.collate_batch, pin_memory=self.pin_memory)
		for batch in tqdm(dl, leave=False, ncols=100, mininterval=1, desc='Predict'):
			if hasattr(dataset.model,'inference'):
				result = dataset.model.inference(utils.batch_to_gpu(batch, dataset.model.device))
				prediction = result['prediction']
			else:
				#result = dataset.model(utils.batch_to_gpu(batch, dataset.model.device))
				result = dataset.model(batch)
				prediction = result['prediction']
				prediction_reason = result.get('prediction_reason', [])
				target_item = batch['target_item']
			#predictions.extend(prediction.cpu().data.numpy())
			#target_items.extend(target_item.cpu().data.numpy())
			predictions.extend(prediction)
			target_items.extend(target_item)
			prediction_reasons.extend(prediction_reason)
		#predictions = np.array(predictions, dtype=np.float32)  # 确保是浮点数类型
		#target_items = np.array(target_items)
		
		return predictions, target_items, prediction_reasons

	def print_res(self, dataset: BaseModel.Dataset) -> str:
		"""
		Construct the final result string before/after training
		:return: test result string
		"""
		result, target_items, prediction_reasons = self.evaluate(dataset, self.topk, self.metrics)
		result_dict = result[0]
		predictions = result[1]
		res_str = '(' + utils.format_metric(result_dict) + ')'
		#res_str2 = '(' + utils.format_metric(result_dict2) + ')'
		return res_str, predictions, target_items, prediction_reasons
