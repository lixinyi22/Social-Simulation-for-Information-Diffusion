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


class BaseRunner(object):
	@staticmethod
	def parse_runner_args(parser):
		parser.add_argument('--epoch', type=int, default=200,
							help='Number of epochs.')
		parser.add_argument('--check_epoch', type=int, default=1,
							help='Check some tensors every check_epoch.')
		parser.add_argument('--test_epoch', type=int, default=-1,
							help='Print test results every test_epoch (-1 means no print).')
		parser.add_argument('--early_stop', type=int, default=10,
							help='The number of epochs when dev results drop continuously.')
		parser.add_argument('--lr', type=float, default=1e-3,
							help='Learning rate.')
		parser.add_argument('--l2', type=float, default=0,
							help='Weight decay in optimizer.')
		parser.add_argument('--batch_size', type=int, default=256,
							help='Batch size during training.')
		parser.add_argument('--eval_batch_size', type=int, default=256,
							help='Batch size during testing.')
		parser.add_argument('--optimizer', type=str, default='Adam',
							help='optimizer: SGD, Adam, Adagrad, Adadelta')
		parser.add_argument('--num_workers', type=int, default=0,
							help='Number of processors when prepare batches in DataLoader')
		parser.add_argument('--pin_memory', type=int, default=0,
							help='pin_memory in DataLoader')
		parser.add_argument('--topk', type=str, default='5,10,20,50',
							help='The number of items recommended to each user.')
		parser.add_argument('--metric', type=str, default='ACC',
							help='metrics: NDCG, HR')
		parser.add_argument('--main_metric', type=str, default='',
							help='Main metric to determine the best model.')
		return parser

	@staticmethod
	def evaluate_method(predictions: np.ndarray, target_items: list, topk: list, metrics: list) -> Dict[str, float]:
		"""
		:param predictions: (batch_size, n_candidates) shape, prediction scores for all candidates
		:param target_items: (batch_size) shape, multiple target items for each sample
		:param topk: top-K value list
		:param metrics: metric string list
		:return: a result dict, the keys are metric@topk
		"""
		evaluations = dict()
		batch_size = predictions.shape[0]
		n_candidates = predictions.shape[1]
		
		# 向量化计算排序和排名
		sort_idx = (-predictions).argsort(axis=1)  # [batch_size, n_candidates]
		
		# 创建排名矩阵 [batch_size, n_candidates]
		rank_matrix = np.zeros_like(sort_idx, dtype=np.int32)
		for i in range(batch_size):
			rank_matrix[i, sort_idx[i]] = np.arange(1, n_candidates + 1)

		# 初始化结果矩阵
		k_len = len(topk)
		hr_matrix = np.zeros((batch_size, k_len), dtype=bool)
		ndcg_matrix = np.zeros((batch_size, k_len), dtype=np.float32)
		map_matrix = np.zeros((batch_size, k_len), dtype=np.float32)
		recall_matrix = np.zeros((batch_size, k_len), dtype=np.float32)
		# 批量处理每个样本
		for i in range(batch_size):
			# 获取当前样本的target items
			current_targets = target_items[i]
			valid_targets = current_targets[current_targets > 0]
			
			if len(valid_targets) == 0:
				continue
			
			# 获取target items的排名
			valid_idx = [int(target - 1) for target in valid_targets]
			target_ranks = rank_matrix[i, valid_idx]  # 向量化操作
			
			# 计算HR矩阵
			for k in topk:
				k_idx = topk.index(k)
				for metric in metrics:
					if metric == 'HR':
						hr_matrix[i, k_idx] = np.any(target_ranks <= k)
			
					if metric == 'NDCG':
						dcg = np.sum(1.0 / np.log2(target_ranks[target_ranks <= k] + 1))
						# 正确的IDCG计算：理想情况下所有相关物品都在最优位置
						idcg = np.sum(1.0 / np.log2(np.arange(2, min(len(valid_targets), k) + 2)))
						ndcg_matrix[i, k_idx] = dcg / idcg if idcg > 0 else 0.0

					if metric == 'MAP':
						relevant_ranks = target_ranks[target_ranks <= k]
						if len(relevant_ranks) > 0:
							# 对相关排名排序
							sorted_ranks = np.sort(relevant_ranks)
							# 计算AP
							ap = np.sum(np.arange(1, len(sorted_ranks) + 1) / sorted_ranks) / len(valid_targets)
							map_matrix[i, k_idx] = ap

					if metric == 'RECALL':
						recall_matrix[i, k_idx] = np.sum(target_ranks <= k) / len(valid_targets)
		
		# 计算最终结果
		for k in topk:
			k_idx = topk.index(k)
			for metric in metrics:
				key = '{}@{}'.format(metric, k)
				if metric == 'HR':
					evaluations[key] = hr_matrix[:, k_idx].mean()
				elif metric == 'NDCG':
					evaluations[key] = ndcg_matrix[:, k_idx].mean()
				elif metric == 'MAP':
					evaluations[key] = map_matrix[:, k_idx].mean()
				elif metric == 'RECALL':
					evaluations[key] = recall_matrix[:, k_idx].mean()
				else:
					raise ValueError('Undefined evaluation metric: {}.'.format(metric))
		
		return evaluations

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

	def _build_optimizer(self, model):
		logging.info('Optimizer: ' + self.optimizer_name)
		optimizer = eval('torch.optim.{}'.format(self.optimizer_name))(
			model.customize_parameters(), lr=self.learning_rate, weight_decay=self.l2)
		return optimizer

	def train(self, data_dict: Dict[str, BaseModel.Dataset]):
		model = data_dict['train'].model
		main_metric_results, dev_results = list(), list()
		self._check_time(start=True)
		try:
			for epoch in range(self.epoch):
				# Fit
				self._check_time()
				gc.collect()
				torch.cuda.empty_cache()
				loss = self.fit(data_dict['train'], epoch=epoch + 1)
				if np.isnan(loss):
					logging.info("Loss is Nan. Stop training at %d."%(epoch+1))
					break
				training_time = self._check_time()

				# Observe selected tensors
				if len(model.check_list) > 0 and self.check_epoch > 0 and epoch % self.check_epoch == 0:
					utils.check(model.check_list)

				# Record dev results
				dev_result = self.evaluate(data_dict['dev'], [self.main_topk], self.metrics)
				dev_results.append(dev_result)
				main_metric_results.append(dev_result[self.main_metric])
				logging_str = 'Epoch {:<5} loss={:<.4f} [{:<3.1f} s]	dev=({})'.format(
					epoch + 1, loss, training_time, utils.format_metric(dev_result))

				# Test
				if self.test_epoch > 0 and epoch % self.test_epoch  == 0:
					test_result = self.evaluate(data_dict['test'], self.topk[:1], self.metrics)
					logging_str += ' test=({})'.format(utils.format_metric(test_result))
				testing_time = self._check_time()
				logging_str += ' [{:<.1f} s]'.format(testing_time)

				# Save model and early stop
				if max(main_metric_results) == main_metric_results[-1] or \
						(hasattr(model, 'stage') and model.stage == 1):
					model.save_model()
					logging_str += ' *'
				logging.info(logging_str)

				if self.early_stop > 0 and self.eval_termination(main_metric_results):
					logging.info("Early stop at %d based on dev result." % (epoch + 1))
					break

		except KeyboardInterrupt:
			logging.info("Early stop manually")
			exit_here = input("Exit completely without evaluation? (y/n) (default n):")
			if exit_here.lower().startswith('y'):
				logging.info(os.linesep + '-' * 45 + ' END: ' + utils.get_time() + ' ' + '-' * 45)
				exit(1)

		# Find the best dev result across iterations
		best_epoch = main_metric_results.index(max(main_metric_results))
		logging.info(os.linesep + "Best Iter(dev)={:>5}\t dev=({}) [{:<.1f} s] ".format(
			best_epoch + 1, utils.format_metric(dev_results[best_epoch]), self.time[1] - self.time[0]))
		model.load_model()

	def fit(self, dataset: BaseModel.Dataset, epoch=-1) -> float:
		model = dataset.model
		if model.optimizer is None:
			model.optimizer = self._build_optimizer(model)
		dataset.actions_before_epoch()  # must sample before multi thread start

		model.train()
		loss_lst = list()
		dl = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers,
						collate_fn=dataset.collate_batch, pin_memory=self.pin_memory)
		for batch in tqdm(dl, leave=False, desc='Epoch {:<3}'.format(epoch), ncols=100, mininterval=1):
			batch = utils.batch_to_gpu(batch, model.device)
			# randomly shuffle the items to avoid models remembering the first item being the target
			item_ids = batch['item_id']
			# for each row (sample), get random indices and shuffle the original items
			indices = torch.argsort(torch.rand(*item_ids.shape), dim=-1)						
			batch['item_id'] = item_ids[torch.arange(item_ids.shape[0]).unsqueeze(-1), indices]

			model.optimizer.zero_grad()
			out_dict = model(batch)

			# shuffle the predictions back so that the prediction scores match the original order (first item is the target)
			prediction = out_dict['prediction']
			if len(prediction.shape)==2: # only for ranking tasks
				restored_prediction = torch.zeros(*prediction.shape).to(prediction.device)
				# use the random indices to shuffle back
				restored_prediction[torch.arange(item_ids.shape[0]).unsqueeze(-1), indices] = prediction   
				out_dict['prediction'] = restored_prediction
			loss = model.loss(out_dict, batch['target_item'])
			loss.backward()
			model.optimizer.step()
			loss_lst.append(loss.detach().cpu().data.numpy())
		return np.mean(loss_lst).item()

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
		predictions, target_items = self.predict(dataset)
		return self.evaluate_method(predictions, target_items, topks, metrics)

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
		dl = DataLoader(dataset, batch_size=self.eval_batch_size, shuffle=False, num_workers=self.num_workers,
						collate_fn=dataset.collate_batch, pin_memory=self.pin_memory)
		for batch in tqdm(dl, leave=False, ncols=100, mininterval=1, desc='Predict'):
			if hasattr(dataset.model,'inference'):
				result = dataset.model.inference(utils.batch_to_gpu(batch, dataset.model.device))
				prediction = result['prediction']
			else:
				result = dataset.model(utils.batch_to_gpu(batch, dataset.model.device))
				prediction = result['prediction']
				target_item = batch['target_item']
			predictions.extend(prediction.cpu().data.numpy())
			target_items.extend(target_item.cpu().data.numpy())
		predictions = np.array(predictions)
		#target_items = np.array(target_items)
		
		rows, cols = list(), list()
		for i, u in enumerate(dataset.data_user):
			clicked_items = list()
			clicked_items = [item-1 for item in dataset.corpus.train_clicked_set[u]]
			idx = list(np.ones_like(clicked_items) * i)
			rows.extend(idx)
			cols.extend(clicked_items)
		predictions[rows, cols] = -np.inf
		return predictions, target_items

	def print_res(self, dataset: BaseModel.Dataset) -> str:
		"""
		Construct the final result string before/after training
		:return: test result string
		"""
		result_dict = self.evaluate(dataset, self.topk, self.metrics)
		res_str = '(' + utils.format_metric(result_dict) + ')'
		#res_str2 = '(' + utils.format_metric(result_dict2) + ')'
		return res_str
