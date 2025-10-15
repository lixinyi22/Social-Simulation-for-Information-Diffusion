# -*- coding: UTF-8 -*-
import re
import json
import torch
import logging
import numpy as np
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset as BaseDataset
from torch.nn.utils.rnn import pad_sequence
from typing import List

from utils import utils
from helper.BaseReader import BaseReader
from llm_agent.BaseAgent import Agent


class BaseModel(nn.Module):
	reader, runner = None, None  # choose helpers in specific model classes
	extra_log_args = []

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--model_path', type=str, default='',
							help='Model save path.')
		parser.add_argument('--buffer', type=int, default=1,
							help='Whether to buffer feed dicts for dev/test')
		return parser

	@staticmethod
	def init_weights(m):
		if 'Linear' in str(type(m)):
			nn.init.normal_(m.weight, mean=0.0, std=0.01)
			if m.bias is not None:
				nn.init.normal_(m.bias, mean=0.0, std=0.01)
		elif 'Embedding' in str(type(m)):
			nn.init.normal_(m.weight, mean=0.0, std=0.01)

	def __init__(self, args, corpus: BaseReader):
		super(BaseModel, self).__init__()
		self.device = args.device
		self.model_path = args.model_path
		self.buffer = args.buffer
		self.optimizer = None
		self.check_list = list()  # observe tensors in check_list every check_epoch

	"""
	Key Methods
	"""
	def _define_params(self):
		pass

	def forward(self, feed_dict: dict) -> dict:
		"""
		:param feed_dict: batch prepared in Dataset
		:return: out_dict, including prediction with shape [batch_size, n_candidates]
		"""
		pass

	def loss(self, out_dict: dict) -> torch.Tensor:
		pass

	"""
	Auxiliary Methods
	"""
	def customize_parameters(self) -> list:
		# customize optimizer settings for different parameters
		weight_p, bias_p = [], []
		for name, p in filter(lambda x: x[1].requires_grad, self.named_parameters()):
			if 'bias' in name:
				bias_p.append(p)
			else:
				weight_p.append(p)
		optimize_dict = [{'params': weight_p}, {'params': bias_p, 'weight_decay': 0}]
		return optimize_dict

	def save_model(self, model_path=None):
		if model_path is None:
			model_path = self.model_path
		utils.check_dir(model_path)
		torch.save(self.state_dict(), model_path)
		# logging.info('Save model to ' + model_path[:50] + '...')

	def load_model(self, model_path=None):
		if model_path is None:
			model_path = self.model_path
		self.load_state_dict(torch.load(model_path, map_location='cuda:0'))
		logging.info('Load model from ' + model_path)

	def count_variables(self) -> int:
		total_parameters = sum(p.numel() for p in self.parameters() if p.requires_grad)
		return total_parameters

	def actions_after_train(self):  # e.g., save selected parameters
		pass

	"""
	Define Dataset Class
	"""
	class Dataset(BaseDataset):
		def __init__(self, model, corpus, phase: str ):
			self.model = model  # model object reference
			self.corpus = corpus  # reader object reference
			self.phase = phase  # train / dev / test
   
			self.buffer_dict = dict()
			self.data = corpus.data_df[phase].to_dict('list')
			self.data_user = corpus.data_df[phase]['user_id'].unique().tolist()
			# ↑ DataFrame is not compatible with multi-thread operations

		def __len__(self):
			if self.phase == 'test':
				return len(self.data_user)
			else:
				if type(self.data) == dict:
					for key in self.data:
						return len(self.data[key])
				return len(self.data)

		def __getitem__(self, index: int) -> dict:
			if self.model.buffer and self.phase != 'train':
				return self.buffer_dict[index]
			return self._get_feed_dict(index)

		# ! Key method to construct input data for a single instance
		def _get_feed_dict(self, index: int) -> dict:
			pass

		# Called after initialization
		def prepare(self):
			if self.model.buffer and self.phase != 'train':
				for i in tqdm(range(len(self)), leave=False, desc=('Prepare ' + self.phase)):
					self.buffer_dict[i] = self._get_feed_dict(i)

		# Called before each training epoch (only for the training dataset)
		def actions_before_epoch(self):
			pass

		# Collate a batch according to the list of feed dicts
		def collate_batch(self, feed_dicts: List[dict]) -> dict:
			feed_dict = dict()
			for key in feed_dicts[0]:
				if isinstance(feed_dicts[0][key], np.ndarray):
					tmp_list = [len(d[key]) for d in feed_dicts]
					if any([tmp_list[0] != l for l in tmp_list]):
						stack_val = np.array([d[key] for d in feed_dicts], dtype=object)
					else:
						stack_val = np.array([d[key] for d in feed_dicts])
				else:
					stack_val = np.array([d[key] for d in feed_dicts])
				if stack_val.dtype == object:  # inconsistent length (e.g., history)
					feed_dict[key] = pad_sequence([torch.from_numpy(x) for x in stack_val], batch_first=True)
				elif stack_val.dtype.kind in ['U', 'S']:  # Unicode或字节字符串
					# 对于字符串类型，直接保存为列表，不转换为tensor
					feed_dict[key] = stack_val
				else:
					feed_dict[key] = torch.from_numpy(stack_val)
					# 确保索引类型为Long，避免embedding层类型错误
			feed_dict['batch_size'] = len(feed_dicts)
			feed_dict['phase'] = self.phase
			return feed_dict

class SeedModel(BaseModel):

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--history_max', type=int, default=0,
							help='Longest time range of history (hours).')
		parser.add_argument('--pred_max', type=int, default=1,
							help='Longest time range of prediction (hours).')
		parser.add_argument('--test_all', type=int, default=0,
							help='Whether testing on all the users.')
     
		parser.add_argument('--llm_name', type=str, default='gpt-4o-mini',
							help='Name of LLM.')
		parser.add_argument('--llm_timeout', type=int, default=1200,
							help='Timeout of LLM.')
		parser.add_argument('--llm_temperature', type=float, default=0.8,
							help='Temperature of LLM.')
		parser.add_argument('--llm_max_retries', type=int, default=3,
							help='Max retries of LLM.')
		parser.add_argument('--max_concurrent_calls', type=int, default=100,
							help='Maximum concurrent LLM API calls.')
		parser.add_argument('--thread_timeout', type=int, default=1200,
							help='Timeout for each thread in seconds.')
		return BaseModel.parse_model_args(parser)


	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.llm_name = args.llm_name
		self.llm_timeout = args.llm_timeout
		self.llm_temperature = args.llm_temperature
		self.llm_max_retries = args.llm_max_retries
		self.max_concurrent_calls = args.max_concurrent_calls
		self.thread_timeout = args.thread_timeout
		self.history_max = args.history_max * 3600
		self.pred_max = args.pred_max * 3600
		self.test_all = args.test_all

		self.llm_config = {
				"model_name": args.llm_name,
				"timeout": args.llm_timeout,
				"temperature": args.llm_temperature,
				"max_retries": args.llm_max_retries
			}
		
		self.agent = Agent(llm_config=self.llm_config)


	class Dataset(BaseModel.Dataset):
		def __init__(self, model, corpus, phase):
			super().__init__(model, corpus, phase)
			self.user_profiles = corpus.user_profiles

		def _get_feed_dict(self, index):
			#user_id, target_item = self.data['user_id'][index], self.data['item_id'][index]
			user_id = self.data_user[index]
			feed_dict = {}
			user_seq = [seq for seq in self.corpus.user_his[user_id] if (seq[1] > 0)]
			feed_dict['target_item'] = np.array([x[0] for x in user_seq])
   
			if self.model.test_all:
				neg_items = np.arange(1, self.corpus.n_items)
				feed_dict['item_id'] = np.array(neg_items)
			else:
				neg_items = self.corpus.user_features[user_id]['u_neg_items_s']
				feed_dict['item_id'] = np.array(neg_items + [x[0] for x in user_seq])
			feed_dict['user_id'] = user_id
			feed_dict = self.get_context_feature(feed_dict, index, self.corpus, self.data)
			#for c in self.corpus.item_feature_names: # get historical item context features
			#	feed_dict['history_'+c] = np.array([self.corpus.item_features[iid][c] for iid in feed_dict['history_items']])
			
			return feed_dict
		
		def get_context_feature(self,feed_dict, index, corpus, data):
			"""
			Get context features for the feed_dict, including user, item, and situation context
			"""
			for c in corpus.user_feature_names:
				if c != 'u_neg_items_s':
					feed_dict[c] = corpus.user_features[feed_dict['user_id']][c]
			return feed_dict

		def collate_batch(self, feed_dicts: List[dict]) -> dict:
			feed_dict = super().collate_batch(feed_dicts)
			feed_dict['user_profiles'] = self.user_profiles
			return feed_dict

class GeneralModel(BaseModel):
	reader, runner = 'BaseReader', 'BaseRunner'

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--dropout', type=float, default=0,
							help='Dropout probability for each deep layer')
		parser.add_argument('--history_max', type=int, default=0,
							help='Longest time range of history (hours).')
		parser.add_argument('--pred_max', type=int, default=1,
							help='Longest time range of prediction (hours).')
		
		return BaseModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.user_num = corpus.n_users
		self.item_num = corpus.n_items
		self.dropout = args.dropout
		self.pred_max = args.pred_max * 3600
		self.history_max = args.history_max * 3600
		self.loss_fn = nn.CrossEntropyLoss()

	def loss(self, out_dict: dict, target_item: torch.Tensor) -> torch.Tensor:
		predictions = out_dict['prediction']  # [batch_size, n_items]
		
		# 使用BCEWithLogitsLoss计算loss
		loss = self.loss_fn(predictions, target_item-1)

		return loss

	class Dataset(BaseModel.Dataset):
		def __init__(self, model, corpus, phase):
			super().__init__(model, corpus, phase)

		def _get_feed_dict(self, index):
			#user_id, target_item = self.data['user_id'][index], self.data['item_id'][index]
			if self.phase == 'test':
				user_id = self.data_user[index]
			else:
				user_id = self.data['user_id'][index]
				
			neg_items = np.arange(1, self.corpus.n_items)
			feed_dict = {
				'user_id': user_id,
				'item_id': neg_items
			}

			if self.phase == 'test':
				if self.model.pred_max > 0:
					user_seq = [seq for seq in self.corpus.user_his[user_id] if ((seq[1] < self.model.pred_max) and (seq[1] > 0))]
				else:
					user_seq = [seq for seq in self.corpus.user_his[user_id] if (seq[1] > 0)]
				feed_dict['target_item'] = np.array([x[0] for x in user_seq])
			elif self.phase == 'dev':
				pos = self.data['position'][index]
				user_seq = self.corpus.user_his[user_id][pos:]
				feed_dict['target_item'] = np.array([x[0] for x in user_seq])
			else:
				feed_dict['target_item'] = self.data['item_id'][index]
			
			
			return feed_dict
		
class SequentialModel(GeneralModel):
	reader = 'SeqReader'

	@staticmethod
	def parse_model_args(parser):
		
		return GeneralModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		# 计算所有用户历史记录中的最大长度
		max_length = 0
		for user_id, user_history in corpus.user_his.items():
			max_length = max(max_length, len(user_history))
		self.max_his = max_length

	class Dataset(GeneralModel.Dataset):
		def __init__(self, model, corpus, phase):
			super().__init__(model, corpus, phase)
			self.diffusion_graph = corpus.diffusion_graph
			#self.users_interactions = corpus.users_interactions
			if phase != 'test':
				idx_select = np.array(self.data['position']) > 0  # history length must be non-zero
				for key in self.data:
					self.data[key] = np.array(self.data[key],dtype=object)[idx_select].tolist()

		def collate_batch(self, feed_dicts: List[dict]) -> dict:
			feed_dict = super().collate_batch(feed_dicts)
			feed_dict['diffusion_graph'] = self.diffusion_graph
			
			return feed_dict

		def _get_feed_dict(self, index):
			feed_dict = super()._get_feed_dict(index)
			user_id = feed_dict['user_id']
			if self.phase == 'test':
				user_seq = self.corpus.test_external_input[user_id]
				feed_dict['history_items'] = np.array(user_seq, dtype=np.long)
			else:
				pos = self.data['position'][index]
				user_seq = self.corpus.user_his[user_id][:pos]
				feed_dict['history_items'] = np.array([x[0] for x in user_seq], dtype=np.long)
			feed_dict['lengths'] = len(feed_dict['history_items'])

			return feed_dict