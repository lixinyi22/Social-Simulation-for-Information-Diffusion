# -*- coding: UTF-8 -*-
import re
import os
import dhg
import random
import pickle
import logging
import torch
import datetime
import numpy as np
import pandas as pd
from typing import List, Dict, NoReturn, Any
from torch_geometric.data import Data
from collections import defaultdict

def init_seed(seed):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)
	torch.backends.cudnn.benchmark = False
	torch.backends.cudnn.deterministic = True


def df_to_dict(df: pd.DataFrame) -> dict:
	res = df.to_dict('list')
	for key in res:
		res[key] = np.array(res[key])
	return res


def batch_to_gpu(batch: dict, device) -> dict:
	for c in batch:
		if type(batch[c]) is torch.Tensor:
			batch[c] = batch[c].to(device)
	return batch


def check(check_list: List[tuple]) -> NoReturn:
# observe selected tensors during training.
	logging.info('')
	for i, t in enumerate(check_list):
		d = np.array(t[1].detach().cpu())
		logging.info(os.linesep.join(
			[t[0] + '\t' + str(d.shape), np.array2string(d, threshold=20)]
		) + os.linesep)


def eval_list_columns(df: pd.DataFrame) -> pd.DataFrame:
	for col in df.columns:
		if pd.api.types.is_string_dtype(df[col]):
			try:
				df[col] = df[col].apply(lambda x: eval(str(x)))  # some list-value columns
			except:
				pass
	return df


def format_metric(result_dict: Dict[str, Any]) -> str:
	assert type(result_dict) == dict
	format_str = []
	metrics = np.unique([k.split('@')[0] for k in result_dict.keys()])
	topks = np.unique([int(k.split('@')[1]) for k in result_dict.keys() if '@' in k])
	if not len(topks):
		topks = ['All']
	for topk in np.sort(topks):
		for metric in np.sort(metrics):
			name = '{}@{}'.format(metric, topk)
			m = result_dict[name] if topk != 'All' else result_dict[metric]
			if type(m) is float or type(m) is np.float32 or type(m) is np.float64:
				format_str.append('{}:{:<.4f}'.format(name, m))
			elif type(m) is int or type(m) is np.int32 or type(m) is np.int64:
				format_str.append('{}:{}'.format(name, m))
	return ','.join(format_str)


def format_arg_str(args, exclude_lst: list, max_len=20) -> str:
	linesep = os.linesep
	arg_dict = vars(args)
	keys = [k for k in arg_dict.keys() if k not in exclude_lst]
	values = [arg_dict[k] for k in keys]
	key_title, value_title = 'Arguments', 'Values'
	key_max_len = max(map(lambda x: len(str(x)), keys))
	value_max_len = min(max(map(lambda x: len(str(x)), values)), max_len)
	key_max_len, value_max_len = max([len(key_title), key_max_len]), max([len(value_title), value_max_len])
	horizon_len = key_max_len + value_max_len + 5
	res_str = linesep + '=' * horizon_len + linesep
	res_str += ' ' + key_title + ' ' * (key_max_len - len(key_title)) + ' | ' \
				+ value_title + ' ' * (value_max_len - len(value_title)) + ' ' + linesep + '=' * horizon_len + linesep
	for key in sorted(keys):
		value = arg_dict[key]
		if value is not None:
			key, value = str(key), str(value).replace('\t', '\\t')
			value = value[:max_len-3] + '...' if len(value) > max_len else value
			res_str += ' ' + key + ' ' * (key_max_len - len(key)) + ' | ' \
						+ value + ' ' * (value_max_len - len(value)) + linesep
	res_str += '=' * horizon_len
	return res_str


def check_dir(file_name: str):
	dir_path = os.path.dirname(file_name)
	if not os.path.exists(dir_path):
		print('make dirs:', dir_path)
		os.makedirs(dir_path)


def non_increasing(lst: list) -> bool:
	return all(x >= y for x, y in zip([lst[0]]*(len(lst)-1), lst[1:])) # update the calculation of non_increasing to fit ealry stopping, 2023.5.14, Jiayu Li


def get_time():
	return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def _fix_inner_quotes(json_str):
	"""修复JSON字符串内部的双引号问题"""
	try:
		# 使用正则表达式找到所有字符串值（在双引号之间的内容）
		# 这个正则表达式会匹配 "key": "value" 中的 value 部分
		def fix_quotes_in_match(match):
			key = match.group(1)
			value = match.group(2)
			# 将value中的双引号转义
			escaped_value = value.replace('"', '\\"')
			return f'"{key}": "{escaped_value}"'
		
		# 匹配 "key": "value" 格式，其中value可能包含双引号
		pattern = r'"([^"]+)":\s*"([^"]*(?:"[^"]*)*)"'
		fixed_str = re.sub(pattern, fix_quotes_in_match, json_str)
		
		# 如果上面的方法不起作用，尝试更简单的方法
		if fixed_str == json_str:
			# 寻找reasoning字段并特殊处理
			reasoning_pattern = r'("reasoning":\s*")([^"]*(?:"[^"]*)*)"'
			def fix_reasoning(match):
				prefix = match.group(1)
				content = match.group(2)
				# 转义内部的双引号
				escaped_content = content.replace('"', '\\"')
				return f'{prefix}{escaped_content}"'
			
			fixed_str = re.sub(reasoning_pattern, fix_reasoning, json_str)
		
		return fixed_str
	except Exception as e:
		logging.warning(f"修复JSON字符串时出错: {e}")
		return json_str

def _fix_escaped_quotes(json_str):
	"""修复转义双引号的问题，如 "decision": "no\" """
	try:
		# 修复 "key": "value\" 格式
		# 匹配 "key": "value\" 或 "key": "value\\" 等格式
		pattern = r'"([^"]+)":\s*"([^"]*)\\\*"'
		def fix_escaped_quotes(match):
			key = match.group(1)
			value = match.group(2)
			# 移除末尾的反斜杠
			clean_value = value.rstrip('\\')
			return f'"{key}": "{clean_value}"'
		
		fixed_str = re.sub(pattern, fix_escaped_quotes, json_str)
		return fixed_str
	except Exception as e:
		logging.warning(f"修复转义引号时出错: {e}")
		return json_str

def _fix_mixed_quotes(json_str):
	"""修复单双引号混合的问题，如 "reasoning": "The post content does not score high in any of the evaluation factors. There is no social relevance as the post publisher is not in the same community with th..." """
	try:
		# 更简单直接的方法：找到所有字符串值并转义其中的双引号
		# 使用更精确的正则表达式来匹配JSON字符串值
		
		# 首先处理reasoning字段（通常是最容易出问题的）
		reasoning_pattern = r'("reasoning":\s*")(.*?)("(?:\s*[,}])|$)'
		
		def fix_reasoning_quotes(match):
			prefix = match.group(1)
			content = match.group(2)
			suffix = match.group(3)
			
			# 转义内容中的双引号
			escaped_content = content.replace('"', '\\"')
			return f'{prefix}{escaped_content}{suffix}'
		
		fixed_str = re.sub(reasoning_pattern, fix_reasoning_quotes, json_str, flags=re.DOTALL)
		
		# 如果上面的方法不起作用，尝试更通用的方法
		if fixed_str == json_str:
			# 处理所有字符串值中的双引号问题
			# 匹配 "key": "value" 格式，其中value可能包含未转义的双引号
			general_pattern = r'"([^"]+)":\s*"([^"]*(?:"[^"]*)*)"'
			
			def fix_general_quotes(match):
				key = match.group(1)
				value = match.group(2)
				
				# 转义值中的双引号
				escaped_value = value.replace('"', '\\"')
				return f'"{key}": "{escaped_value}"'
			
			fixed_str = re.sub(general_pattern, fix_general_quotes, json_str)
		
		return fixed_str
	except Exception as e:
		logging.warning(f"修复混合引号时出错: {e}")
		return json_str

def _fix_single_quotes(json_str):
	"""修复单引号问题，将单引号改为双引号"""
	try:
		# 修复键名和值的单引号问题
		# 匹配 'key': 'value' 格式
		single_quote_pattern = r"'([^']+)':\s*'([^']*)'"
		
		def fix_single_quotes(match):
			key = match.group(1)
			value = match.group(2)
			return f'"{key}": "{value}"'
		
		fixed_str = re.sub(single_quote_pattern, fix_single_quotes, json_str)
		
		# 如果还有单引号，尝试更通用的方法
		if "'" in fixed_str and fixed_str != json_str:
			# 处理剩余的单个单引号（可能是值中的单引号）
			# 将值中的单引号转义或替换
			fixed_str = fixed_str.replace("'", '"')
		
		return fixed_str
	except Exception as e:
		logging.warning(f"修复单引号时出错: {e}")
		return json_str

def _fix_truncated_json(json_str):
	"""修复被截断的JSON，特别是reasoning字段被截断的情况"""
	try:
		# 检查是否包含不完整的reasoning字段
		if '"reasoning":' in json_str and not json_str.strip().endswith('}'):
			# 如果reasoning字段存在但JSON不完整，尝试补全
			if json_str.count('"') % 2 == 1:  # 奇数个引号，说明有未闭合的字符串
				# 找到最后一个未闭合的引号位置
				last_quote_pos = json_str.rfind('"')
				if last_quote_pos > 0:
					# 在最后一个引号后添加闭合
					truncated_part = json_str[:last_quote_pos + 1]
					# 如果reasoning字段被截断，添加默认的reasoning内容
					if '"reasoning":' in truncated_part:
						# 找到reasoning字段的开始位置
						reasoning_start = truncated_part.find('"reasoning":')
						if reasoning_start != -1:
							# 检查reasoning字段是否完整
							reasoning_value_start = truncated_part.find('"', reasoning_start + 12)
							if reasoning_value_start != -1:
								# 如果reasoning值被截断，补全它
								if not truncated_part[reasoning_value_start + 1:].endswith('"'):
									# 添加默认的reasoning内容并闭合JSON
									fixed_str = truncated_part + 'default response due to truncation"}'
									return fixed_str
			
			# 如果JSON结构不完整，尝试补全
			if not json_str.strip().endswith('}'):
				# 简单补全：添加缺失的闭合括号
				fixed_str = json_str.rstrip() + '}'
				return fixed_str
		
		return json_str
	except Exception as e:
		logging.warning(f"修复截断JSON时出错: {e}")
		return json_str
