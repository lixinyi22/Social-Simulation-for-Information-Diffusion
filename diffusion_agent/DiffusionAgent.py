# -*- coding: UTF-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch.distributions as dist

from BaseModel import SequentialModel
from diffusion_agent.GraphEncoder import *
from utils import layers

class DiffusionAgent(SequentialModel):
	extra_log_args = ['emb_size', 'num_layers', 'num_heads']
	reader = 'DiffusionReader'
	runner = 'DiffusionRunner'

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--emb_size', type=int, default=64,
							help='Size of embedding vectors.')
		parser.add_argument('--num_layers', type=int, default=1,
							help='Number of self-attention layers.')
		parser.add_argument('--num_heads', type=int, default=4,
							help='Number of attention heads.')
		
		return SequentialModel.parse_model_args(parser)	

	def __init__(self, args, corpus):
		SequentialModel.__init__(self, args, corpus)
		self.emb_size = args.emb_size
		self.num_layers = args.num_layers
		self.num_heads = args.num_heads
		self.len_range = torch.from_numpy(np.arange(self.max_his)).to(self.device)
		
		self._base_define_params()
		self.apply(self.init_weights)

	def _base_define_params(self):
		# additional layers
		self.gnn_diffusion_layer = LSTMGNN(self.emb_size, self.item_num, self.dropout)
	
		self.i_embeddings = nn.Embedding(self.item_num, self.emb_size)
		self.p_embeddings = nn.Embedding(self.max_his + 1, self.emb_size)
		self.user_fusion = layers.Fusion(self.emb_size)
		#self.item_fusion = layers.Fusion(self.emb_size)
		self.transformer_block = nn.ModuleList([
			layers.TransformerLayer(d_model=self.emb_size, d_ff=self.emb_size, n_heads=self.num_heads,
									dropout=self.dropout, kq_same=False)
			for _ in range(self.num_layers)
		])

	def forward(self, feed_dict):
		i_ids = feed_dict['item_id']  # [batch_size, -1]
		batch_size, item_num = i_ids.shape

		history = feed_dict['history_items']  # [batch_size, history_max]
		lengths = feed_dict['lengths']  # [batch_size]
		diffusion_graph = feed_dict['diffusion_graph']
		graph_user_embedding = self.gnn_diffusion_layer(diffusion_graph, feed_dict['phase'], self.device)

		# item_embedding fusion
		i_vectors = self.i_embeddings(i_ids)	
		#structure_i_vectors = F.embedding(i_ids, graph_user_embedding)

		if history.shape[1] > 0:
			batch_size, seq_len = history.shape
			valid_his = (history > 0).long()
			his_vectors = self.i_embeddings(history)

			# Position embedding
			# lengths:  [4, 2, 5]
			# position: [[4, 3, 2, 1, 0], [2, 1, 0, 0, 0], [5, 4, 3, 2, 1]]
			position = (lengths[:, None] - self.len_range[None, :seq_len]) * valid_his
			pos_vectors = self.p_embeddings(position)
			his_vectors = his_vectors + pos_vectors

			# Self-attention
			causality_mask = np.tril(np.ones((1, 1, seq_len, seq_len), dtype=int))
			attn_mask = torch.from_numpy(causality_mask).to(self.device)
			# attn_mask = valid_his.view(batch_size, 1, 1, seq_len)
			for block in self.transformer_block:
				his_vectors = block(his_vectors, attn_mask)
			his_vectors = his_vectors * valid_his[:, :, None].float()

			#his_vector = his_vectors[torch.arange(batch_size), lengths - 1, :]
			his_vector = his_vectors.sum(1) / lengths[:, None].float()
			# ↑ average pooling is shown to be more effective than the most recent embedding
  
			structure_vector = F.embedding(history, graph_user_embedding)
			structure_vector = structure_vector * valid_his[:, :, None].float()
			structure_vector = structure_vector.sum(1) / lengths[:, None].float()
		else:
			his_vector = torch.zeros(batch_size, self.emb_size).to(self.device)
			structure_vector = torch.zeros(batch_size, self.emb_size).to(self.device)
		
  
		user_vector = self.user_fusion(his_vector, structure_vector)
		i_vectors = i_vectors
		prediction = (user_vector[:, None, :] * i_vectors).sum(-1)

		return {'prediction': prediction}