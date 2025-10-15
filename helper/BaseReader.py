# -*- coding: UTF-8 -*-

import os
import pickle
import argparse
import logging
import numpy as np
import pandas as pd
from tqdm import tqdm

from utils import utils


class BaseReader(object):
    @staticmethod
    def parse_data_args(parser):
        parser.add_argument('--path', type=str, default='data/',
                            help='Input data dir.')
        parser.add_argument('--dataset', type=str, default='Grocery_and_Gourmet_Food',
                            help='Choose a dataset.')
        parser.add_argument('--sep', type=str, default='\t',
                            help='sep of csv file.')
        parser.add_argument('--include_item_features',type=int, default=0,
                                help='Whether include item context features (0 or 1).')
        parser.add_argument('--include_user_features',type=int, default=0,
                                help='Whether include user context features (0 or 1).')
        parser.add_argument('--include_situation_features',type=int, default=0,
                                help='Whether include situation (i.e., dynamic context) features (0 or 1).')
        return parser

    def __init__(self, args):
        self.sep = args.sep
        self.prefix = args.path
        self.dataset = args.dataset
        self._read_data()
    
        self.train_clicked_set = dict()  # store the clicked item set of each user in training set
        self.residual_clicked_set = dict()  # store the residual clicked item set of each user
        for key in ['train', 'dev', 'test']:
            df = self.data_df[key]
            for uid, iid in zip(df['user_id'], df['item_id']):
                if uid not in self.train_clicked_set:
                    self.train_clicked_set[uid] = set()
                    self.residual_clicked_set[uid] = set()
                if key == 'train':
                    self.train_clicked_set[uid].add(iid)
                else:
                    self.residual_clicked_set[uid].add(iid)
        
        self._append_his_info()
        
        self.include_item_features = args.include_item_features
        self.include_user_features = args.include_user_features
        self.include_situation_features = args.include_situation_features
        self._load_ui_metadata()
        self._collect_context()
        #self._read_user_interaction()
        
    def _append_his_info(self):
        """
        self.user_his: store user history sequence [(i1,t1), (i1,t2), ...]
        add the 'position' of each interaction in user_his to data_df
        """
        logging.info('Appending history info...')
        sort_df = self.all_df.sort_values(by=['time', 'user_id'], kind='mergesort')
        position = list()
        self.user_his = dict()  # store the already seen sequence of each user
        for uid, iid, t in zip(sort_df['user_id'], sort_df['item_id'], sort_df['time']):
            if uid not in self.user_his:
                self.user_his[uid] = list()
            position.append(len(self.user_his[uid]))
            self.user_his[uid].append((iid, t))
        sort_df['position'] = position
        for key in ['train', 'dev', 'test']:
            self.data_df[key] = pd.merge(
                left=self.data_df[key], right=sort_df, how='left',
                on=['user_id', 'item_id', 'time'])
        del sort_df

    def _read_data(self):
        logging.info('Reading data from \"{}\", dataset = \"{}\" '.format(self.prefix, self.dataset))
        self.data_df = dict()
        for key in ['train', 'dev', 'test']:
            self.data_df[key] = pd.read_csv(os.path.join(self.prefix, self.dataset, key + '.csv'), sep=self.sep).reset_index(drop=True).sort_values(by = ['user_id','time'])
            self.data_df[key] = utils.eval_list_columns(self.data_df[key])
        logging.info('Counting dataset statistics...')
        key_columns = ['user_id','item_id','time']
        if 'label' in self.data_df['train'].columns: # Add label for CTR prediction
            key_columns.append('label')
        self.all_df = pd.concat([self.data_df[key][key_columns] for key in ['train', 'dev', 'test']])
        self.n_users, self.n_items = self.all_df['user_id'].max() + 1, self.all_df['item_id'].max() + 1
        for key in ['dev', 'test']:
            if 'neg_items' in self.data_df[key]:
                neg_items = np.array(self.data_df[key]['neg_items'].tolist())
                assert (neg_items >= self.n_items).sum() == 0  # assert negative items don't include unseen ones
        logging.info('"# user": {}, "# item": {}, "# entry": {}'.format(
            self.n_users - 1, self.n_items - 1, len(self.all_df)))
        if 'label' in key_columns:
            positive_num = (self.all_df.label==1).sum()
            logging.info('"# positive interaction": {} ({:.1f}%)'.format(
				positive_num, positive_num/self.all_df.shape[0]*100))
    
    def _load_ui_metadata(self):
        self.item_meta_df, self.user_meta_df = None, None
        item_meta_path = os.path.join(self.prefix, self.dataset, 'item_meta.csv')
        user_meta_path = os.path.join(self.prefix, self.dataset, 'user_meta.csv')
        if os.path.exists(item_meta_path) and self.include_item_features:
            self.item_meta_df = pd.read_csv(item_meta_path,sep=self.sep)
            self.item_meta_df = utils.eval_list_columns(self.item_meta_df)
            self.item_feature_names = sorted([c for c in self.item_meta_df.columns if c[:2]=='i_'])
        else:
            self.item_feature_names = []
        if os.path.exists(user_meta_path) and self.include_user_features:
            self.user_meta_df = pd.read_csv(user_meta_path,sep=self.sep)	
            self.user_meta_df = utils.eval_list_columns(self.user_meta_df)
            self.user_feature_names = sorted([c for c in self.user_meta_df.columns if c[:2]=='u_'])
        else:
            self.user_feature_names = []
        if self.include_situation_features:
            self.situation_feature_names = sorted([c for c in self.data_df['train'].columns if c[:2]=='c_'])
        else:
            self.situation_feature_names = []

    def _collect_context(self):
        logging.info('Collect context features...')
        id_columns = ['user_id','item_id']
        self.item_features, self.user_features = None, None # dict
        self.feature_max = dict()
        for key in ['train', 'dev', 'test']:
            logging.info('Loading context for %s set...'%(key))
            ids_df = self.data_df[key][id_columns]
            for f in id_columns: # get max value of each ID for embedding
                self.feature_max[f] = max(self.feature_max.get(f,0), int(ids_df[f].max())+1)
            # include situation features
            if self.include_situation_features and len(self.situation_feature_names):
                context_df = self.data_df[key][id_columns+['time']+self.situation_feature_names]
                for f in self.situation_feature_names:
                    self.feature_max[f] = max(self.feature_max.get(f,0), int(context_df[f].max()) + 1 )
                logging.info('#Situation Feautures: %d'%(context_df.shape[1]-3)) # except user id, item id, and user id
                del context_df
        # include item features
        if self.item_meta_df is not None and self.include_item_features:
            item_df = self.item_meta_df[['item_id']+self.item_feature_names]
            self.item_features = item_df.set_index('item_id').to_dict(orient='index')
            for f in self.item_feature_names:
                if f.endswith('_o'):
                    self.feature_max[f] = len(item_df[f].values[0])
                elif f.endswith('_s'):
                    continue
                else:
                    self.feature_max[f] = max( self.feature_max.get(f,0), int(item_df[f].max())+1 )
            logging.info('# Item Features: %d'%(item_df.shape[1]))
        # include user features
        if self.user_meta_df is not None and self.include_user_features:
            user_df = self.user_meta_df[['user_id']+self.user_feature_names].set_index('user_id')
            self.user_features = user_df.to_dict(orient='index')
            for f in self.user_feature_names:
                if f.endswith('_o'):
                    self.feature_max[f] = len(user_df[f].values[0])
                elif f.endswith('_s'):
                    self.feature_max[f] = 0
                else:
                    self.feature_max[f] = max( self.feature_max.get(f,0), int(user_df[f].max())+1 )
            logging.info('# User Features: %d'%(user_df.shape[1]))

    def _read_user_interaction(self):
        logging.info('Reading user interaction...')
        user_interaction_path = os.path.join(self.prefix, self.dataset, 'user_interactions.pkl')
        with open(user_interaction_path, 'rb') as f:
            self.users_interactions = pickle.load(f)