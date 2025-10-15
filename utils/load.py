import os
import dhg
import torch
import pickle
import pandas as pd
import numpy as np
import scipy.sparse as ss

from collections import defaultdict
from torch_geometric.data import Data

class Options(object):
    
    def __init__(self, data_name = 'douban'):
        self.data = data_name+'/cascades.txt'
        self.u2idx_dict = data_name+'/u2idx.pickle'
        self.idx2u_dict = data_name+'/idx2u.pickle'
        self.save_path = ''
        self.net_data = data_name+'/edges.txt'
        self.embed_dim = 64
        self.train = data_name + '/cascade.txt'
        self.val = data_name + '/cascadevalid.txt'
        self.test = data_name + '/cascadetest.txt'

def _convert_sp_mat_to_sp_tensor(X):
    coo = X.tocoo().astype(np.float32)
    row = torch.Tensor(coo.row).long()
    col = torch.Tensor(coo.col).long()
    index = torch.stack([row, col])
    data = torch.FloatTensor(coo.data)
    return torch.sparse.FloatTensor(index, data, torch.Size(coo.shape))

def Read_all_cascade(path):
    with open(os.path.join(path, "u2idx.pickle"), 'rb') as handle:
        u2idx = pickle.load(handle)
    
    '''user size'''
    user_size = len(u2idx) + 1

    '''load train data, validation data and test data'''
    t_cascades = []
    timestamps = []

    ####process the raw data
    for line in open(os.path.join(path, "cascade.txt")):
        if len(line.strip()) == 0:
            continue

        timestamplist = []
        userlist = []
        chunks = line.strip().split()
        for i, chunk in enumerate(chunks):
            try:
                # Twitter,Douban
                if len(chunk.split(',')) == 2:
                    user, timestamp = chunk.split(',')
                # Android,Christianity
                elif len(chunk.split(',')) == 3:
                    root, user, timestamp = chunk.split(',')
                    if root in u2idx:
                        userlist.append(u2idx[root])
                        timestamplist.append(float(timestamp))
                else:
                    continue
            except:
                print(chunk)
            if user in u2idx:
                userlist.append(u2idx[user])
                timestamplist.append(float(timestamp))  

        if len(userlist) >= 1 and len(userlist)<=510:
            t_cascades.append(userlist)
            timestamps.append(timestamplist)

    return user_size, t_cascades

def ConHypergraph(path, window=10):

    user_size, all_cascade = Read_all_cascade(path)

    ###context
    user_cont = {}
    for i in range(user_size):
        user_cont[i] = []

    win = window
    for i in range(len(all_cascade)):
        cas = all_cascade[i]

        if len(cas)< win:
            for idx in cas:
                user_cont[idx] = list(set(user_cont[idx] + cas))
            continue
        for j in range(len(cas)-win+1):
            if (j+win) > len(cas):
                break
            cas_win = cas[j:j+win]
            for idx in cas_win:
                user_cont[idx] = list(set(user_cont[idx] + cas_win))

    indptr, indices, data = [], [], []
    indptr.append(0)
    idx = 0

    for j in user_cont.keys():

        # idx = source_users[j]
        if len(user_cont[j])==0:
            idx =  idx +1
            continue
        source = np.unique(user_cont[j])

        length = len(source)
        s = indptr[-1]
        indptr.append((s + length))
        for i in range(length):
            indices.append(source[i])
            data.append(1)
            

    H_U = ss.csr_matrix((data, indices, indptr), shape=(len(user_cont.keys())-idx, user_size))

    H_U_sum = 1.0 / H_U.sum(axis=1).reshape(1, -1)
    H_U_sum[H_U_sum == float("inf")] = 0

    # BH_T = H_S.T.multiply(1.0 / H_S.sum(axis=1).reshape(1, -1))
    BH_T = H_U.T.multiply(H_U_sum)
    BH_T = BH_T.T
    H = H_U.T

    H_sum = 1.0 / H.sum(axis=1).reshape(1, -1)
    H_sum[H_sum == float("inf")] = 0

    DH = H.T.multiply(H_sum)
    # DH = H.T.multiply(1.0 / H.sum(axis=1).reshape(1, -1))
    DH = DH.T
    HG_User = np.dot(DH, BH_T).tocoo()

    '''U-I hypergraph'''
    indptr, indices, data = [], [], []
    indptr.append(0)
    for j in range(len(all_cascade)):
        items = np.unique(all_cascade[j])

        length = len(items)

        s = indptr[-1]
        indptr.append((s + length))
        for i in range(length):
            indices.append(items[i])
            data.append(1)

    H_T = ss.csr_matrix((data, indices, indptr), shape=(len(all_cascade), user_size))

    H_T_sum = 1.0 / H_T.sum(axis=1).reshape(1, -1)
    H_T_sum[H_T_sum == float("inf")] = 0

    # BH_T = H_T.T.multiply(1.0 / H_T.sum(axis=1).reshape(1, -1))
    BH_T = H_T.T.multiply(H_T_sum)
    BH_T = BH_T.T
    H = H_T.T

    H_sum = 1.0 / H.sum(axis=1).reshape(1, -1)
    H_sum[H_sum == float("inf")] = 0

    DH = H.T.multiply(H_sum)
    # DH = H.T.multiply(1.0 / H.sum(axis=1).reshape(1, -1))
    DH = DH.T
    HG_Item = np.dot(DH, BH_T).tocoo()


    HG_Item = _convert_sp_mat_to_sp_tensor(HG_Item)
    HG_User = _convert_sp_mat_to_sp_tensor(HG_User)

    return [HG_Item, HG_User]