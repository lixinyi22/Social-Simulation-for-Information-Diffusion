# -*- coding: UTF-8 -*-

import os
import pickle
import argparse
import logging
import numpy as np
import pandas as pd

from utils import utils
from helper.BaseReader import BaseReader


class SeedReader(BaseReader):

    def __init__(self, args):
        super().__init__(args)
        
        logging.info('Reading user profile...')
        user_profile_path = os.path.join(self.prefix, self.dataset, 'user_profiles.pkl')
        user_history_path = os.path.join(self.prefix, self.dataset, 'user_interactions.pkl')
        with open(user_profile_path, 'rb') as f:
            self.user_profiles = pickle.load(f)
        with open(user_history_path, 'rb') as f:
            user_histories = pickle.load(f)
        for user in self.user_profiles.keys():
            if user in user_histories.keys():
                self.user_profiles[user]['user_history'] = user_histories[user]
            else:
                self.user_profiles[user]['user_history'] = []
        
        