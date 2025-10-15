# -*- coding: UTF-8 -*-

import os
import ast
import pickle
import argparse
import logging
import numpy as np
import pandas as pd

from utils import utils
from utils.load import ConHypergraph
from helper.BaseReader import BaseReader


class DiffusionReader(BaseReader):
    @staticmethod
    def parse_data_args(parser):
        parser.add_argument('--external_test_input', type=str, default='',
                            help='External test input file')
        return BaseReader.parse_data_args(parser)

    def __init__(self, args):
        super().__init__(args)
        self.external_test_input = args.external_test_input
        graph_path = os.path.join(args.path, args.dataset)
        self.diffusion_graph = ConHypergraph(graph_path)

        if self.external_test_input:
            external_test_data = pd.read_csv(self.external_test_input, sep='\t')
            external_test_data['rec_items'] = external_test_data['rec_items'].apply(ast.literal_eval)
            self.test_external_input = external_test_data.set_index('user_id')['rec_items'].to_dict()
        