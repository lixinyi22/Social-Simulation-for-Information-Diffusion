# Introduction
This repository contains the associated code. In this work, we propose a hybrid simulation framework that integrates LLM-driven agents with diffusion model-based agents. The framework employs LLM-based agents to simulate a core subset of users with rich semantic reasoning, while a diffusion model handles the remaining population efficiently. 

# Environment Installation

This directory contains multiple ways to install the AgentSimulator environment based on your preferences and system setup.

## Files Overview

- `requirements.txt` - Standard pip requirements with specific versions
- `environment-conda.yml` - Conda environment file for complete setup
- `environment.yml` - Full conda environment export (for reference)
- `requirements-core.txt` - Core packages extracted from conda environment

## Quick Start
```bash
# conda environment
conda env create -f environment-conda.yml
conda activate agentsimulator

# pip installation
pip install -r requirements.txt
```

## API Configuration

After installation, configure your API keys:

```bash
export OPENAI_API_KEY="your-openai-api-key"
export OPENAI_API_BASE="your-api-base-url"  # Optional, for custom endpoints
```

Or modify the configuration in `main.py`:
```python
os.environ['OPENAI_API_KEY'] = 'your-api-key'
os.environ['OPENAI_API_BASE'] = 'your-api-base'
```

# Folder Structure

```
./
├── main.py                    # Main entry point for running experiments
├── BaseModel.py              # Base model class with common functionality
├── requirements.txt          # Python package dependencies
├── environment-conda.yml     # Conda environment configuration
├── environment.yml           # Full conda environment export
├── requirements-core.txt     # Core package dependencies
│
├── llm_agent/               # LLM-based agent implementation
│   ├── BaseAgent.py         # Base LLM agent class
│   └── LLMAgent.py          # Main LLM agent implementation
│
├── diffusion_agent/         # Diffusion model-based agent implementation
│   ├── DiffusionAgent.py    # Main diffusion agent class
│   └── GraphEncoder.py      # Graph neural network encoder
│
├── helper/                  # Helper classes for data processing and training
│   ├── BaseReader.py        # Base data reader class
│   ├── BaseRunner.py        # Base training runner class
│   ├── SeedReader.py        # Data reader for seed-based models
│   ├── SeedRunner.py        # Training runner for seed-based models
│   ├── DiffusionReader.py   # Data reader for diffusion models
│   └── DiffusionRunner.py   # Training runner for diffusion models
│
└── utils/                   # Utility functions and tools
```

## Key Components

### Core Files
- `main.py`: Main entry point that orchestrates the entire simulation pipeline
- `llm_agent/`: Contains LLM-based agents that use large language models for semantic reasoning
- `diffusion_agent/`: Contains diffusion model-based agents for efficient population simulation

### Helper Modules
- `BaseModel.py`: Abstract base class defining common model interfaces and functionality
- `helper/`: Contains reader and runner classes for data processing and model training
- `utils/`: Utility functions for data manipulation, neural network layers, and general operations

### Output Directories
- `log/`: Stores experiment logs, training progress, and evaluation results
- `model/`: Stores trained model checkpoints for later use

## Usage

To run an experiment:

```bash
# Run LLM agent first
python main.py --path ./data --batch_size 32 --eval_batch_size 32 --epoch 200 --metric ACC,RECALL,PRECISION,F1 --history_max 0 --pred_max -1 --random_seed 1000 --include_user_features 1 --dataset weibo-sausage --model_name LLMAgent

# Base on the result of LLMAgent, run diffusion agent  
python main.py --model_name DiffusionAgent --path ./data --batch_size 64 --eval_batch_size 64 --epoch 200 --metric ACC,RECALL,PRECISION,F1 --history_max 0 --pred_max -1 --random_seed 1000 --external_test_input ./log/LLMAgent/weibo-sausage/.../rec-LLMAgent-test.csv --topk 10,20,50 --main_metric F1@10 --gpu 2 --dataset weibo-sausage
```

## Main Arguments
The main arguments are listed below.

| Args            | Default   | Description                |
| --------------- | --------- | -------------------------- |
| model_name      | 'LLMAgent'| The name of the agent class.                                            |
| path            | ''        | The root path of datset                                                 |
| dataset         | ''        | The name of dataset folder                                              |
| regenerate      | 0         | Whether to regenerate intermediate files.                                |
| random_seed     | 0         | Random seed of everything.                                              |
| gpu             | '0'       | The visible GPU device (pass an empty string '' to only use CPU).       |
| buffer          | 1         | Whether to buffer batches for dev/test.                                 |
| test_epoch      | -1        | Print test set metrics every test_epoch during training (-1: no print). |
| num_workers     | 5         | Number of processes when preparing batches.                             |
| batch_size      | 256       | Batch size during training.                                             |
| eval_batch_size | 256       | Batch size during inference.                                            |
| metrics         | 'ACC'     | The list of evaluation metrics (seperated by comma).                    |
| history_max     | 0         | Longest time range of history (hours)                                   |
| pred_max        | 1         | Longest time range of prediction (hours). Set to -1 when no range is specified         |
| include_user_features | 1   | Whether to use inforamtion attribute in the user_meta.csv               |
| test_all        | 0         | Whether to rank all the users during LLMAgent simulation phase          |
| external_test_input | ''    | The result path of LLM-based Agent simulation                           |
| lr              | 1e-3      | Learning rate of diffusion model                                        |
| l2              | 0         | Weight decay in optimizer.                                              |
| load            | 0         | Whether to load model checkpoint and continue to train the diffusion model.|
| train           | 1         | Whether to perform diffusion model training.                             |
| topk            | '5,10,20' | The list of K in evaluation metrics (seperated by comma).               |

# Dataset Structure
We use `user_id` to represent information index, while use `item_id` to represent user index.

## Basic data
**test.csv & train.csv & dev.csv**

- Format: `user_id \t item_id \t time \t`
- All ids **begin from 1** (0 is reserved for NaN), and the followings are the same.
- The test.csv is used for both LLM-based agent and diffusion model-based agent during the simulation phase, while the train.csv and dev.csv are only used for diffusion model-based agent to train model before simulation.

## LLM-based agent only
These files are used for constructing rich user profiles and detailed inforamtion to enable semantic reasoning in LLM-based agents.

**user_profiles.pkl**

- Format: `{user_id: {'personality_description': str, 'community_users': list, 'opinion_focus': dict, 'activity_level': str}, ...}`
- Contains comprehensive user profile information generated through LLM analysis of user behavior patterns.
- `personality_description`: Personality traits based on user's posting and commenting behavior
- `community_users`: List of users in the same community (detected through social network analysis)
- `opinion_focus`: Dictionary with 'category' and 'confidence' lists indicating user's main interest areas
- `activity_level`: User activity classification ('high', 'medium', 'low') based on interaction frequency

**user_interactions.pkl**

- Format: `{user_id: [{'behavior_type': str, 'post_content': str, 'post_timestamp': str, 'comments': str, 'comment_timestamp': str}, ...], ...}`
- Contains detailed interaction history for each user, including both publishing and commenting behaviors.
- `behavior_type`: Either 'publish' (user created original content) or 'comment' (user commented on others' posts)
- `post_content`: The content of the original post
- `post_timestamp`: When the original post was published
- `comments`: The user's comment content (only for comment behaviors)
- `comment_timestamp`: When the user made the comment (only for comment behaviors)

**user_meta.csv**

- Format: `user_id \t u_post_content_s \t u_publisher_c \t u_publish_time_s \t u_neg_items_s \t ...`
- Only needed for LLM-based agent, where an argument called `include_user_features` is used to control whether to use the user metadata or not.
- `u_<attribute>_<format>` is the attribute of a information, such as content, publisher, and so on. The header should start with `u_` and the <format> is set to `c` for categorical features and `s` for string features.

## Diffusion model-based agent
These files are used for constructing hypergraphs to model user interactions and information diffusion patterns.

**cascade.txt**

- Format: `root_user_id user_id1,timestamp1 user_id2,timestamp2 ...` 
- Each line represents one information cascade about how information spreads through the user network over time to construct hypergraph for diffusion model-based agent


**u2idx.pickle**

- Format: `{original_item_id: item_id, ...}`
- This file maps original user ids in cascade.txt to `item_id`

**rec-LLMAgent-test.csv**

- Format: `user_id \t rec_items \t rec_targets`
- The simulation result of LLM-based agent and is used in diffusion model-based agent simulation phase.
- This file will be automatically generated and saved in the log folder upon completion of the first simulation phase.