# Environment Installation

This directory contains multiple ways to install the AgentSimulator environment based on your preferences and system setup.

## Files Overview

- `requirements.txt` - Standard pip requirements with specific versions
- `environment-conda.yml` - Conda environment file for complete setup
- `environment.yml` - Full conda environment export (for reference)
- `requirements-core.txt` - Core packages extracted from conda environment

## Quick Start

### Option 2: Conda Environment
```bash
conda env create -f environment-conda.yml
conda activate agentsimulator
```

### Option 3: Pip Installation
```bash
pip install -r requirements.txt
```

### Option 4: Minimal Installation
```bash
pip install torch torch-geometric numpy scipy pandas langchain openai tiktoken tqdm requests httpx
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