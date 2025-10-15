import logging
from typing import Any, Optional
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage

class BaseLLM():
    def __init__(self, model_name: str = 'gpt-4o', *args, **kwargs) -> None:
        self.model_name = model_name
        self.max_tokens = kwargs.get('max_tokens', 16384)
        self.max_context_length = kwargs.get('max_context_length', 128000)
        self.temperature = kwargs.get('temperature', 0.8)
        self.timeout = kwargs.get('timeout', 120)
        self.max_retries = kwargs.get('max_retries', 3)
        self.model = ChatOpenAI(model_name=model_name, *args, **kwargs)

    @property
    def tokens_limit(self) -> int:
        """Limit of tokens that can be fed into the LLM under the current context length.

        Returns:
            `int`: The limit of tokens that can be fed into the LLM under the current context length.
        """
        return self.max_context_length - self.max_tokens - 50

    def __call__(self, prompt: str, *args, **kwargs) -> str:
        # 创建带有JSON格式要求的ChatOpenAI实例
        json_model = ChatOpenAI(
            model_name=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            model_kwargs={"response_format": {"type": "json_object"}}  # 使用model_kwargs
        )
        
        response = json_model.invoke([
            HumanMessage(content=prompt)
        ]).content.strip()
        #print(response)
        return response

class Agent(object):
    """
    The base class of agents. We use the `forward` function to get the agent output. Use `get_LLM` to get the base large language model for the agent.
    """
    def __init__(self, llm_config: Optional[dict], dataset: Optional[str] = None, *args, **kwargs) -> None:
        """Initialize the agent.

        Args:
            `prompts` (`dict`, optional): A dictionary of prompts for the agent. Will be read from the prompt config file if `prompt_config` is not `None`. Defaults to `dict()`.
            `dataset` (`Optional[str]`): The dataset that the agent is used on. Defaults to `None`.
        """
        self.dataset = dataset
        self.llm = self.get_LLM(llm_config)
        #self.llm_enc = tiktoken.encoding_for_model(self.llm.model_name)
        
    '''def over_limit(self, prompt: str, **kwargs) -> bool:
        return len(self.llm_enc.encode(prompt)) > self.llm.tokens_limit'''

    def observation(self, message: str, log_head: str = '') -> None:
        """Log the message.

        Args:
            `message` (`str`): The message to log.
            `log_head` (`str`): The log head. Defaults to `''`.
        """
        logging.info(f'Observation: {message}')

    def forward(self, prompt: str) -> Any:
        try:
            # 检查 prompt 是否超过 token 限制
            '''if self.over_limit(prompt):
                current_tokens = len(self.llm_enc.encode(prompt))
                logging.warning(f"Prompt 超过 token 限制: 当前 {current_tokens} tokens")
                prompt = prompt[:self.llm.tokens_limit*4]'''
            
            response = self.llm(prompt)
            #response = None
            return response
        except Exception as e:
            logging.warning(f"LLM调用失败: {str(e)}")
            return None  # 返回None而不是空字符串，让清理函数处理
       
    def get_LLM(self, config: Optional[dict]) -> BaseLLM:
        """Get the base large language model for the agent.

        Args:
            `config_path` (`Optional[str]`): The path to the config file of the LLM. If `config` is not `None`, this argument will be ignored. Defaults to `None`.
            `config` (`Optional[dict]`): The config of the LLM. Defaults to `None`.
        Returns:
            `BaseLLM`: The LLM.
        """
        return BaseLLM(**config)
