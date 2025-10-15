# -*- coding: UTF-8 -*-
import re
import json
import logging
import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
from tqdm import tqdm
from BaseModel import SeedModel
from utils.utils import _fix_inner_quotes, _fix_escaped_quotes, _fix_mixed_quotes, _fix_truncated_json, _fix_single_quotes

class LLMAgent(SeedModel):
    reader, runner = 'SeedReader', 'SeedRunner'

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        
        self.prompts = {
            "prompt": """Act as a social media user agent. Based on the provided user profile and post content, determine whether to repost the post using a balanced decision framework.
=== OUTPUT REQUIREMENTS ===
Return JSON format ONLY with exactly two fields:
{{
    'decision': 'yes' or 'no',
    "reasoning": "xxxx"
}}
The JSON response should conclude your decision and reasoning. And Do not include any other text or comments.

=== DECISION STRATEGY ===
- Consider edge cases: Even if a post doesn't perfectly match, consider if it could be interesting
- Balance quality and quantity: Aim for meaningful recommendations while avoiding empty results
- Use relative scoring: Compare posts within the user's context rather than absolute standards
=== MULTI-STAGE DECISION FRAMEWORK ===
STAGE 1: INITIAL ASSESSMENT (Quick Filter)
- If the post is clearly irrelevant or inappropriate: "no"
- If the post has any potential relevance: proceed to Stage 2
STAGE 2: COMPREHENSIVE EVALUATION
Evaluate using these weighted factors:
1. ENGAGEMENT POTENTIAL (Weight: 25%):
- Social relevance: Posts from same community users (+2 points)
- Activity alignment: Active users more likely to repost (+1 point)
- Gratification match: Posts satisfying user needs (+2 points)
2. CONTENT ALIGNMENT (Weight: 35%):
- Topic fit: Alignment with user interests (+2 points)
- Focus congruence: Match with opinion focus (+2 points)
- Content appeal: Interesting and engaging (+1 point)
3. PERSONALIZATION FACTORS (Weight: 25%):
- Personality match: Style fits user traits (+1 points)
- Historical patterns: Similar posts were reposted (+2 points)
4. DIVERSITY & DISCOVERY (Weight: 15%):
- Novel content: Something new but relevant (+1 point)
- Cross-domain appeal: Broader interest potential (+1 point)
- Trend relevance: Current or trending topics (+1 point)
STAGE 3: DECISION LOGIC
- Score 8+ points: Strong "yes"
- Score 5-7 points: Moderate "yes" (lean towards yes for diversity)
- Score 3-4 points: Weak "yes" (consider user context)
- Score 0-2 points: "no"

ADAPTIVE THRESHOLDS:
- Active users: Standard threshold
- Inactive users: Higher threshold, more selective

Start your analysis now:
=== USER PROFILE ===
- Social connections: {community_users}
- Personality traits: {personality_description}
- Opinion focus category: {focus_category}
- Activity level: {activity_level}

=== USER HISTORY ===
Comment history:
{user_comment_history}
Post history:
{user_post_history}
=== POST CONTENT ===
{current_post}

Begin analysis:
""",
            "post_format": """Record {k}:
- Post content: {post_content}
- Post time: {post_timestamp}\n""",
            "comment_format": """Record {k}:
- Original post content: {post_content}
- Original post time: {post_timestamp}
- Comment content: {comments}
- Comment time: {comment_timestamp}\n""",
        }

    def _build_user_prompt(self, user_profile, post_content, post_publisher):
        """构建用户prompt"""
        # history part
        if user_profile is None:
            return self.prompts['prompt'].format(
                community_users='None',
                personality_description='Unknown',
                focus_category='Unknown',
                activity_level='Unknown',
                user_post_history='None',
                user_comment_history='None',
                current_post=post_content
            )
        
        user_post_history = ''
        user_comment_history = ''
        post_k = 0
        comment_k = 0
        for record in user_profile['user_history']:
            if record['behavior_type'] == 'publish': 
                user_post_history += self.prompts['post_format'].format(k=post_k, post_content=record['post_content'], post_timestamp=record['post_timestamp'])
                post_k += 1
            elif record['behavior_type'] == 'comment':
                user_comment_history += self.prompts['comment_format'].format(k=comment_k, post_content=record['post_content'], post_timestamp=record['post_timestamp'], comments=record['comments'], comment_timestamp=record['comment_timestamp'])
                comment_k += 1
        
        user_community = user_profile['community_users']
        if post_publisher in user_community:
            community_users = 'The post publishers is in the same community with you.'
        else:
            community_users = 'The post publishers isn\'t in the same community with you.'
            
        focus_category = ''
        # 检查opinion_focus是否为包含category和confidence的字典
        if (isinstance(user_profile.get('opinion_focus'), dict) and 
            'category' in user_profile['opinion_focus'] and 
            'confidence' in user_profile['opinion_focus'] and
            isinstance(user_profile['opinion_focus']['category'], list) and
            isinstance(user_profile['opinion_focus']['confidence'], list)):
            for category, confidence in zip(user_profile['opinion_focus']['category'], user_profile['opinion_focus']['confidence']):
                focus_category += f'{category}({confidence}%), '
        else:
            # 如果格式不正确，赋予默认值
            focus_category = 'Unknown'
        
        return self.prompts['prompt'].format(
            community_users=community_users,
            personality_description=user_profile['personality_description'],
            focus_category=focus_category,
            activity_level=user_profile['activity_level'],
            user_post_history=user_post_history,
            user_comment_history=user_comment_history,
            current_post=post_content
        )
    
    def _clean_and_parse_response(self, response, task_idx):
        """清理和解析LLM响应，处理各种格式问题"""
        if response is None or not response or str(response).strip() == '{}':
            #logging.warning(f"用户 {user_idx} 未生成结果: {response}")
            return self._generate_default_response()
        
        # 清理响应字符串
        response_str = str(response).strip()
        
        # 尝试直接解析JSON
        try:
            response_dict = json.loads(response_str)
            if not isinstance(response_dict, dict):
                logging.warning(f"任务 {task_idx[0]} 的用户 {task_idx[1]} 的响应不是字典格式: {response_dict}")
                return self._generate_default_response()
            return response_dict
        except json.JSONDecodeError as e:
            return self._try_fix_json_response(response_str, task_idx)
    
    def _try_fix_json_response(self, response_str, task_idx):
        """尝试修复常见的JSON格式问题，包括字符串内双引号问题"""
        # 1. 移除markdown代码块
        if response_str.startswith('```json'):
            response_str = response_str[7:]
        if response_str.startswith('```'):
            response_str = response_str[3:]
        if response_str.endswith('```'):
            response_str = response_str[:-3]
        
        response_str = response_str.strip()
        
        # 2. 尝试解析修复后的JSON
        try:
            response_dict = json.loads(response_str)
            return response_dict
        except json.JSONDecodeError:
            pass
        
        # 3. 处理字符串内双引号问题
        response_str = _fix_inner_quotes(response_str)
        try:
            response_dict = json.loads(response_str)
            return response_dict
        except json.JSONDecodeError:
            pass
        
        # 4. 处理特定的格式问题
        # 修复 "decision": "no\" 这种格式
        response_str = _fix_escaped_quotes(response_str)
        try:
            response_dict = json.loads(response_str)
            return response_dict
        except json.JSONDecodeError:
            pass
        
        # 5. 处理单双引号混合的情况
        response_str = _fix_mixed_quotes(response_str)
        try:
            response_dict = json.loads(response_str)
            return response_dict
        except json.JSONDecodeError:
            pass
        
        # 6. 处理不完整的JSON（如reasoning字段被截断）
        response_str = _fix_truncated_json(response_str)
        try:
            response_dict = json.loads(response_str)
            return response_dict
        except json.JSONDecodeError:
            pass
        
        # 7. 尝试提取JSON部分（查找{...}）
        json_match = re.search(r'\{[^{}]*\}', response_str)
        if json_match:
            try:
                response_dict = json.loads(json_match.group())
                return response_dict
            except json.JSONDecodeError:
                pass
        
        # 8. 修复单引号问题（将单引号改为双引号）
        response_str = _fix_single_quotes(response_str)
        try:
            response_dict = json.loads(response_str)
            return response_dict
        except json.JSONDecodeError:
            pass
        
        # 9. 尝试修复常见的格式问题
        # 修复多余的逗号
        response_str = re.sub(r',\s*}', '}', response_str)
        # 修复缺少的引号
        response_str = re.sub(r'(\w+):\s*([^",\s]+)', r'"\1": "\2"', response_str)
        
        try:
            response_dict = json.loads(response_str)
            return response_dict
        except json.JSONDecodeError:
            logging.warning(f"任务 {task_idx[0]} 的用户 {task_idx[1]} 的响应无法解析，使用默认响应。原始响应: {response_str[:200]}...")
            return self._generate_default_response()
    
    def _generate_default_response(self):
        """生成默认响应"""
        return {"decision": "no", "reasoning": "default"}

    def forward(self, feed_dict):
        i_ids = feed_dict['item_id']  # [batch_size, n_candidates]
        user_profiles = feed_dict['user_profiles']
        posts_content = feed_dict['u_post_content_s']
        post_publisher = feed_dict['u_publisher_c']
        batch_size, n_candidates = i_ids.shape
        
        prediction = [list() for _ in range(batch_size)]
        prediction_reason = [dict() for _ in range(batch_size)]
        
        prompts = []
        task_indices = []
        
        for i in tqdm(range(batch_size), desc="生成用户prompt"):
            for j in i_ids[i].tolist():  # 只处理选中的候选item
                if j == 0:
                    continue
                user_profile = user_profiles.get(j, None)
                prompt = self._build_user_prompt(user_profile, posts_content[i], post_publisher[i])
                prompts.append(prompt)
                task_indices.append((i, j))
        
        # 使用ThreadPoolExecutor并行调用LLM
        #prompts = prompts[:100]
        responses = [None] * len(prompts)  # 预分配响应列表
        completed_count = 0
        timeout_count = 0
        error_count = 0
        
        #prompts = prompts[:10]
        #task_indices = task_indices[:10]
        with ThreadPoolExecutor(max_workers=self.max_concurrent_calls) as executor:
            # 提交所有任务
            future_to_prompt = {}
            for i, prompt in enumerate(prompts):
                future = executor.submit(self.agent.forward, prompt)
                future_to_prompt[future] = i
            
            # 使用tqdm显示进度条
            with tqdm(total=len(prompts), desc="LLM调用进度", unit="调用") as pbar:
                for future in future_to_prompt.keys():
                    try:
                        # 获取结果，设置超时
                        response = future.result(timeout=self.thread_timeout)
                        prompt_idx = future_to_prompt[future]
                        responses[prompt_idx] = response
                        completed_count += 1
                        pbar.update(1)
                        pbar.set_postfix({
                            '完成': completed_count,
                            '超时': timeout_count,
                            '错误': error_count
                        }) 
                        
                    except TimeoutError:
                        timeout_count += 1
                        prompt_idx = future_to_prompt[future]
                        responses[prompt_idx] = None  # 默认响应
                        pbar.update(1)
                        pbar.set_postfix({
                            '完成': completed_count,
                            '超时': timeout_count,
                            '错误': error_count
                        })
                        
                    except Exception as e:
                        error_count += 1
                        prompt_idx = future_to_prompt[future]
                        responses[prompt_idx] = None  # 默认响应
                        pbar.update(1)
                        pbar.set_postfix({
                            '完成': completed_count,
                            '超时': timeout_count,
                            '错误': error_count
                        })
                    
                    # 短暂休眠，避免CPU占用过高
                    time.sleep(0.01)
        
        for task_idx, response in zip(task_indices, responses):
            post_idx, user_idx = task_idx
            # 使用新的清理和解析函数
            response = self._clean_and_parse_response(response, task_idx)
            try:
                if response['decision'].lower() in ['yes', 'true', '1']:
                    prediction[post_idx].append(user_idx)
                prediction_reason[post_idx][user_idx] = response['reasoning']
            except Exception as e:
                prediction_reason[post_idx][user_idx] = "default"
        
        return {'prediction': prediction, 'prediction_reason': prediction_reason}
