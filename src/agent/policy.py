"""
Policy implementation for the reinforcement learning research agent.
"""

import json
import os
from typing import Dict, List, Optional, Any, Tuple
from abc import ABC, abstractmethod
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rl'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'tools'))

from state_encoder import encode_state
from qlearning import TabularQLearner
from bandit_ucb import UCBBandit
from web_search import WebSearch
from open_page import PageRetriever
from summarize import Summarizer
from verify import FactVerifier
from quality_score import QualityScorer


class SimpleEnv:
    """Simple environment wrapper that loads gold answers, tracks steps, and exposes tools."""
    
    def __init__(self):
        """Initialize the environment with tools and gold answers."""
        # Initialize tools
        self.web_search = WebSearch()
        self.page_retriever = PageRetriever()
        self.summarizer = Summarizer()
        self.verifier = FactVerifier()
        self.quality_scorer = QualityScorer()
        
        # Load gold answers
        self.gold_answers = self._load_gold_answers()
        
        # Environment state
        self.current_query = ""
        self.steps = 0
        self.sources_reviewed = 0
        self.search_results = []
        self.current_confidence = 0.0
        self.episode_reward = 0.0
        self.episode_done = False
    
    def _load_gold_answers(self) -> Dict[str, str]:
        """Load gold answers from JSON file."""
        gold_file = os.path.join(os.path.dirname(__file__), '..', 'env', 'gold_answers.json')
        try:
            with open(gold_file, 'r') as f:
                data = json.load(f)
                return {item['qid']: item['answer'] for item in data}
        except FileNotFoundError:
            return {}
    
    def reset(self, query: str) -> Dict:
        """Reset environment for a new query.
        
        Args:
            query: The query to process
            
        Returns:
            Initial observation
        """
        self.current_query = query
        self.steps = 0
        self.sources_reviewed = 0
        self.search_results = []
        self.current_confidence = 0.0
        self.episode_reward = 0.0
        self.episode_done = False
        
        return self._get_observation()
    
    def _get_observation(self) -> Dict:
        """Get current observation."""
        return {
            'query': self.current_query,
            'steps': self.steps,
            'sources_reviewed': self.sources_reviewed,
            'confidence': self.current_confidence,
            'search_results': self.search_results,
            'done': self.episode_done
        }
    
    def step(self, action: str) -> Tuple[Dict, float, bool]:
        """Execute an action and return observation, reward, done.
        
        Args:
            action: Action to execute
            
        Returns:
            Tuple of (observation, reward, done)
        """
        self.steps += 1
        reward = 0.0
        
        if action == "SEARCH":
            # Perform web search
            results = self.web_search.search(self.current_query, max_results=3)
            self.search_results = results
            reward = 0.1  # Small reward for successful search
            
        elif action == "OPEN_TOP":
            # Open top search result
            if self.search_results:
                top_result = self.search_results[0]
                page_data = self.page_retriever.open_page(top_result['url'])
                if page_data:
                    self.sources_reviewed += 1
                    # Higher reward for reviewing sources, especially when none have been reviewed
                    if self.sources_reviewed == 1:
                        reward = 0.5  # Much higher reward for first source review
                    else:
                        reward = 0.3  # Standard reward for additional source reviews
                    
        elif action == "SUMMARIZE":
            # Summarize current information
            if self.search_results:
                # Give higher reward if sources have been reviewed
                if self.sources_reviewed > 0:
                    # Simple summarization using first result
                    text = self.search_results[0].get('text', '')
                    summary, confidence = self.summarizer.summarize(text, self.current_query)
                    self.current_confidence = confidence
                    reward = confidence * 0.6  # Higher reward when sources reviewed
                else:
                    # Much lower reward if no sources reviewed - discourage this behavior
                    text = self.search_results[0].get('text', '')
                    summary, confidence = self.summarizer.summarize(text, self.current_query)
                    self.current_confidence = confidence
                    reward = confidence * 0.1  # Much lower reward when no sources reviewed
                
        elif action == "VERIFY":
            # Verify against gold answer
            if self.current_query in self.gold_answers:
                gold_answer = self.gold_answers[self.current_query]
                # Simple verification (placeholder)
                verification_result = "supports"  # Simplified
                if verification_result == "supports":
                    reward = 1.0  # High reward for correct verification
                else:
                    reward = 0.0
                    
        elif action == "STOP":
            # End episode
            self.episode_done = True
            # Final reward based on overall performance
            # Give bonus for reviewing sources
            source_bonus = min(self.sources_reviewed * 0.1, 0.3)  # Up to 0.3 bonus for reviewing sources
            reward = self.current_confidence * 0.3 + source_bonus
            
        self.episode_reward += reward
        
        return self._get_observation(), reward, self.episode_done
    
    def get_available_actions(self) -> List[str]:
        """Get list of available actions."""
        if self.episode_done:
            return []
        
        actions = ["STOP"]
        
        if not self.search_results:
            actions.append("SEARCH")
        else:
            # Prioritize OPEN_TOP if no sources have been reviewed
            if self.sources_reviewed == 0:
                actions.extend(["OPEN_TOP", "SUMMARIZE", "VERIFY"])
            else:
                # After reviewing sources, prioritize SUMMARIZE and VERIFY
                actions.extend(["SUMMARIZE", "VERIFY", "OPEN_TOP"])
            
        return actions


def run_baseline_greedy(query: str, env: SimpleEnv) -> Dict:
    """Run baseline greedy policy with fixed script.
    
    Fixed script: SEARCH → OPEN_TOP x2 → SUMMARIZE → VERIFY → STOP
    
    Args:
        query: Query to process
        env: Environment instance
        
    Returns:
        Dictionary with results
    """
    obs = env.reset(query)
    total_reward = 0.0
    actions_taken = []
    
    # Fixed script execution
    script = ["SEARCH", "OPEN_TOP", "OPEN_TOP", "SUMMARIZE", "VERIFY", "STOP"]
    
    for action in script:
        if action in env.get_available_actions():
            obs, reward, done = env.step(action)
            total_reward += reward
            actions_taken.append(action)
            
            if done:
                break
    
    return {
        'query': query,
        'total_reward': total_reward,
        'actions_taken': actions_taken,
        'final_confidence': obs['confidence'],
        'sources_reviewed': obs['sources_reviewed'],
        'steps': obs['steps']
    }


def run_rl_agent(query: str, env: SimpleEnv, qlearner: TabularQLearner, 
                bandit: UCBBandit) -> Dict:
    """Run RL agent using controller loop.
    
    Args:
        query: Query to process
        env: Environment instance
        qlearner: Q-learning agent
        bandit: UCB bandit for domain selection
        
    Returns:
        Dictionary with results
    """
    obs = env.reset(query)
    total_reward = 0.0
    actions_taken = []
    max_steps = 20  # Prevent infinite loops
    
    while not obs['done'] and obs['steps'] < max_steps:
        # Encode current state
        state = encode_state(obs)
        
        # Get available actions
        available_actions = env.get_available_actions()
        
        if not available_actions:
            break
        
        # Select action using Q-learner
        action = qlearner.select_action(state, available_actions)
        
        # Execute action
        next_obs, reward, done = env.step(action)
        
        # Update Q-learner
        next_state = encode_state(next_obs)
        qlearner.update(state, action, reward, next_state)
        
        # Update bandit if action involves domain selection
        if action == "SEARCH":
            # Use bandit to suggest domain (simplified)
            suggested_domain = bandit.suggest_arm()
            # In a real implementation, you might use this domain for search
            bandit.update(suggested_domain, reward)
        
        # Update observation and tracking
        obs = next_obs
        total_reward += reward
        actions_taken.append(action)
        
        # Anneal epsilon
        qlearner.anneal_epsilon()
    
    return {
        'query': query,
        'total_reward': total_reward,
        'actions_taken': actions_taken,
        'final_confidence': obs['confidence'],
        'sources_reviewed': obs['sources_reviewed'],
        'steps': obs['steps'],
        'qlearner_epsilon': qlearner.epsilon
    }


class Policy(ABC):
    """Abstract base class for agent policies."""
    
    @abstractmethod
    def select_action(self, state: Tuple, available_actions: List[str] = None) -> str:
        """Select an action based on the current state."""
        pass
    
    @abstractmethod
    def update(self, state: Tuple, action: str, reward: float, 
              next_state: Tuple) -> None:
        """Update the policy based on experience."""
        pass


class EpsilonGreedyPolicy(Policy):
    """Epsilon-greedy policy for exploration vs exploitation trade-off."""
    
    def __init__(self, epsilon: float = 0.1, decay_rate: float = 0.995):
        """Initialize epsilon-greedy policy."""
        self.epsilon = epsilon
        self.initial_epsilon = epsilon
        self.decay_rate = decay_rate
        self.q_values = {}
    
    def select_action(self, state: Tuple, available_actions: List[str] = None) -> str:
        """Select action using epsilon-greedy strategy."""
        if not available_actions:
            return None
        
        import random
        
        # Epsilon-greedy: random action with probability epsilon
        if random.random() < self.epsilon:
            return random.choice(available_actions)
        
        # Greedy action: action with highest Q-value
        best_action = None
        best_q_value = float('-inf')
        
        for action in available_actions:
            q_value = self.q_values.get((state, action), 0.0)
            if q_value > best_q_value:
                best_q_value = q_value
                best_action = action
        
        return best_action if best_action else random.choice(available_actions)
    
    def update(self, state: Tuple, action: str, reward: float, 
              next_state: Tuple) -> None:
        """Update Q-values and decay epsilon."""
        # Simple Q-learning update
        current_q = self.q_values.get((state, action), 0.0)
        self.q_values[(state, action)] = current_q + 0.1 * (reward - current_q)
    
    def decay_epsilon(self) -> None:
        """Decay the exploration rate."""
        self.epsilon = max(0.01, self.epsilon * self.decay_rate)


def main():
    """Test the policy implementations."""
    # Test environment
    env = SimpleEnv()
    print("SimpleEnv initialized successfully")
    
    # Test baseline greedy
    query = "Who invented the polio vaccine?"
    baseline_result = run_baseline_greedy(query, env)
    print(f"Baseline result: {baseline_result}")
    
    # Test RL agent
    qlearner = TabularQLearner()
    bandit = UCBBandit()
    rl_result = run_rl_agent(query, env, qlearner, bandit)
    print(f"RL agent result: {rl_result}")


if __name__ == "__main__":
    main()
