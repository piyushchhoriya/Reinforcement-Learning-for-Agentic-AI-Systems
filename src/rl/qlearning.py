"""
Q-learning implementation for the reinforcement learning research agent.
"""

import random
import json
from typing import Dict, List, Tuple, Optional, Any


class TabularQLearner:
    """Tabular Q-learning agent using Python dict for Q-values."""
    
    def __init__(self, alpha: float = 0.2, gamma: float = 0.9, epsilon: float = 0.3):
        """Initialize the tabular Q-learner.
        
        Args:
            alpha: Learning rate (default: 0.2)
            gamma: Discount factor (default: 0.9)
            epsilon: Initial exploration rate (default: 0.3)
        """
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.initial_epsilon = epsilon
        self.min_epsilon = 0.05
        
        # Q-table as dictionary: Q[(state, action)] = value
        self.Q = {}
        self.episode_count = 0
    
    def select_action(self, state: Tuple, actions: List) -> Any:
        """Select action using epsilon-greedy policy.
        
        Args:
            state: Current state tuple
            actions: List of available actions
            
        Returns:
            Selected action
        """
        if not actions:
            return None
        
        # Epsilon-greedy: random action with probability epsilon
        if random.random() < self.epsilon:
            return random.choice(actions)
        
        # Greedy action: action with highest Q-value
        best_action = None
        best_q_value = float('-inf')
        
        for action in actions:
            q_value = self.Q.get((state, action), 0.0)
            if q_value > best_q_value:
                best_q_value = q_value
                best_action = action
        
        # If no Q-values found, choose random action
        if best_action is None:
            return random.choice(actions)
        
        return best_action
    
    def update(self, s: Tuple, a: Any, r: float, s_next: Tuple) -> None:
        """Update Q-values using Q-learning update rule.
        
        Args:
            s: Current state
            a: Action taken
            r: Reward received
            s_next: Next state
        """
        # Get current Q-value (default to 0.0 if not found)
        current_q = self.Q.get((s, a), 0.0)
        
        # Get maximum Q-value for next state
        max_next_q = self.max_q(s_next)
        
        # Q-learning update rule: Q(s,a) = Q(s,a) + α[r + γ*max Q(s',a') - Q(s,a)]
        new_q = current_q + self.alpha * (r + self.gamma * max_next_q - current_q)
        
        # Update Q-table
        self.Q[(s, a)] = new_q
    
    def max_q(self, state: Tuple) -> float:
        """Get maximum Q-value for a given state.
        
        Args:
            state: State to evaluate
            
        Returns:
            Maximum Q-value for the state (0.0 if no Q-values found)
        """
        max_q_value = 0.0
        
        # Find all Q-values for this state
        for (s, a), q_value in self.Q.items():
            if s == state:
                max_q_value = max(max_q_value, q_value)
        
        return max_q_value
    
    def anneal_epsilon(self) -> None:
        """Gradually reduce epsilon from initial value to minimum."""
        # Linear annealing: reduce epsilon over episodes
        if self.episode_count > 0:
            decay_rate = (self.initial_epsilon - self.min_epsilon) / 100  # Decay over 100 episodes
            self.epsilon = max(self.min_epsilon, self.epsilon - decay_rate)
    
    def get_q_value(self, state: Tuple, action: Any) -> float:
        """Get Q-value for a state-action pair.
        
        Args:
            state: State tuple
            action: Action
            
        Returns:
            Q-value (0.0 if not found)
        """
        return self.Q.get((state, action), 0.0)
    
    def get_policy(self, state: Tuple, actions: List) -> Any:
        """Get greedy policy action for a state.
        
        Args:
            state: Current state
            actions: Available actions
            
        Returns:
            Best action according to current Q-values
        """
        if not actions:
            return None
        
        best_action = None
        best_q_value = float('-inf')
        
        for action in actions:
            q_value = self.Q.get((state, action), 0.0)
            if q_value > best_q_value:
                best_q_value = q_value
                best_action = action
        
        return best_action if best_action is not None else random.choice(actions)
    
    def save_model(self, filepath: str) -> None:
        """Save Q-table to JSON file.
        
        Args:
            filepath: Path to save the model
        """
        # Convert tuple keys to strings for JSON serialization
        q_dict = {}
        for (state, action), value in self.Q.items():
            key = f"{state}_{action}"
            q_dict[key] = value
        
        data = {
            'Q': q_dict,
            'alpha': self.alpha,
            'gamma': self.gamma,
            'epsilon': self.epsilon,
            'episode_count': self.episode_count
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load_model(self, filepath: str) -> None:
        """Load Q-table from JSON file.
        
        Args:
            filepath: Path to load the model from
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Convert string keys back to tuples
        self.Q = {}
        for key, value in data['Q'].items():
            # Parse keys like "('low', 's0_2', 'sr0_1', 'q_med')_STOP"
            # Find the last underscore to separate state tuple from action
            last_underscore = key.rfind('_')
            if last_underscore != -1:
                state_str = key[:last_underscore]
                action_str = key[last_underscore + 1:]
                
                # Parse the state tuple
                try:
                    # Remove outer parentheses and split by comma
                    state_str = state_str.strip('()')
                    state_parts = [part.strip().strip("'") for part in state_str.split(',')]
                    state = tuple(state_parts)
                    action = action_str
                    self.Q[(state, action)] = value
                except Exception as e:
                    print(f"Warning: Could not parse key '{key}': {e}")
                    continue
        
        self.alpha = data.get('alpha', 0.2)
        self.gamma = data.get('gamma', 0.9)
        self.epsilon = data.get('epsilon', 0.3)
        self.episode_count = data.get('episode_count', 0)


class QLearningAgent:
    """Q-learning agent for decision making in research tasks."""
    
    def __init__(self, state_size: int, action_size: int, learning_rate: float = 0.1, 
                 discount_factor: float = 0.95, epsilon: float = 0.1):
        """Initialize the Q-learning agent.
        
        Args:
            state_size: Number of possible states
            action_size: Number of possible actions
            learning_rate: Learning rate for Q-value updates
            discount_factor: Discount factor for future rewards
            epsilon: Exploration rate for epsilon-greedy policy
        """
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        
        # Initialize Q-table as list of lists
        self.q_table = [[0.0 for _ in range(action_size)] for _ in range(state_size)]
        self.episode_count = 0
    
    def get_action(self, state: int) -> int:
        """Select an action using epsilon-greedy policy.
        
        Args:
            state: Current state
            
        Returns:
            Selected action
        """
        if random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        
        # Greedy action
        return max(range(self.action_size), key=lambda a: self.q_table[state][a])
    
    def update(self, state: int, action: int, reward: float, next_state: int) -> None:
        """Update Q-values using Q-learning update rule.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
        """
        current_q = self.q_table[state][action]
        max_next_q = max(self.q_table[next_state])
        
        new_q = current_q + self.learning_rate * (reward + self.discount_factor * max_next_q - current_q)
        self.q_table[state][action] = new_q
    
    def train_episode(self, environment, max_steps: int = 100) -> List[float]:
        """Train the agent for one episode.
        
        Args:
            environment: Environment to interact with
            max_steps: Maximum steps per episode
            
        Returns:
            List of rewards for the episode
        """
        # TODO: Implement episode training
        # This is a stub implementation
        return []
    
    def save_model(self, filepath: str) -> None:
        """Save the Q-table to a file.
        
        Args:
            filepath: Path to save the model
        """
        data = {
            'q_table': self.q_table,
            'learning_rate': self.learning_rate,
            'discount_factor': self.discount_factor,
            'epsilon': self.epsilon
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load_model(self, filepath: str) -> None:
        """Load the Q-table from a file.
        
        Args:
            filepath: Path to load the model from
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.q_table = data['q_table']
        self.learning_rate = data.get('learning_rate', 0.1)
        self.discount_factor = data.get('discount_factor', 0.95)
        self.epsilon = data.get('epsilon', 0.1)
    
    def get_policy(self) -> List[int]:
        """Get the current policy (greedy action for each state).
        
        Returns:
            Array of best actions for each state
        """
        return [max(range(self.action_size), key=lambda a: self.q_table[s][a]) 
                for s in range(self.state_size)]


def main():
    """Test the Q-learning agents."""
    # Test TabularQLearner
    learner = TabularQLearner()
    print("TabularQLearner initialized successfully")
    
    # Test with state encoder states
    state = ('med', 's3_4', 'sr2_3', 'q_med')
    actions = ['search', 'read', 'summarize']
    
    # Test action selection
    action = learner.select_action(state, actions)
    print(f"Selected action: {action}")
    
    # Test Q-value update
    next_state = ('high', 's5p', 'sr4p', 'q_high')
    learner.update(state, action, 1.0, next_state)
    
    # Test max_q
    max_q = learner.max_q(state)
    print(f"Max Q-value for state: {max_q}")
    
    # Test epsilon annealing
    print(f"Initial epsilon: {learner.epsilon}")
    learner.anneal_epsilon()
    print(f"After annealing: {learner.epsilon}")
    
    # Test QLearningAgent
    agent = QLearningAgent(state_size=10, action_size=4)
    print("QLearningAgent initialized successfully")


if __name__ == "__main__":
    main()
