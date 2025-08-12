"""
Upper Confidence Bound (UCB) bandit implementation for the reinforcement learning research agent.
"""

import math
from typing import List, Dict, Optional, Any


class UCBBandit:
    """Upper Confidence Bound bandit for action selection."""
    
    def __init__(self, exploration_constant: float = 2.0):
        """Initialize the UCB bandit with fixed domain arms.
        
        Args:
            exploration_constant: Exploration constant for UCB calculation (default: 2.0)
        """
        self.arms = ["gov", "edu", "news", "blog", "forum"]
        self.num_arms = len(self.arms)
        self.exploration_constant = exploration_constant
        
        # Initialize arm statistics
        self.arm_counts = [0] * self.num_arms  # Number of times each arm was pulled
        self.arm_means = [0.0] * self.num_arms  # Empirical mean rewards
        self.arm_sums = [0.0] * self.num_arms  # Sum of rewards for each arm
        self.total_pulls = 0  # Total number of pulls across all arms
    
    def select_arm(self) -> str:
        """Select an arm using UCB algorithm.
        
        Returns:
            Domain name of the selected arm
        """
        # If no arms have been pulled yet, select randomly
        if self.total_pulls == 0:
            import random
            return random.choice(self.arms)
        
        # If any arm has count=0, pick it (exploration)
        for i, count in enumerate(self.arm_counts):
            if count == 0:
                return self.arms[i]
        
        # Calculate UCB values for all arms
        ucb_values = []
        for i in range(self.num_arms):
            ucb_value = self.arm_means[i] + math.sqrt(2 * math.log(self.total_pulls) / self.arm_counts[i])
            ucb_values.append(ucb_value)
        
        # Select arm with highest UCB value
        best_arm_idx = max(range(self.num_arms), key=lambda i: ucb_values[i])
        return self.arms[best_arm_idx]
    
    def update(self, arm: str, reward: float) -> None:
        """Update the bandit with the reward from the selected arm.
        
        Args:
            arm: Domain name of the arm that was pulled
            reward: Reward received from the arm (will be normalized to [0,1])
        """
        if arm not in self.arms:
            raise ValueError(f"Invalid arm: {arm}. Valid arms: {self.arms}")
        
        # Normalize reward to [0,1] range
        normalized_reward = max(0.0, min(1.0, reward))
        
        # Find arm index
        arm_idx = self.arms.index(arm)
        
        # Update statistics
        self.arm_counts[arm_idx] += 1
        self.arm_sums[arm_idx] += normalized_reward
        self.arm_means[arm_idx] = self.arm_sums[arm_idx] / self.arm_counts[arm_idx]
        self.total_pulls += 1
    
    def suggest_arm(self, context: Any = None) -> str:
        """Suggest an arm (ignores context for now to keep it simple).
        
        Args:
            context: Context information (ignored for now)
            
        Returns:
            Suggested arm (domain name)
        """
        # For now, just use the same logic as select_arm
        # In the future, this could incorporate context information
        return self.select_arm()
    
    def get_ucb_values(self) -> Dict[str, float]:
        """Calculate UCB values for all arms.
        
        Returns:
            Dictionary mapping arm names to UCB values
        """
        ucb_values = {}
        
        # If no arms have been pulled yet, return infinite values for all arms
        if self.total_pulls == 0:
            for arm in self.arms:
                ucb_values[arm] = float('inf')
            return ucb_values
        
        for i, arm in enumerate(self.arms):
            if self.arm_counts[i] == 0:
                ucb_values[arm] = float('inf')  # Infinite UCB for unexplored arms
            else:
                ucb_value = self.arm_means[i] + math.sqrt(2 * math.log(self.total_pulls) / self.arm_counts[i])
                ucb_values[arm] = ucb_value
        
        return ucb_values
    
    def get_best_arm(self) -> str:
        """Get the arm with the highest empirical mean.
        
        Returns:
            Name of the best arm
        """
        if self.total_pulls == 0:
            return self.arms[0]  # Return first arm if no pulls yet
        
        best_arm_idx = max(range(self.num_arms), key=lambda i: self.arm_means[i])
        return self.arms[best_arm_idx]
    
    def get_arm_stats(self) -> Dict[str, Dict]:
        """Get statistics for all arms.
        
        Returns:
            Dictionary with statistics for each arm
        """
        stats = {}
        for i, arm in enumerate(self.arms):
            stats[arm] = {
                'count': self.arm_counts[i],
                'mean': self.arm_means[i],
                'sum': self.arm_sums[i]
            }
        return stats
    
    def get_regret(self, optimal_reward: float) -> float:
        """Calculate cumulative regret.
        
        Args:
            optimal_reward: Reward of the optimal arm
            
        Returns:
            Cumulative regret
        """
        total_reward = sum(self.arm_sums)
        optimal_total = optimal_reward * self.total_pulls
        return optimal_total - total_reward
    
    def reset(self) -> None:
        """Reset the bandit to initial state."""
        self.arm_counts = [0] * self.num_arms
        self.arm_means = [0.0] * self.num_arms
        self.arm_sums = [0.0] * self.num_arms
        self.total_pulls = 0


class ContextualUCB:
    """Contextual UCB bandit for contextual bandit problems."""
    
    def __init__(self, context_dim: int, num_arms: int, exploration_constant: float = 1.0):
        """Initialize the contextual UCB bandit.
        
        Args:
            context_dim: Dimension of the context vector
            num_arms: Number of arms available
            exploration_constant: Exploration constant
        """
        self.context_dim = context_dim
        self.num_arms = num_arms
        self.exploration_constant = exploration_constant
        
        # Initialize parameters for each arm (simplified without numpy)
        self.arm_parameters = [[0.0] * context_dim for _ in range(num_arms)]
        self.arm_covariances = [[1.0 if i == j else 0.0 for j in range(context_dim)] 
                               for i in range(context_dim)] * num_arms
    
    def select_arm(self, context: List[float]) -> int:
        """Select an arm given the current context.
        
        Args:
            context: Current context vector
            
        Returns:
            Index of the selected arm
        """
        # Simplified contextual UCB (placeholder implementation)
        return 0
    
    def update(self, arm: int, context: List[float], reward: float) -> None:
        """Update the bandit with context and reward.
        
        Args:
            arm: Index of the arm that was pulled
            context: Context vector
            reward: Reward received
        """
        # Simplified update (placeholder implementation)
        pass


def main():
    """Test the UCB bandit."""
    # Test UCBBandit
    bandit = UCBBandit()
    print("UCB bandit initialized successfully")
    print(f"Available arms: {bandit.arms}")
    
    # Test arm selection
    selected_arm = bandit.select_arm()
    print(f"Selected arm: {selected_arm}")
    
    # Test reward update
    bandit.update(selected_arm, 0.8)
    print(f"Updated arm {selected_arm} with reward 0.8")
    
    # Test suggest_arm
    suggested_arm = bandit.suggest_arm()
    print(f"Suggested arm: {suggested_arm}")
    
    # Test UCB values
    ucb_values = bandit.get_ucb_values()
    print(f"UCB values: {ucb_values}")
    
    # Test arm statistics
    stats = bandit.get_arm_stats()
    print(f"Arm statistics: {stats}")
    
    # Test best arm
    best_arm = bandit.get_best_arm()
    print(f"Best arm: {best_arm}")
    
    # Test ContextualUCB
    contextual_bandit = ContextualUCB(context_dim=3, num_arms=5)
    print("Contextual UCB bandit initialized successfully")


if __name__ == "__main__":
    main()
