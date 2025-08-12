"""
Comprehensive testing framework for the Reinforcement Learning Agentic AI System.
Tests include unit tests, integration tests, and performance benchmarks.
"""

import sys
import os
import unittest
import json
import csv
import tempfile
import shutil
from typing import Dict, List, Tuple
import numpy as np

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.rl.qlearning import TabularQLearner
from src.rl.bandit_ucb import UCBBandit
from src.rl.state_encoder import encode_state
from src.agent.policy import SimpleEnv, run_baseline_greedy
from src.agent.controller import ResearchAgent


class TestQLearning(unittest.TestCase):
    """Test Q-Learning implementation."""
    
    def setUp(self):
        """Set up test environment."""
        self.qlearner = TabularQLearner(
            learning_rate=0.1,
            discount_factor=0.9,
            epsilon=0.1
        )
        
    def test_initialization(self):
        """Test Q-Learning initialization."""
        self.assertIsNotNone(self.qlearner)
        self.assertEqual(self.qlearner.learning_rate, 0.1)
        self.assertEqual(self.qlearner.discount_factor, 0.9)
        self.assertEqual(self.qlearner.epsilon, 0.1)
        
    def test_q_table_initialization(self):
        """Test Q-table is properly initialized."""
        state = ('low', 's0_2', 'sr0_1', 'q_low')
        action = 'SEARCH'
        
        # Q-table should be empty initially
        self.assertNotIn((state, action), self.qlearner.q_table)
        
        # After getting Q-value, should be initialized to 0
        q_value = self.qlearner.get_q_value(state, action)
        self.assertEqual(q_value, 0.0)
        
    def test_q_value_update(self):
        """Test Q-value update mechanism."""
        state = ('low', 's0_2', 'sr0_1', 'q_low')
        action = 'SEARCH'
        reward = 1.0
        next_state = ('med', 's3_4', 'sr0_1', 'q_low')
        
        # Initial Q-value
        initial_q = self.qlearner.get_q_value(state, action)
        
        # Update Q-value
        self.qlearner.update_q_value(state, action, reward, next_state)
        
        # Q-value should have changed
        updated_q = self.qlearner.get_q_value(state, action)
        self.assertNotEqual(initial_q, updated_q)
        self.assertGreater(updated_q, initial_q)  # Should increase with positive reward
        
    def test_action_selection(self):
        """Test action selection with epsilon-greedy policy."""
        state = ('low', 's0_2', 'sr0_1', 'q_low')
        actions = ['SEARCH', 'OPEN_TOP', 'SUMMARIZE', 'VERIFY', 'STOP']
        
        # Test that action selection returns valid actions
        for _ in range(100):
            action = self.qlearner.select_action(state, actions)
            self.assertIn(action, actions)
            
    def test_epsilon_decay(self):
        """Test epsilon decay mechanism."""
        initial_epsilon = self.qlearner.epsilon
        self.qlearner.decay_epsilon()
        self.assertLess(self.qlearner.epsilon, initial_epsilon)


class TestUCBBandit(unittest.TestCase):
    """Test UCB Bandit implementation."""
    
    def setUp(self):
        """Set up test environment."""
        self.bandit = UCBBandit(['gov', 'edu', 'news', 'blog', 'forum'])
        
    def test_initialization(self):
        """Test UCB Bandit initialization."""
        self.assertEqual(len(self.bandit.arms), 5)
        self.assertEqual(self.bandit.total_pulls, 0)
        
    def test_arm_selection(self):
        """Test arm selection mechanism."""
        # Initially all arms should have equal chance
        selections = []
        for _ in range(100):
            arm = self.bandit.select_arm()
            selections.append(arm)
            self.assertIn(arm, self.bandit.arms)
            
        # All arms should be selected at least once
        unique_selections = set(selections)
        self.assertEqual(len(unique_selections), 5)
        
    def test_reward_update(self):
        """Test reward update mechanism."""
        arm = 'gov'
        reward = 1.0
        
        # Update reward
        self.bandit.update(arm, reward)
        
        # Check that arm was pulled
        self.assertIn(arm, self.bandit.pulls)
        self.assertEqual(self.bandit.pulls[arm], 1)
        self.assertEqual(self.bandit.rewards[arm], 1.0)
        
    def test_ucb_calculation(self):
        """Test UCB value calculation."""
        # Pull each arm once with different rewards
        self.bandit.update('gov', 1.0)
        self.bandit.update('edu', 0.5)
        self.bandit.update('news', 0.8)
        self.bandit.update('blog', 0.3)
        self.bandit.update('forum', 0.6)
        
        # UCB values should be calculated correctly
        ucb_values = {}
        for arm in self.bandit.arms:
            ucb_values[arm] = self.bandit._calculate_ucb(arm)
            
        # All UCB values should be positive
        for ucb in ucb_values.values():
            self.assertGreater(ucb, 0)


class TestStateEncoder(unittest.TestCase):
    """Test state encoding functionality."""
    
    def test_confidence_encoding(self):
        """Test confidence level encoding."""
        # Test low confidence
        obs = {"confidence": 0.2, "steps": 0, "sources_reviewed": 0, "query": "test"}
        state = encode_state(obs)
        self.assertEqual(state[0], "low")
        
        # Test medium confidence
        obs = {"confidence": 0.5, "steps": 0, "sources_reviewed": 0, "query": "test"}
        state = encode_state(obs)
        self.assertEqual(state[0], "med")
        
        # Test high confidence
        obs = {"confidence": 0.8, "steps": 0, "sources_reviewed": 0, "query": "test"}
        state = encode_state(obs)
        self.assertEqual(state[0], "high")
        
    def test_steps_encoding(self):
        """Test steps encoding."""
        # Test s0_2 bin
        obs = {"confidence": 0.5, "steps": 2, "sources_reviewed": 0, "query": "test"}
        state = encode_state(obs)
        self.assertEqual(state[1], "s0_2")
        
        # Test s3_4 bin
        obs = {"confidence": 0.5, "steps": 4, "sources_reviewed": 0, "query": "test"}
        state = encode_state(obs)
        self.assertEqual(state[1], "s3_4")
        
        # Test s5p bin
        obs = {"confidence": 0.5, "steps": 6, "sources_reviewed": 0, "query": "test"}
        state = encode_state(obs)
        self.assertEqual(state[1], "s5p")
        
    def test_sources_encoding(self):
        """Test sources reviewed encoding."""
        # Test sr0_1 bin
        obs = {"confidence": 0.5, "steps": 0, "sources_reviewed": 1, "query": "test"}
        state = encode_state(obs)
        self.assertEqual(state[2], "sr0_1")
        
        # Test sr2_3 bin
        obs = {"confidence": 0.5, "steps": 0, "sources_reviewed": 3, "query": "test"}
        state = encode_state(obs)
        self.assertEqual(state[2], "sr2_3")
        
        # Test sr4p bin
        obs = {"confidence": 0.5, "steps": 0, "sources_reviewed": 5, "query": "test"}
        state = encode_state(obs)
        self.assertEqual(state[2], "sr4p")
        
    def test_query_complexity_encoding(self):
        """Test query complexity encoding."""
        # Test short query
        obs = {"confidence": 0.5, "steps": 0, "sources_reviewed": 0, "query": "short"}
        state = encode_state(obs)
        self.assertIn(state[3], ["q_low", "q_med", "q_high"])
        
        # Test long query
        obs = {"confidence": 0.5, "steps": 0, "sources_reviewed": 0, "query": "This is a very long query with many words to test complexity encoding"}
        state = encode_state(obs)
        self.assertIn(state[3], ["q_low", "q_med", "q_high"])


class TestEnvironment(unittest.TestCase):
    """Test environment functionality."""
    
    def setUp(self):
        """Set up test environment."""
        self.env = SimpleEnv()
        
    def test_environment_reset(self):
        """Test environment reset."""
        obs = self.env.reset()
        self.assertIsInstance(obs, dict)
        self.assertIn('query', obs)
        self.assertIn('confidence', obs)
        self.assertIn('steps', obs)
        self.assertIn('sources_reviewed', obs)
        
    def test_environment_step(self):
        """Test environment step."""
        obs = self.env.reset()
        action = 'SEARCH'
        
        next_obs, reward, done, info = self.env.step(action)
        
        self.assertIsInstance(next_obs, dict)
        self.assertIsInstance(reward, (int, float))
        self.assertIsInstance(done, bool)
        self.assertIsInstance(info, dict)
        
    def test_action_space(self):
        """Test action space."""
        valid_actions = ['SEARCH', 'OPEN_TOP', 'SUMMARIZE', 'VERIFY', 'STOP']
        for action in valid_actions:
            obs = self.env.reset()
            next_obs, reward, done, info = self.env.step(action)
            # Should not crash
            self.assertIsInstance(reward, (int, float))


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete system."""
    
    def setUp(self):
        """Set up test environment."""
        self.env = SimpleEnv()
        self.agent = ResearchAgent()
        
    def test_agent_initialization(self):
        """Test agent initialization."""
        self.assertIsNotNone(self.agent.qlearner)
        self.assertIsNotNone(self.agent.bandit)
        
    def test_complete_episode(self):
        """Test complete episode execution."""
        obs = self.env.reset()
        total_reward = 0
        steps = 0
        max_steps = 10
        
        while steps < max_steps:
            action = self.agent.select_action(obs)
            next_obs, reward, done, info = self.env.step(action)
            
            # Update agent
            self.agent.update(obs, action, reward, next_obs)
            
            total_reward += reward
            obs = next_obs
            steps += 1
            
            if done:
                break
                
        # Should complete without crashing
        self.assertGreaterEqual(steps, 1)
        self.assertIsInstance(total_reward, (int, float))


class TestPerformance(unittest.TestCase):
    """Performance and benchmark tests."""
    
    def test_training_performance(self):
        """Test training performance over multiple episodes."""
        env = SimpleEnv()
        agent = ResearchAgent()
        
        episode_rewards = []
        episode_lengths = []
        
        # Run 10 episodes
        for episode in range(10):
            obs = env.reset()
            total_reward = 0
            steps = 0
            max_steps = 20
            
            while steps < max_steps:
                action = agent.select_action(obs)
                next_obs, reward, done, info = env.step(action)
                
                agent.update(obs, action, reward, next_obs)
                
                total_reward += reward
                obs = next_obs
                steps += 1
                
                if done:
                    break
                    
            episode_rewards.append(total_reward)
            episode_lengths.append(steps)
            
        # Performance assertions
        self.assertEqual(len(episode_rewards), 10)
        self.assertEqual(len(episode_lengths), 10)
        
        # All episodes should complete
        for length in episode_lengths:
            self.assertGreater(length, 0)
            
    def test_memory_usage(self):
        """Test memory usage doesn't grow excessively."""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss
        
        # Run many episodes
        env = SimpleEnv()
        agent = ResearchAgent()
        
        for episode in range(50):
            obs = env.reset()
            steps = 0
            while steps < 10:
                action = agent.select_action(obs)
                next_obs, reward, done, info = env.step(action)
                agent.update(obs, action, reward, next_obs)
                obs = next_obs
                steps += 1
                if done:
                    break
                    
        final_memory = process.memory_info().rss
        memory_increase = final_memory - initial_memory
        
        # Memory increase should be reasonable (less than 100MB)
        self.assertLess(memory_increase, 100 * 1024 * 1024)


class TestBaselineComparison(unittest.TestCase):
    """Test baseline agent comparison."""
    
    def test_baseline_agent(self):
        """Test baseline agent functionality."""
        env = SimpleEnv()
        query = "Who invented the polio vaccine?"
        
        result = run_baseline_greedy(query, env)
        
        self.assertIsInstance(result, dict)
        self.assertIn('final_confidence', result)
        self.assertIn('sources_reviewed', result)
        self.assertIn('total_reward', result)
        self.assertIn('steps', result)
        
    def test_baseline_vs_rl_performance(self):
        """Compare baseline vs RL agent performance."""
        env = SimpleEnv()
        query = "Who invented the polio vaccine?"
        
        # Run baseline
        baseline_result = run_baseline_greedy(query, env)
        
        # Run RL agent
        env.reset()  # Reset for RL agent
        agent = ResearchAgent()
        obs = env.reset()
        
        total_reward = 0
        steps = 0
        max_steps = 20
        
        while steps < max_steps:
            action = agent.select_action(obs)
            next_obs, reward, done, info = env.step(action)
            agent.update(obs, action, reward, next_obs)
            total_reward += reward
            obs = next_obs
            steps += 1
            if done:
                break
                
        rl_result = {
            'final_confidence': obs['confidence'],
            'sources_reviewed': obs['sources_reviewed'],
            'total_reward': total_reward,
            'steps': steps
        }
        
        # Both should complete successfully
        self.assertIsInstance(baseline_result['total_reward'], (int, float))
        self.assertIsInstance(rl_result['total_reward'], (int, float))


def run_comprehensive_tests():
    """Run all comprehensive tests."""
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test classes
    test_classes = [
        TestQLearning,
        TestUCBBandit,
        TestStateEncoder,
        TestEnvironment,
        TestIntegration,
        TestPerformance,
        TestBaselineComparison
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Generate test report
    generate_test_report(result)
    
    return result.wasSuccessful()


def generate_test_report(result):
    """Generate a comprehensive test report."""
    report = {
        'total_tests': result.testsRun,
        'failures': len(result.failures),
        'errors': len(result.errors),
        'success_rate': (result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100,
        'failures_details': [str(failure) for failure in result.failures],
        'errors_details': [str(error) for error in result.errors]
    }
    
    # Save report
    with open('test_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\nTest Report:")
    print(f"Total Tests: {report['total_tests']}")
    print(f"Failures: {report['failures']}")
    print(f"Errors: {report['errors']}")
    print(f"Success Rate: {report['success_rate']:.1f}%")


if __name__ == '__main__':
    success = run_comprehensive_tests()
    sys.exit(0 if success else 1)
