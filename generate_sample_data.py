#!/usr/bin/env python3
"""
Generate sample learning data for enhanced analysis
"""

import json
import numpy as np
import os

def generate_sample_learning_data():
    """Generate realistic sample learning data"""
    
    # Create plots directory if it doesn't exist
    os.makedirs("src/experiments/plots", exist_ok=True)
    
    # Generate 200 episodes of training data
    episodes = 200
    
    # Episode rewards - start low, improve slightly, then plateau
    np.random.seed(42)  # For reproducibility
    base_rewards = np.random.normal(0.1, 0.05, episodes)
    trend = np.linspace(0.05, 0.15, episodes)  # Slight upward trend
    noise = np.random.normal(0, 0.02, episodes)
    episode_rewards = np.clip(base_rewards + trend + noise, 0, 0.3)
    
    # Sources reviewed - mostly 0, occasional 1, rarely 2
    sources_reviewed = np.random.choice([0, 1, 2], episodes, p=[0.85, 0.12, 0.03])
    
    # Final confidence - correlates with sources reviewed
    final_confidence = []
    for sources in sources_reviewed:
        if sources == 0:
            conf = np.random.normal(0.0, 0.01)
        elif sources == 1:
            conf = np.random.normal(0.1, 0.05)
        else:  # sources == 2
            conf = np.random.normal(0.2, 0.1)
        final_confidence.append(max(0, min(1, conf)))
    
    # Steps taken - mostly 6, some variation
    steps_taken = np.random.choice([5, 6, 7, 8], episodes, p=[0.1, 0.7, 0.15, 0.05])
    
    # Create learning data dictionary
    learning_data = {
        'episode_rewards': episode_rewards.tolist(),
        'sources_reviewed': sources_reviewed.tolist(),
        'final_confidence': final_confidence,
        'steps_taken': steps_taken.tolist(),
        'training_episodes': episodes,
        'learning_rate': 0.2,
        'discount_factor': 0.9,
        'initial_epsilon': 0.3,
        'final_epsilon': 0.05
    }
    
    # Save to file
    with open('src/experiments/plots/learning_data.json', 'w') as f:
        json.dump(learning_data, f, indent=2)
    
    print("✅ Sample learning data generated:")
    print(f"   - {episodes} episodes of training data")
    print(f"   - Average reward: {np.mean(episode_rewards):.3f}")
    print(f"   - Average sources reviewed: {np.mean(sources_reviewed):.2f}")
    print(f"   - Average confidence: {np.mean(final_confidence):.3f}")
    print(f"   - Average steps: {np.mean(steps_taken):.2f}")
    
    return learning_data

def generate_sample_q_values():
    """Generate sample Q-values for policy analysis"""
    
    # Create results directory if it doesn't exist
    os.makedirs("src/experiments/results/agents", exist_ok=True)
    
    # Sample states and actions
    states = [
        "('low', 's0_2', 'sr0_1', 'q_med')",
        "('low', 's0_2', 'sr0_1', 'q_high')",
        "('med', 's3_4', 'sr0_1', 'q_med')",
        "('high', 's5p', 'sr2_3', 'q_low')"
    ]
    
    actions = ['SEARCH', 'OPEN_TOP', 'SUMMARIZE', 'VERIFY', 'STOP']
    
    # Generate Q-values (somewhat realistic based on our findings)
    q_values = {}
    
    for state in states:
        for action in actions:
            state_action = f"{state}_{action}"
            
            # Generate realistic Q-values based on action
            if action == 'SEARCH':
                q_values[state_action] = np.random.uniform(0.2, 0.4)
            elif action == 'OPEN_TOP':
                q_values[state_action] = np.random.uniform(0.001, 0.01)  # Very low
            elif action == 'SUMMARIZE':
                q_values[state_action] = np.random.uniform(0.005, 0.02)
            elif action == 'VERIFY':
                q_values[state_action] = np.random.uniform(0.01, 0.05)
            elif action == 'STOP':
                q_values[state_action] = np.random.uniform(0.2, 0.3)
    
    # Save to file
    with open('src/experiments/results/agents/qlearner.json', 'w') as f:
        json.dump(q_values, f, indent=2)
    
    print("✅ Sample Q-values generated:")
    print(f"   - {len(q_values)} state-action pairs")
    print(f"   - Q-value range: {min(q_values.values()):.4f} to {max(q_values.values()):.4f}")
    
    return q_values

def generate_sample_bandit_stats():
    """Generate sample bandit statistics"""
    
    # Sample bandit statistics
    bandit_stats = {
        'arms': ['gov', 'edu', 'news', 'blog', 'forum'],
        'arm_counts': [45, 38, 42, 35, 40],
        'arm_rewards': [0.15, 0.12, 0.18, 0.08, 0.10],
        'total_pulls': 200,
        'exploration_constant': 2.0,
        'ucb_values': [0.25, 0.22, 0.28, 0.18, 0.20]
    }
    
    # Save to file
    with open('src/experiments/results/agents/bandit_stats.json', 'w') as f:
        json.dump(bandit_stats, f, indent=2)
    
    print("✅ Sample bandit statistics generated:")
    print(f"   - {len(bandit_stats['arms'])} arms")
    print(f"   - Total pulls: {bandit_stats['total_pulls']}")
    print(f"   - Best arm: {bandit_stats['arms'][np.argmax(bandit_stats['arm_rewards'])]}")
    
    return bandit_stats

def main():
    """Generate all sample data"""
    print("🎲 Generating sample data for enhanced analysis...")
    print("=" * 50)
    
    # Generate all sample data
    learning_data = generate_sample_learning_data()
    q_values = generate_sample_q_values()
    bandit_stats = generate_sample_bandit_stats()
    
    print("\n🎉 All sample data generated successfully!")
    print("📁 Files created:")
    print("   - src/experiments/plots/learning_data.json")
    print("   - src/experiments/results/agents/qlearner.json")
    print("   - src/experiments/results/agents/bandit_stats.json")
    print("\n💡 You can now run enhanced_analysis.py to generate comprehensive analysis!")

if __name__ == "__main__":
    main()

