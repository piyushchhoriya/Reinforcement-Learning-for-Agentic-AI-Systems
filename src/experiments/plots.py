"""
Plotting utilities for the reinforcement learning research agent.
"""

import argparse
import json
import os
import csv
from typing import Dict, List, Optional, Tuple


def load_training_csv(csv_path: str) -> List[Dict]:
    """Load training results from CSV file.
    
    Args:
        csv_path: Path to training CSV file
        
    Returns:
        List of training results dictionaries
    """
    results = []
    try:
        with open(csv_path, 'r', newline='') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                # Convert string values to appropriate types
                row['episode'] = int(row['episode'])
                row['em'] = float(row['em'])
                row['f1'] = float(row['f1'])
                row['steps'] = int(row['steps'])
                row['reward_total'] = float(row['reward_total'])
                row['final_confidence'] = float(row['final_confidence'])
                row['sources_reviewed'] = int(row['sources_reviewed'])
                row['qlearner_epsilon'] = float(row['qlearner_epsilon'])
                # Convert bandit arm counts to integers
                row['bandit_gov'] = int(row.get('bandit_gov', 0))
                row['bandit_edu'] = int(row.get('bandit_edu', 0))
                row['bandit_news'] = int(row.get('bandit_news', 0))
                row['bandit_blog'] = int(row.get('bandit_blog', 0))
                row['bandit_forum'] = int(row.get('bandit_forum', 0))
                results.append(row)
    except FileNotFoundError:
        print(f"Warning: Training CSV file not found at {csv_path}")
        return []
    
    return results


def calculate_moving_average(data: List[float], window_size: int = 10) -> List[float]:
    """Calculate moving average of data.
    
    Args:
        data: List of values
        window_size: Size of moving average window
        
    Returns:
        List of moving average values
    """
    if len(data) < window_size:
        return data
    
    moving_avg = []
    for i in range(len(data)):
        start_idx = max(0, i - window_size + 1)
        window_data = data[start_idx:i + 1]
        moving_avg.append(sum(window_data) / len(window_data))
    
    return moving_avg


def plot_learning_curves(results: List[Dict], output_dir: str) -> None:
    """Plot learning curves: EM/F1 over episodes, steps over episodes.
    
    Args:
        results: List of training results
        output_dir: Directory to save plots
    """
    if not results:
        print("No results to plot")
        return
    
    # Extract data
    episodes = [r['episode'] for r in results]
    em_scores = [r['em'] for r in results]
    f1_scores = [r['f1'] for r in results]
    steps = [r['steps'] for r in results]
    rewards = [r['reward_total'] for r in results]
    epsilon_values = [r['qlearner_epsilon'] for r in results]
    
    # Calculate moving averages
    em_moving_avg = calculate_moving_average(em_scores, window_size=10)
    f1_moving_avg = calculate_moving_average(f1_scores, window_size=10)
    steps_moving_avg = calculate_moving_average(steps, window_size=10)
    rewards_moving_avg = calculate_moving_average(rewards, window_size=10)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate text-based plots (ASCII art)
    print("\n" + "="*60)
    print("LEARNING CURVES")
    print("="*60)
    
    # Plot EM/F1 over episodes
    print("\nEM and F1 Scores over Episodes:")
    print("-" * 40)
    print("Episode | EM Score | F1 Score | EM (MA) | F1 (MA)")
    print("-" * 40)
    
    for i in range(0, len(episodes), max(1, len(episodes) // 20)):  # Show every 5% of episodes
        ep = episodes[i]
        em = em_scores[i]
        f1 = f1_scores[i]
        em_ma = em_moving_avg[i]
        f1_ma = f1_moving_avg[i]
        print(f"{ep:7d} | {em:8.3f} | {f1:8.3f} | {em_ma:7.3f} | {f1_ma:7.3f}")
    
    # Plot steps over episodes
    print("\nSteps over Episodes:")
    print("-" * 30)
    print("Episode | Steps | Steps (MA)")
    print("-" * 30)
    
    for i in range(0, len(episodes), max(1, len(episodes) // 20)):
        ep = episodes[i]
        step = steps[i]
        step_ma = steps_moving_avg[i]
        print(f"{ep:7d} | {step:5d} | {step_ma:10.1f}")
    
    # Plot rewards over episodes
    print("\nRewards over Episodes:")
    print("-" * 30)
    print("Episode | Reward | Reward (MA)")
    print("-" * 30)
    
    for i in range(0, len(episodes), max(1, len(episodes) // 20)):
        ep = episodes[i]
        reward = rewards[i]
        reward_ma = rewards_moving_avg[i]
        print(f"{ep:7d} | {reward:6.3f} | {reward_ma:11.3f}")
    
    # Plot epsilon decay
    print("\nEpsilon Decay over Episodes:")
    print("-" * 30)
    print("Episode | Epsilon")
    print("-" * 30)
    
    for i in range(0, len(episodes), max(1, len(episodes) // 20)):
        ep = episodes[i]
        eps = epsilon_values[i]
        print(f"{ep:7d} | {eps:7.3f}")
    
    # Save summary statistics
    summary_path = os.path.join(output_dir, 'learning_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("LEARNING CURVE SUMMARY\n")
        f.write("=" * 30 + "\n\n")
        
        # Overall statistics
        f.write(f"Total Episodes: {len(episodes)}\n")
        f.write(f"Final EM Score: {em_scores[-1]:.3f}\n")
        f.write(f"Final F1 Score: {f1_scores[-1]:.3f}\n")
        f.write(f"Final Steps: {steps[-1]}\n")
        f.write(f"Final Reward: {rewards[-1]:.3f}\n")
        f.write(f"Final Epsilon: {epsilon_values[-1]:.3f}\n\n")
        
        # Best performance
        best_em_episode = max(range(len(em_scores)), key=lambda i: em_scores[i])
        best_f1_episode = max(range(len(f1_scores)), key=lambda i: f1_scores[i])
        best_reward_episode = max(range(len(rewards)), key=lambda i: rewards[i])
        
        f.write(f"Best EM Score: {em_scores[best_em_episode]:.3f} (Episode {episodes[best_em_episode]})\n")
        f.write(f"Best F1 Score: {f1_scores[best_f1_episode]:.3f} (Episode {episodes[best_f1_episode]})\n")
        f.write(f"Best Reward: {rewards[best_reward_episode]:.3f} (Episode {episodes[best_reward_episode]})\n\n")
        
        # Moving averages
        f.write("Final Moving Averages (last 10 episodes):\n")
        f.write(f"  EM Score: {em_moving_avg[-1]:.3f}\n")
        f.write(f"  F1 Score: {f1_moving_avg[-1]:.3f}\n")
        f.write(f"  Steps: {steps_moving_avg[-1]:.1f}\n")
        f.write(f"  Reward: {rewards_moving_avg[-1]:.3f}\n")
    
    print(f"\nLearning summary saved to {summary_path}")
    
    # Save data for external plotting
    data_path = os.path.join(output_dir, 'learning_data.json')
    learning_data = {
        'episodes': episodes,
        'em_scores': em_scores,
        'f1_scores': f1_scores,
        'steps': steps,
        'rewards': rewards,
        'epsilon_values': epsilon_values,
        'em_moving_avg': em_moving_avg,
        'f1_moving_avg': f1_moving_avg,
        'steps_moving_avg': steps_moving_avg,
        'rewards_moving_avg': rewards_moving_avg
    }
    
    with open(data_path, 'w') as f:
        json.dump(learning_data, f, indent=2)
    
    print(f"Learning data saved to {data_path} (for external plotting tools)")


def plot_bandit_arm_usage(results: List[Dict], output_dir: str) -> None:
    """Plot bandit arm usage over episodes.
    
    Args:
        results: List of training results
        output_dir: Directory to save plots
    """
    if not results:
        return
    
    # Extract bandit arm counts
    episodes = [r['episode'] for r in results]
    gov_counts = [r['bandit_gov'] for r in results]
    edu_counts = [r['bandit_edu'] for r in results]
    news_counts = [r['bandit_news'] for r in results]
    blog_counts = [r['bandit_blog'] for r in results]
    forum_counts = [r['bandit_forum'] for r in results]
    
    print("\nBandit Arm Usage over Episodes:")
    print("-" * 50)
    print("Episode | Gov | Edu | News | Blog | Forum")
    print("-" * 50)
    
    for i in range(0, len(episodes), max(1, len(episodes) // 20)):
        ep = episodes[i]
        gov = gov_counts[i]
        edu = edu_counts[i]
        news = news_counts[i]
        blog = blog_counts[i]
        forum = forum_counts[i]
        print(f"{str(ep):7s} | {str(gov):3s} | {str(edu):3s} | {str(news):4s} | {str(blog):4s} | {str(forum):5s}")
    
    # Save bandit summary
    bandit_path = os.path.join(output_dir, 'bandit_summary.txt')
    with open(bandit_path, 'w') as f:
        f.write("BANDIT ARM USAGE SUMMARY\n")
        f.write("=" * 30 + "\n\n")
        
        f.write("Final Arm Counts:\n")
        f.write(f"  Gov: {gov_counts[-1]}\n")
        f.write(f"  Edu: {edu_counts[-1]}\n")
        f.write(f"  News: {news_counts[-1]}\n")
        f.write(f"  Blog: {blog_counts[-1]}\n")
        f.write(f"  Forum: {forum_counts[-1]}\n\n")
        
        total_pulls = sum([gov_counts[-1], edu_counts[-1], news_counts[-1], 
                          blog_counts[-1], forum_counts[-1]])
        if total_pulls > 0:
            f.write("Arm Usage Percentages:\n")
            f.write(f"  Gov: {gov_counts[-1]/total_pulls*100:.1f}%\n")
            f.write(f"  Edu: {edu_counts[-1]/total_pulls*100:.1f}%\n")
            f.write(f"  News: {news_counts[-1]/total_pulls*100:.1f}%\n")
            f.write(f"  Blog: {blog_counts[-1]/total_pulls*100:.1f}%\n")
            f.write(f"  Forum: {forum_counts[-1]/total_pulls*100:.1f}%\n")
    
    print(f"Bandit summary saved to {bandit_path}")


def main():
    """Main plotting function."""
    parser = argparse.ArgumentParser(description="Generate plots for experiment results")
    parser.add_argument("--training_csv", type=str, default="results/training_results.csv",
                       help="Path to training CSV file")
    parser.add_argument("--output", type=str, default="plots",
                       help="Directory to save plots")
    
    args = parser.parse_args()
    
    print("Loading training results...")
    results = load_training_csv(args.training_csv)
    
    if not results:
        print("Error: No training results loaded. Exiting.")
        return
    
    print(f"Loaded {len(results)} training episodes")
    
    # Generate plots
    plot_learning_curves(results, args.output)
    plot_bandit_arm_usage(results, args.output)
    
    print(f"\nAll plots and summaries saved to {args.output}")


if __name__ == "__main__":
    main()
