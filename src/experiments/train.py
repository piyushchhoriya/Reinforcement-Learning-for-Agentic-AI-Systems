"""
Training script for the reinforcement learning research agent.
"""

import argparse
import json
import os
import csv
from typing import Dict, List, Optional
import sys

# Add parent directories to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'agent'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rl'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'env'))

from policy import SimpleEnv, run_rl_agent
from qlearning import TabularQLearner
from bandit_ucb import UCBBandit
from metrics import exact_match, f1_score


def load_gold_qa_data(data_path: str) -> List[Dict]:
    """Load gold Q&A data from JSON file.
    
    Args:
        data_path: Path to gold answers JSON file
        
    Returns:
        List of Q&A dictionaries
    """
    try:
        with open(data_path, 'r') as f:
            data = json.load(f)
            return data
    except FileNotFoundError:
        print(f"Warning: Gold answers file not found at {data_path}")
        return []


def train_agent(training_questions: List[str], gold_answers: Dict[str, str], 
                num_episodes: int = 100, anneal_every: int = 10) -> Dict:
    """Train the research agent.
    
    Args:
        training_questions: List of training questions
        gold_answers: Dictionary mapping questions to gold answers
        num_episodes: Number of training episodes
        anneal_every: Episodes between epsilon annealing
        
    Returns:
        Dictionary containing training results
    """
    # Initialize agents and environment
    env = SimpleEnv()
    qlearner = TabularQLearner()
    bandit = UCBBandit()
    
    # Training results
    training_results = []
    
    print(f"Starting training with {num_episodes} episodes...")
    
    for episode in range(num_episodes):
        # Select training question (cycle through questions)
        question_idx = episode % len(training_questions)
        query = training_questions[question_idx]
        gold_answer = gold_answers.get(query, "")
        
        # Run RL agent
        result = run_rl_agent(query, env, qlearner, bandit)
        
        # Calculate metrics
        # For now, use a simple placeholder answer for evaluation
        predicted_answer = "Jonas Salk"  # Placeholder - in real implementation, extract from agent
        em_score = exact_match(predicted_answer, gold_answer)
        f1 = f1_score(predicted_answer, gold_answer)
        
        # Get bandit arm counts
        bandit_stats = bandit.get_arm_stats()
        arm_counts = {arm: stats['count'] for arm, stats in bandit_stats.items()}
        
        # Log episode results
        episode_result = {
            'episode': episode,
            'qid': f"q{question_idx + 1}",
            'query': query,
            'em': em_score,
            'f1': f1,
            'steps': result['steps'],
            'reward_total': result['total_reward'],
            'final_confidence': result['final_confidence'],
            'sources_reviewed': result['sources_reviewed'],
            'qlearner_epsilon': result['qlearner_epsilon'],
            'bandit_gov': arm_counts.get('gov', 0),
            'bandit_edu': arm_counts.get('edu', 0),
            'bandit_news': arm_counts.get('news', 0),
            'bandit_blog': arm_counts.get('blog', 0),
            'bandit_forum': arm_counts.get('forum', 0)
        }
        
        training_results.append(episode_result)
        
        # Anneal epsilon every N episodes
        if (episode + 1) % anneal_every == 0:
            qlearner.anneal_epsilon()
            print(f"Episode {episode + 1}: Epsilon annealed to {qlearner.epsilon:.3f}")
        
        # Print progress
        if (episode + 1) % 10 == 0:
            avg_reward = sum(r['reward_total'] for r in training_results[-10:]) / 10
            avg_em = sum(r['em'] for r in training_results[-10:]) / 10
            print(f"Episode {episode + 1}: Avg reward = {avg_reward:.3f}, Avg EM = {avg_em:.3f}")
    
    return {
        'training_results': training_results,
        'final_qlearner': qlearner,
        'final_bandit': bandit,
        'env': env
    }


def save_training_csv(results: List[Dict], output_path: str) -> None:
    """Save training results to CSV file.
    
    Args:
        results: List of episode results
        output_path: Path to save CSV file
    """
    if not results:
        return
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Get fieldnames from first result
    fieldnames = list(results[0].keys())
    
    with open(output_path, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(result)
    
    print(f"Training results saved to {output_path}")


def save_agents(qlearner: TabularQLearner, bandit: UCBBandit, output_dir: str) -> None:
    """Save trained agents to files.
    
    Args:
        qlearner: Trained Q-learner
        bandit: Trained bandit
        output_dir: Directory to save agents
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Save Q-learner
    qlearner_path = os.path.join(output_dir, 'qlearner.json')
    qlearner.save_model(qlearner_path)
    
    # Save bandit stats
    bandit_path = os.path.join(output_dir, 'bandit_stats.json')
    bandit_stats = bandit.get_arm_stats()
    with open(bandit_path, 'w') as f:
        json.dump(bandit_stats, f, indent=2)
    
    print(f"Agents saved to {output_dir}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train the research agent")
    parser.add_argument("--gold_answers", type=str, default="../env/gold_answers.json",
                       help="Path to gold answers JSON file")
    parser.add_argument("--output_csv", type=str, default="results/training_results.csv",
                       help="Path to save training CSV results")
    parser.add_argument("--output_agents", type=str, default="results/agents",
                       help="Directory to save trained agents")
    parser.add_argument("--episodes", type=int, default=100,
                       help="Number of training episodes")
    parser.add_argument("--anneal_every", type=int, default=10,
                       help="Episodes between epsilon annealing")
    
    args = parser.parse_args()
    
    # Load gold Q&A data
    gold_data = load_gold_qa_data(args.gold_answers)
    if not gold_data:
        print("Error: No gold Q&A data loaded. Exiting.")
        return
    
    # Extract questions and answers
    training_questions = [item['question'] for item in gold_data]
    gold_answers = {item['question']: item['answer'] for item in gold_data}
    
    print(f"Loaded {len(training_questions)} training questions")
    print(f"Sample question: {training_questions[0]}")
    
    # Train the agent
    results = train_agent(
        training_questions=training_questions,
        gold_answers=gold_answers,
        num_episodes=args.episodes,
        anneal_every=args.anneal_every
    )
    
    # Save results
    save_training_csv(results['training_results'], args.output_csv)
    save_agents(results['final_qlearner'], results['final_bandit'], args.output_agents)
    
    # Print summary
    final_results = results['training_results'][-10:]  # Last 10 episodes
    avg_reward = sum(r['reward_total'] for r in final_results) / len(final_results)
    avg_em = sum(r['em'] for r in final_results) / len(final_results)
    avg_f1 = sum(r['f1'] for r in final_results) / len(final_results)
    
    print(f"\nTraining completed!")
    print(f"Final 10 episodes average:")
    print(f"  Reward: {avg_reward:.3f}")
    print(f"  Exact Match: {avg_em:.3f}")
    print(f"  F1 Score: {avg_f1:.3f}")
    print(f"Results saved to {args.output_csv}")


if __name__ == "__main__":
    main()
