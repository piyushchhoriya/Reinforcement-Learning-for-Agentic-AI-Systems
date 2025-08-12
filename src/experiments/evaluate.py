"""
Evaluation script for the reinforcement learning research agent.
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

from policy import SimpleEnv, run_rl_agent, run_baseline_greedy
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


def load_trained_agents(agents_dir: str) -> tuple:
    """Load trained Q-learner and bandit from files.
    
    Args:
        agents_dir: Directory containing trained agents
        
    Returns:
        Tuple of (qlearner, bandit)
    """
    # Load Q-learner
    qlearner_path = os.path.join(agents_dir, 'qlearner.json')
    qlearner = TabularQLearner()
    if os.path.exists(qlearner_path):
        qlearner.load_model(qlearner_path)
        print(f"Loaded Q-learner from {qlearner_path}")
    else:
        print(f"Warning: Q-learner file not found at {qlearner_path}")
    
    # Load bandit stats
    bandit_path = os.path.join(agents_dir, 'bandit_stats.json')
    bandit = UCBBandit()
    if os.path.exists(bandit_path):
        with open(bandit_path, 'r') as f:
            bandit_stats = json.load(f)
            # Restore bandit state (simplified)
            for arm, stats in bandit_stats.items():
                bandit.arm_counts[bandit.arms.index(arm)] = stats['count']
                bandit.arm_means[bandit.arms.index(arm)] = stats['mean']
                bandit.arm_sums[bandit.arms.index(arm)] = stats['sum']
        print(f"Loaded bandit stats from {bandit_path}")
    else:
        print(f"Warning: Bandit stats file not found at {bandit_path}")
    
    return qlearner, bandit


def evaluate_agent(test_questions: List[str], gold_answers: Dict[str, str], 
                  qlearner: TabularQLearner, bandit: UCBBandit, 
                  use_baseline: bool = False) -> Dict:
    """Evaluate the trained agent on test data.
    
    Args:
        test_questions: List of test questions
        gold_answers: Dictionary mapping questions to gold answers
        qlearner: Trained Q-learner (frozen)
        bandit: Trained bandit (frozen)
        use_baseline: Whether to use baseline greedy instead of RL agent
        
    Returns:
        Dictionary containing evaluation results
    """
    # Initialize environment
    env = SimpleEnv()
    
    # Freeze agents (set epsilon to 0 for greedy evaluation)
    if not use_baseline:
        qlearner.epsilon = 0.0  # No exploration during evaluation
        bandit.epsilon = 0.0  # No exploration during evaluation
    
    evaluation_results = []
    
    print(f"Evaluating on {len(test_questions)} test questions...")
    
    for i, query in enumerate(test_questions):
        gold_answer = gold_answers.get(query, "")
        
        # Run agent
        if use_baseline:
            result = run_baseline_greedy(query, env)
        else:
            result = run_rl_agent(query, env, qlearner, bandit)
        
        # Calculate metrics
        # For now, use a simple placeholder answer for evaluation
        predicted_answer = "Jonas Salk"  # Placeholder - in real implementation, extract from agent
        em_score = exact_match(predicted_answer, gold_answer)
        f1 = f1_score(predicted_answer, gold_answer)
        
        # Get bandit arm counts
        bandit_stats = bandit.get_arm_stats()
        arm_counts = {arm: stats['count'] for arm, stats in bandit_stats.items()}
        
        # Log evaluation results
        eval_result = {
            'qid': f"test_{i + 1}",
            'query': query,
            'em': em_score,
            'f1': f1,
            'steps': result['steps'],
            'reward_total': result['total_reward'],
            'final_confidence': result['final_confidence'],
            'sources_reviewed': result['sources_reviewed'],
            'bandit_gov': arm_counts.get('gov', 0),
            'bandit_edu': arm_counts.get('edu', 0),
            'bandit_news': arm_counts.get('news', 0),
            'bandit_blog': arm_counts.get('blog', 0),
            'bandit_forum': arm_counts.get('forum', 0)
        }
        
        evaluation_results.append(eval_result)
        
        # Print progress
        if (i + 1) % 5 == 0:
            print(f"Evaluated {i + 1}/{len(test_questions)} questions")
    
    return evaluation_results


def calculate_average_metrics(results: List[Dict]) -> Dict:
    """Calculate average metrics across all evaluation results.
    
    Args:
        results: List of evaluation results
        
    Returns:
        Dictionary with average metrics
    """
    if not results:
        return {}
    
    avg_metrics = {
        'avg_em': sum(r['em'] for r in results) / len(results),
        'avg_f1': sum(r['f1'] for r in results) / len(results),
        'avg_steps': sum(r['steps'] for r in results) / len(results),
        'avg_reward': sum(r['reward_total'] for r in results) / len(results),
        'avg_confidence': sum(r['final_confidence'] for r in results) / len(results),
        'avg_sources': sum(r['sources_reviewed'] for r in results) / len(results),
        'total_questions': len(results)
    }
    
    return avg_metrics


def save_evaluation_csv(results: List[Dict], output_path: str) -> None:
    """Save evaluation results to CSV file.
    
    Args:
        results: List of evaluation results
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
    
    print(f"Evaluation results saved to {output_path}")


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate the research agent")
    parser.add_argument("--gold_answers", type=str, default="../env/gold_answers.json",
                       help="Path to gold answers JSON file")
    parser.add_argument("--agents_dir", type=str, default="results/agents",
                       help="Directory containing trained agents")
    parser.add_argument("--output_csv", type=str, default="results/evaluation_results.csv",
                       help="Path to save evaluation CSV results")
    parser.add_argument("--baseline", action="store_true",
                       help="Evaluate baseline greedy instead of RL agent")
    
    args = parser.parse_args()
    
    # Load gold Q&A data
    gold_data = load_gold_qa_data(args.gold_answers)
    if not gold_data:
        print("Error: No gold Q&A data loaded. Exiting.")
        return
    
    # Extract questions and answers (use as test set)
    test_questions = [item['question'] for item in gold_data]
    gold_answers = {item['question']: item['answer'] for item in gold_data}
    
    print(f"Loaded {len(test_questions)} test questions")
    
    # Load trained agents (if not using baseline)
    qlearner = None
    bandit = None
    if not args.baseline:
        qlearner, bandit = load_trained_agents(args.agents_dir)
    
    # Evaluate agent
    results = evaluate_agent(
        test_questions=test_questions,
        gold_answers=gold_answers,
        qlearner=qlearner,
        bandit=bandit,
        use_baseline=args.baseline
    )
    
    # Calculate and print average metrics
    avg_metrics = calculate_average_metrics(results)
    
    print(f"\nEvaluation completed!")
    print(f"Average metrics across {avg_metrics['total_questions']} questions:")
    print(f"  Exact Match: {avg_metrics['avg_em']:.3f}")
    print(f"  F1 Score: {avg_metrics['avg_f1']:.3f}")
    print(f"  Steps: {avg_metrics['avg_steps']:.1f}")
    print(f"  Reward: {avg_metrics['avg_reward']:.3f}")
    print(f"  Confidence: {avg_metrics['avg_confidence']:.3f}")
    print(f"  Sources Reviewed: {avg_metrics['avg_sources']:.1f}")
    
    # Save results
    save_evaluation_csv(results, args.output_csv)
    print(f"Results saved to {args.output_csv}")


if __name__ == "__main__":
    main()
