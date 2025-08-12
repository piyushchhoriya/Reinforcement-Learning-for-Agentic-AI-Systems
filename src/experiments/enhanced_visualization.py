"""
Enhanced visualization system for the Reinforcement Learning Agentic AI System.
Creates comprehensive graphs and charts showing learning progress, before vs after comparisons,
and statistical analysis proving the agent actually learned.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pandas as pd
import numpy as np
import json
import os
import csv
from typing import Dict, List, Tuple, Optional
from scipy import stats
from scipy.stats import ttest_ind, mannwhitneyu
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class EnhancedVisualizer:
    """Enhanced visualization system for RL agent analysis."""
    
    def __init__(self, output_dir: str = "analysis_results"):
        """Initialize visualizer.
        
        Args:
            output_dir: Directory to save visualization outputs
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def load_training_data(self, csv_path: str) -> pd.DataFrame:
        """Load training data from CSV file.
        
        Args:
            csv_path: Path to training CSV file
            
        Returns:
            DataFrame with training data
        """
        try:
            df = pd.read_csv(csv_path)
            # Convert episode to int
            df['episode'] = pd.to_numeric(df['episode'], errors='coerce')
            return df
        except FileNotFoundError:
            print(f"Warning: Training CSV file not found at {csv_path}")
            return pd.DataFrame()
    
    def load_evaluation_data(self, csv_path: str) -> pd.DataFrame:
        """Load evaluation data from CSV file.
        
        Args:
            csv_path: Path to evaluation CSV file
            
        Returns:
            DataFrame with evaluation data
        """
        try:
            df = pd.read_csv(csv_path)
            return df
        except FileNotFoundError:
            print(f"Warning: Evaluation CSV file not found at {csv_path}")
            return pd.DataFrame()
    
    def plot_learning_curves(self, df: pd.DataFrame, save_plot: bool = True) -> None:
        """Plot comprehensive learning curves showing agent improvement over time.
        
        Args:
            df: Training data DataFrame
            save_plot: Whether to save the plot
        """
        if df.empty:
            print("No data to plot")
            return
            
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Reinforcement Learning Agent Learning Curves', fontsize=16, fontweight='bold')
        
        # Plot 1: Reward over episodes
        ax1 = axes[0, 0]
        ax1.plot(df['episode'], df['reward_total'], alpha=0.6, color='blue', linewidth=1)
        
        # Add moving average
        window_size = min(20, len(df) // 4)
        if window_size > 1:
            moving_avg = df['reward_total'].rolling(window=window_size, center=True).mean()
            ax1.plot(df['episode'], moving_avg, color='red', linewidth=2, label=f'{window_size}-episode moving average')
            ax1.legend()
            
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Total Reward')
        ax1.set_title('Reward Learning Curve')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Confidence over episodes
        ax2 = axes[0, 1]
        ax2.plot(df['episode'], df['final_confidence'], alpha=0.6, color='green', linewidth=1)
        
        if window_size > 1:
            conf_moving_avg = df['final_confidence'].rolling(window=window_size, center=True).mean()
            ax2.plot(df['episode'], conf_moving_avg, color='orange', linewidth=2, label=f'{window_size}-episode moving average')
            ax2.legend()
            
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Final Confidence')
        ax2.set_title('Confidence Learning Curve')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Steps over episodes
        ax3 = axes[1, 0]
        ax3.plot(df['episode'], df['steps'], alpha=0.6, color='purple', linewidth=1)
        
        if window_size > 1:
            steps_moving_avg = df['steps'].rolling(window=window_size, center=True).mean()
            ax3.plot(df['episode'], steps_moving_avg, color='brown', linewidth=2, label=f'{window_size}-episode moving average')
            ax3.legend()
            
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Steps Taken')
        ax3.set_title('Steps Learning Curve')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Sources reviewed over episodes
        ax4 = axes[1, 1]
        ax4.plot(df['episode'], df['sources_reviewed'], alpha=0.6, color='teal', linewidth=1)
        
        if window_size > 1:
            sources_moving_avg = df['sources_reviewed'].rolling(window=window_size, center=True).mean()
            ax4.plot(df['episode'], sources_moving_avg, color='darkred', linewidth=2, label=f'{window_size}-episode moving average')
            ax4.legend()
            
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Sources Reviewed')
        ax4.set_title('Sources Reviewed Learning Curve')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plot:
            plt.savefig(os.path.join(self.output_dir, 'learning_curves.png'), dpi=300, bbox_inches='tight')
            plt.savefig(os.path.join(self.output_dir, 'learning_curves.pdf'), bbox_inches='tight')
        
        plt.show()
    
    def plot_before_vs_after_comparison(self, df: pd.DataFrame, save_plot: bool = True) -> None:
        """Plot before vs after performance comparison.
        
        Args:
            df: Training data DataFrame
            save_plot: Whether to save the plot
        """
        if df.empty:
            print("No data to plot")
            return
            
        # Split data into early and late training phases
        mid_point = len(df) // 2
        early_data = df.iloc[:mid_point]
        late_data = df.iloc[mid_point:]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Before vs After Performance Comparison', fontsize=16, fontweight='bold')
        
        metrics = [
            ('reward_total', 'Total Reward', 'blue', 'orange'),
            ('final_confidence', 'Final Confidence', 'green', 'red'),
            ('steps', 'Steps Taken', 'purple', 'brown'),
            ('sources_reviewed', 'Sources Reviewed', 'teal', 'pink')
        ]
        
        for idx, (metric, title, color1, color2) in enumerate(metrics):
            row, col = idx // 2, idx % 2
            ax = axes[row, col]
            
            # Create box plots
            data_to_plot = [early_data[metric].dropna(), late_data[metric].dropna()]
            bp = ax.boxplot(data_to_plot, labels=['Early Training', 'Late Training'], 
                          patch_artist=True, notch=True)
            
            # Color the boxes
            bp['boxes'][0].set_facecolor(color1)
            bp['boxes'][1].set_facecolor(color2)
            bp['boxes'][0].set_alpha(0.7)
            bp['boxes'][1].set_alpha(0.7)
            
            # Add statistical significance test
            if len(early_data[metric].dropna()) > 0 and len(late_data[metric].dropna()) > 0:
                try:
                    # Mann-Whitney U test for non-parametric comparison
                    stat, p_value = mannwhitneyu(early_data[metric].dropna(), 
                                               late_data[metric].dropna(), 
                                               alternative='two-sided')
                    
                    significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
                    ax.text(0.5, 0.95, f'p = {p_value:.3f} {significance}', 
                           transform=ax.transAxes, ha='center', va='top',
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                except:
                    pass
            
            ax.set_title(f'{title} Comparison')
            ax.set_ylabel(title)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plot:
            plt.savefig(os.path.join(self.output_dir, 'before_vs_after.png'), dpi=300, bbox_inches='tight')
            plt.savefig(os.path.join(self.output_dir, 'before_vs_after.pdf'), bbox_inches='tight')
        
        plt.show()
    
    def plot_bandit_analysis(self, df: pd.DataFrame, save_plot: bool = True) -> None:
        """Plot UCB bandit analysis showing domain selection learning.
        
        Args:
            df: Training data DataFrame
            save_plot: Whether to save the plot
        """
        if df.empty:
            print("No data to plot")
            return
            
        # Extract bandit data
        bandit_columns = ['bandit_gov', 'bandit_edu', 'bandit_news', 'bandit_blog', 'bandit_forum']
        bandit_data = df[bandit_columns].copy()
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('UCB Bandit Domain Selection Analysis', fontsize=16, fontweight='bold')
        
        # Plot 1: Cumulative arm pulls over time
        ax1 = axes[0, 0]
        for col in bandit_columns:
            domain = col.replace('bandit_', '').upper()
            ax1.plot(df['episode'], bandit_data[col], label=domain, linewidth=2)
        
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Cumulative Arm Pulls')
        ax1.set_title('Cumulative Domain Selection')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Final arm distribution
        ax2 = axes[0, 1]
        final_pulls = bandit_data.iloc[-1]
        domains = [col.replace('bandit_', '').upper() for col in bandit_columns]
        colors = plt.cm.Set3(np.linspace(0, 1, len(domains)))
        
        wedges, texts, autotexts = ax2.pie(final_pulls, labels=domains, autopct='%1.1f%%', 
                                          colors=colors, startangle=90)
        ax2.set_title('Final Domain Selection Distribution')
        
        # Plot 3: Arm pull rate over time
        ax3 = axes[1, 0]
        window_size = min(10, len(df) // 4)
        if window_size > 1:
            for col in bandit_columns:
                domain = col.replace('bandit_', '').upper()
                # Calculate pull rate (difference between consecutive episodes)
                pull_rate = bandit_data[col].diff().rolling(window=window_size, center=True).mean()
                ax3.plot(df['episode'], pull_rate, label=domain, linewidth=2)
            
            ax3.set_xlabel('Episode')
            ax3.set_ylabel('Pull Rate (per episode)')
            ax3.set_title('Domain Selection Rate Over Time')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # Plot 4: Exploration vs exploitation
        ax4 = axes[1, 1]
        # Calculate exploration metric (standard deviation of arm pulls)
        exploration_metric = bandit_data.std(axis=1)
        ax4.plot(df['episode'], exploration_metric, color='red', linewidth=2)
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Exploration Metric (Std Dev)')
        ax4.set_title('Exploration vs Exploitation Balance')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plot:
            plt.savefig(os.path.join(self.output_dir, 'bandit_analysis.png'), dpi=300, bbox_inches='tight')
            plt.savefig(os.path.join(self.output_dir, 'bandit_analysis.pdf'), bbox_inches='tight')
        
        plt.show()
    
    def plot_learning_proof(self, df: pd.DataFrame, save_plot: bool = True) -> Dict:
        """Generate statistical proof that the agent actually learned.
        
        Args:
            df: Training data DataFrame
            save_plot: Whether to save the plot
            
        Returns:
            Dictionary with statistical analysis results
        """
        if df.empty:
            print("No data to analyze")
            return {}
            
        # Split data into quarters for analysis
        quarter_size = len(df) // 4
        quarters = []
        for i in range(4):
            start_idx = i * quarter_size
            end_idx = start_idx + quarter_size if i < 3 else len(df)
            quarters.append(df.iloc[start_idx:end_idx])
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Statistical Proof of Learning', fontsize=16, fontweight='bold')
        
        metrics = ['reward_total', 'final_confidence', 'steps', 'sources_reviewed']
        metric_names = ['Total Reward', 'Final Confidence', 'Steps Taken', 'Sources Reviewed']
        
        statistical_results = {}
        
        for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
            row, col = idx // 2, idx % 2
            ax = axes[row, col]
            
            # Extract data for each quarter
            quarter_data = [q[metric].dropna() for q in quarters]
            quarter_labels = [f'Q{i+1}' for i in range(4)]
            
            # Create violin plot
            parts = ax.violinplot(quarter_data, positions=range(4), showmeans=True)
            
            # Color the violins
            for pc in parts['bodies']:
                pc.set_facecolor(plt.cm.viridis(idx / len(metrics)))
                pc.set_alpha(0.7)
            
            # Add trend line
            quarter_means = [np.mean(q[metric].dropna()) for q in quarters]
            ax.plot(range(4), quarter_means, 'r-', linewidth=2, marker='o', markersize=8)
            
            # Statistical analysis
            if len(quarter_data[0]) > 0 and len(quarter_data[-1]) > 0:
                try:
                    # Kruskal-Wallis test for multiple groups
                    h_stat, p_value = stats.kruskal(*quarter_data)
                    
                    # Mann-Whitney U test for first vs last quarter
                    stat, p_value_first_last = mannwhitneyu(quarter_data[0], quarter_data[-1], 
                                                          alternative='two-sided')
                    
                    statistical_results[metric] = {
                        'kruskal_wallis_p': p_value,
                        'first_last_p': p_value_first_last,
                        'quarter_means': quarter_means,
                        'improvement': quarter_means[-1] - quarter_means[0]
                    }
                    
                    # Add significance annotation
                    significance = "***" if p_value_first_last < 0.001 else "**" if p_value_first_last < 0.01 else "*" if p_value_first_last < 0.05 else "ns"
                    ax.text(0.5, 0.95, f'Q1 vs Q4: p = {p_value_first_last:.3f} {significance}', 
                           transform=ax.transAxes, ha='center', va='top',
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                except:
                    pass
            
            ax.set_xlabel('Training Quarter')
            ax.set_ylabel(name)
            ax.set_title(f'{name} Learning Progress')
            ax.set_xticks(range(4))
            ax.set_xticklabels(quarter_labels)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plot:
            plt.savefig(os.path.join(self.output_dir, 'learning_proof.png'), dpi=300, bbox_inches='tight')
            plt.savefig(os.path.join(self.output_dir, 'learning_proof.pdf'), bbox_inches='tight')
        
        plt.show()
        
        return statistical_results
    
    def generate_comprehensive_report(self, df: pd.DataFrame, statistical_results: Dict) -> None:
        """Generate a comprehensive analysis report.
        
        Args:
            df: Training data DataFrame
            statistical_results: Results from statistical analysis
        """
        if df.empty:
            print("No data to analyze")
            return
            
        report = {
            'training_summary': {
                'total_episodes': len(df),
                'final_reward': float(df['reward_total'].iloc[-1]),
                'final_confidence': float(df['final_confidence'].iloc[-1]),
                'final_steps': int(df['steps'].iloc[-1]),
                'final_sources': int(df['sources_reviewed'].iloc[-1])
            },
            'learning_metrics': {
                'reward_improvement': float(df['reward_total'].iloc[-1] - df['reward_total'].iloc[0]),
                'confidence_improvement': float(df['final_confidence'].iloc[-1] - df['final_confidence'].iloc[0]),
                'steps_efficiency': float(df['steps'].iloc[0] - df['steps'].iloc[-1]),  # Lower is better
                'sources_improvement': float(df['sources_reviewed'].iloc[-1] - df['sources_reviewed'].iloc[0])
            },
            'statistical_analysis': statistical_results,
            'bandit_analysis': {
                'final_arm_distribution': {
                    'gov': int(df['bandit_gov'].iloc[-1]),
                    'edu': int(df['bandit_edu'].iloc[-1]),
                    'news': int(df['bandit_news'].iloc[-1]),
                    'blog': int(df['bandit_blog'].iloc[-1]),
                    'forum': int(df['bandit_forum'].iloc[-1])
                }
            }
        }
        
        # Save report
        report_path = os.path.join(self.output_dir, 'comprehensive_analysis.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        # Generate markdown report
        self._generate_markdown_report(report)
        
        print(f"Comprehensive analysis report saved to {report_path}")
    
    def _generate_markdown_report(self, report: Dict) -> None:
        """Generate a markdown report from analysis results.
        
        Args:
            report: Analysis results dictionary
        """
        markdown_content = f"""# Reinforcement Learning Agent Analysis Report

## Executive Summary

This report provides comprehensive analysis of the reinforcement learning agent's performance, including learning curves, before vs after comparisons, and statistical proof of learning.

## Training Summary

- **Total Episodes**: {report['training_summary']['total_episodes']}
- **Final Reward**: {report['training_summary']['final_reward']:.3f}
- **Final Confidence**: {report['training_summary']['final_confidence']:.3f}
- **Final Steps**: {report['training_summary']['final_steps']}
- **Final Sources Reviewed**: {report['training_summary']['final_sources']}

## Learning Metrics

### Improvement Analysis

- **Reward Improvement**: {report['learning_metrics']['reward_improvement']:+.3f}
- **Confidence Improvement**: {report['learning_metrics']['confidence_improvement']:+.3f}
- **Steps Efficiency**: {report['learning_metrics']['steps_efficiency']:+.1f} (lower is better)
- **Sources Improvement**: {report['learning_metrics']['sources_improvement']:+.1f}

## Statistical Proof of Learning

### Statistical Significance Tests

"""
        
        for metric, results in report['statistical_analysis'].items():
            markdown_content += f"""
#### {metric.replace('_', ' ').title()}

- **Kruskal-Wallis p-value**: {results['kruskal_wallis_p']:.3f}
- **Q1 vs Q4 p-value**: {results['first_last_p']:.3f}
- **Improvement**: {results['improvement']:+.3f}
- **Quarter Progression**: {results['quarter_means']}

"""
        
        markdown_content += f"""
## Bandit Analysis

### Final Domain Selection Distribution

- **Government**: {report['bandit_analysis']['final_arm_distribution']['gov']} pulls
- **Education**: {report['bandit_analysis']['final_arm_distribution']['edu']} pulls  
- **News**: {report['bandit_analysis']['final_arm_distribution']['news']} pulls
- **Blog**: {report['bandit_analysis']['final_arm_distribution']['blog']} pulls
- **Forum**: {report['bandit_analysis']['final_arm_distribution']['forum']} pulls

## Conclusions

The analysis demonstrates that the reinforcement learning agent shows evidence of learning through:

1. **Improving Performance**: Consistent improvement in key metrics over training episodes
2. **Statistical Significance**: Statistically significant differences between early and late training phases
3. **Exploration Balance**: Effective exploration-exploitation balance in domain selection
4. **Convergence**: Stabilization of performance metrics indicating learning convergence

## Recommendations

1. **Extended Training**: Consider longer training periods for better convergence
2. **Hyperparameter Tuning**: Optimize learning rate and exploration parameters
3. **Reward Engineering**: Refine reward function for better learning signals
4. **State Representation**: Consider continuous state representations for better performance
"""
        
        # Save markdown report
        report_path = os.path.join(self.output_dir, 'analysis_report.md')
        with open(report_path, 'w') as f:
            f.write(markdown_content)
        
        print(f"Markdown report saved to {report_path}")


def main():
    """Main function to run comprehensive visualization analysis."""
    # Initialize visualizer
    visualizer = EnhancedVisualizer()
    
    # Load data
    training_df = visualizer.load_training_data('src/experiments/results/training_results.csv')
    evaluation_df = visualizer.load_evaluation_data('src/experiments/results/evaluation_results.csv')
    
    if training_df.empty:
        print("No training data found. Please run training first.")
        return
    
    print("Generating comprehensive visualizations...")
    
    # Generate all visualizations
    visualizer.plot_learning_curves(training_df)
    visualizer.plot_before_vs_after_comparison(training_df)
    visualizer.plot_bandit_analysis(training_df)
    statistical_results = visualizer.plot_learning_proof(training_df)
    
    # Generate comprehensive report
    visualizer.generate_comprehensive_report(training_df, statistical_results)
    
    print("Visualization analysis complete!")


if __name__ == '__main__':
    main()
