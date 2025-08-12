"""
Main agent controller for the reinforcement learning research agent.
"""

from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import json
import os
import logging
import time
from datetime import datetime
from rl.qlearning import QLearningAgent, TabularQLearner
from rl.bandit_ucb import UCBBandit
from rl.state_encoder import StateEncoder, encode_state
from tools.web_search import WebSearch
from tools.summarize import Summarizer
from tools.verify import FactVerifier
from tools.quality_score import QualityScorer


class AgentController:
    """Main controller for the research agent with production-ready features."""
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize the agent controller.
        
        Args:
            config: Configuration dictionary for the agent
        """
        self.config = config or {}
        
        # Setup logging
        self._setup_logging()
        
        # Initialize tools with error handling
        try:
            self.web_search = WebSearch()
            self.summarizer = Summarizer()
            self.verifier = FactVerifier()
            self.quality_scorer = QualityScorer()
            self.logger.info("All tools initialized successfully")
        except Exception as e:
            self.logger.error(f"Failed to initialize tools: {e}")
            raise
        
        # Initialize RL components
        try:
            self.state_encoder = StateEncoder()
            self.q_agent = TabularQLearner()
            self.bandit = UCBBandit()
            self.logger.info("RL components initialized successfully")
        except Exception as e:
            self.logger.error(f"Failed to initialize RL components: {e}")
            raise
        
        # Agent state
        self.current_state = None
        self.action_history = []
        self.reward_history = []
        self.episode_count = 0
        self.total_reward = 0.0
        
        # Available actions
        self.actions = ["SEARCH", "SUMMARIZE", "VERIFY", "ANSWER", "REFINE"]
        
        # Episode tracking
        self.current_episode = {
            'query': '',
            'steps': 0,
            'sources_reviewed': 0,
            'search_results': [],
            'summaries': [],
            'verifications': [],
            'final_answer': '',
            'confidence': 0.0,
            'total_reward': 0.0,
            'errors': [],
            'warnings': []
        }
        
        # Performance tracking
        self.performance_metrics = {
            'total_queries_processed': 0,
            'successful_queries': 0,
            'failed_queries': 0,
            'average_response_time': 0.0,
            'average_confidence': 0.0,
            'average_steps': 0.0
        }
        
        self.logger.info("Agent controller initialized successfully")
    
    def _setup_logging(self):
        """Setup logging configuration."""
        self.logger = logging.getLogger('AgentController')
        self.logger.setLevel(logging.INFO)
        
        # Create handlers
        if not self.logger.handlers:
            # Console handler
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            
            # File handler
            log_dir = "logs"
            os.makedirs(log_dir, exist_ok=True)
            file_handler = logging.FileHandler(
                os.path.join(log_dir, f'agent_{datetime.now().strftime("%Y%m%d")}.log')
            )
            file_handler.setLevel(logging.DEBUG)
            
            # Create formatters and add it to handlers
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            console_handler.setFormatter(formatter)
            file_handler.setFormatter(formatter)
            
            # Add handlers to the logger
            self.logger.addHandler(console_handler)
            self.logger.addHandler(file_handler)
    
    def process_query(self, query: str) -> Dict:
        """Process a research query using the agent with comprehensive error handling.
        
        Args:
            query: The research query to process
            
        Returns:
            Dictionary containing the response and metadata
        """
        start_time = time.time()
        self.logger.info(f"Processing query: {query}")
        
        try:
            # Input validation
            if not query or not query.strip():
                raise ValueError("Query cannot be empty")
            
            query = query.strip()
            if len(query) > 1000:
                self.logger.warning(f"Query is very long ({len(query)} chars), truncating")
                query = query[:1000]
            
            # Reset episode state
            self.current_episode = {
                'query': query,
                'steps': 0,
                'sources_reviewed': 0,
                'search_results': [],
                'summaries': [],
                'verifications': [],
                'final_answer': '',
                'confidence': 0.0,
                'total_reward': 0.0,
                'errors': [],
                'warnings': []
            }
            
            # Initial state
            initial_obs = {
                'query': query,
                'steps': 0,
                'sources_reviewed': 0,
                'confidence': 0.0,
                'search_results': [],
                'done': False
            }
            
            current_state = encode_state(initial_obs)
            self.current_state = current_state
            
            max_steps = self.config.get('max_steps', 10)
            done = False
            step_count = 0
            
            while not done and step_count < max_steps:
                try:
                    # Select action
                    action = self.select_action(current_state)
                    
                    # Execute action
                    result = self.execute_action(action, {
                        'query': query,
                        'current_state': self.current_episode
                    })
                    
                    # Update episode state
                    self.current_episode['steps'] += 1
                    self.current_episode['total_reward'] += result.get('reward', 0.0)
                    
                    # Log warnings and errors
                    if 'warning' in result:
                        self.current_episode['warnings'].append(result['warning'])
                        self.logger.warning(f"Step {step_count}: {result['warning']}")
                    
                    if 'error' in result:
                        self.current_episode['errors'].append(result['error'])
                        self.logger.error(f"Step {step_count}: {result['error']}")
                    
                    # Update agent
                    next_state = encode_state({
                        'query': query,
                        'steps': self.current_episode['steps'],
                        'sources_reviewed': self.current_episode['sources_reviewed'],
                        'confidence': self.current_episode['confidence'],
                        'search_results': self.current_episode['search_results'],
                        'done': result.get('done', False)
                    })
                    
                    self.update_agent(current_state, action, result.get('reward', 0.0), next_state)
                    
                    # Check if done
                    done = result.get('done', False) or self.current_episode['confidence'] > 0.8
                    
                    current_state = next_state
                    self.current_state = current_state
                    step_count += 1
                    
                except Exception as e:
                    self.logger.error(f"Error in step {step_count}: {e}")
                    self.current_episode['errors'].append(f"Step {step_count}: {str(e)}")
                    # Continue with next step instead of failing completely
                    step_count += 1
                    if step_count >= max_steps:
                        break
            
            # Generate final response
            final_response = self._generate_final_response()
            
            # Calculate processing time
            processing_time = time.time() - start_time
            
            # Update performance metrics
            self._update_performance_metrics(processing_time, len(self.current_episode['errors']) == 0)
            
            result = {
                'query': query,
                'answer': final_response,
                'confidence': self.current_episode['confidence'],
                'steps': self.current_episode['steps'],
                'sources_reviewed': self.current_episode['sources_reviewed'],
                'total_reward': self.current_episode['total_reward'],
                'action_history': self.action_history[-self.current_episode['steps']:],
                'processing_time': processing_time,
                'errors': self.current_episode['errors'],
                'warnings': self.current_episode['warnings'],
                'metadata': {
                    'search_results': self.current_episode['search_results'],
                    'summaries': self.current_episode['summaries'],
                    'verifications': self.current_episode['verifications']
                }
            }
            
            self.logger.info(f"Query processed successfully in {processing_time:.2f}s")
            return result
            
        except Exception as e:
            self.logger.error(f"Failed to process query: {e}")
            self._update_performance_metrics(time.time() - start_time, False)
            return {
                'query': query,
                'answer': f"Error processing query: {str(e)}",
                'confidence': 0.0,
                'steps': 0,
                'sources_reviewed': 0,
                'total_reward': 0.0,
                'action_history': [],
                'processing_time': time.time() - start_time,
                'errors': [str(e)],
                'warnings': [],
                'metadata': {}
            }
    
    def select_action(self, state: Tuple) -> str:
        """Select the next action based on current state with error handling.
        
        Args:
            state: Current state tuple
            
        Returns:
            Selected action string
        """
        try:
            available_actions = self.actions.copy()
            
            # Remove actions that don't make sense in current state
            if not self.current_episode['search_results']:
                available_actions = [a for a in available_actions if a in ["SEARCH"]]
            elif not self.current_episode['summaries']:
                available_actions = [a for a in available_actions if a in ["SUMMARIZE", "SEARCH"]]
            elif not self.current_episode['verifications']:
                available_actions = [a for a in available_actions if a in ["VERIFY", "SUMMARIZE", "SEARCH"]]
            else:
                available_actions = [a for a in available_actions if a in ["ANSWER", "VERIFY", "REFINE"]]
            
            # Fallback if no actions available
            if not available_actions:
                self.logger.warning("No valid actions available, defaulting to SEARCH")
                available_actions = ["SEARCH"]
            
            # Use Q-learning to select action
            selected_action = self.q_agent.select_action(state, available_actions)
            
            # Record action
            self.action_history.append(selected_action)
            
            return selected_action
            
        except Exception as e:
            self.logger.error(f"Error selecting action: {e}")
            # Fallback to SEARCH action
            self.action_history.append("SEARCH")
            return "SEARCH"
    
    def execute_action(self, action: str, context: Dict) -> Dict:
        """Execute the selected action with comprehensive error handling.
        
        Args:
            action: Action string to execute
            context: Context information for the action
            
        Returns:
            Dictionary containing action results
        """
        query = context['query']
        reward = 0.0
        done = False
        
        try:
            if action == "SEARCH":
                return self._execute_search_action(query)
                
            elif action == "SUMMARIZE":
                return self._execute_summarize_action(query)
                
            elif action == "VERIFY":
                return self._execute_verify_action(query)
                
            elif action == "ANSWER":
                return self._execute_answer_action(query)
                
            elif action == "REFINE":
                return self._execute_refine_action(query)
            
            else:
                # Unknown action
                reward = -0.2
                result = {
                    'action': action,
                    'reward': reward,
                    'done': False,
                    'error': f'Unknown action: {action}'
                }
                
        except Exception as e:
            self.logger.error(f"Error executing action {action}: {e}")
            reward = -0.3
            result = {
                'action': action,
                'reward': reward,
                'done': False,
                'error': f'Execution error: {str(e)}'
            }
        
        return result
    
    def _execute_search_action(self, query: str) -> Dict:
        """Execute search action with error handling."""
        try:
            # Use bandit to select search domain
            domain = self.bandit.select_arm()
            
            # Perform search with timeout and retry logic
            search_results = []
            max_retries = 3
            
            for attempt in range(max_retries):
                try:
                    search_results = self.web_search.search(query, max_results=3)
                    break
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise e
                    self.logger.warning(f"Search attempt {attempt + 1} failed, retrying...")
                    time.sleep(0.5)  # Brief delay before retry
            
            # Update episode state
            self.current_episode['search_results'].extend(search_results)
            self.current_episode['sources_reviewed'] += len(search_results)
            
            # Calculate reward based on search quality
            search_quality = self._assess_search_quality(search_results, query)
            reward = search_quality * 0.3
            
            # Update bandit
            self.bandit.update(domain, search_quality)
            
            return {
                'action': 'SEARCH',
                'domain': domain,
                'results': search_results,
                'reward': reward,
                'done': False
            }
            
        except Exception as e:
            self.logger.error(f"Search action failed: {e}")
            return {
                'action': 'SEARCH',
                'reward': -0.1,
                'done': False,
                'error': f'Search failed: {str(e)}'
            }
    
    def _execute_summarize_action(self, query: str) -> Dict:
        """Execute summarize action with error handling."""
        try:
            if not self.current_episode['search_results']:
                return {
                    'action': 'SUMMARIZE',
                    'reward': -0.1,
                    'done': False,
                    'error': 'No search results to summarize'
                }
            
            # Summarize recent search results
            recent_results = self.current_episode['search_results'][-3:]
            summaries = []
            
            for result_item in recent_results:
                try:
                    text = result_item.get('text', '')
                    if not text:
                        continue
                    
                    summary, confidence = self.summarizer.summarize(text, query=query)
                    summaries.append(summary)
                    
                except Exception as e:
                    self.logger.warning(f"Failed to summarize result: {e}")
                    continue
            
            if not summaries:
                return {
                    'action': 'SUMMARIZE',
                    'reward': -0.1,
                    'done': False,
                    'error': 'No summaries could be generated'
                }
            
            self.current_episode['summaries'].extend(summaries)
            
            # Calculate reward based on summary quality
            summary_quality = self._assess_summary_quality(summaries, query)
            reward = summary_quality * 0.4
            
            return {
                'action': 'SUMMARIZE',
                'summaries': summaries,
                'reward': reward,
                'done': False
            }
            
        except Exception as e:
            self.logger.error(f"Summarize action failed: {e}")
            return {
                'action': 'SUMMARIZE',
                'reward': -0.1,
                'done': False,
                'error': f'Summarization failed: {str(e)}'
            }
    
    def _execute_verify_action(self, query: str) -> Dict:
        """Execute verify action with error handling."""
        try:
            if not self.current_episode['summaries']:
                return {
                    'action': 'VERIFY',
                    'reward': -0.1,
                    'done': False,
                    'error': 'No summaries to verify'
                }
            
            # Verify recent summaries
            recent_summaries = self.current_episode['summaries'][-2:]
            verifications = []
            
            for summary in recent_summaries:
                try:
                    verification = self.verifier.verify(summary, query)
                    verifications.append(verification)
                except Exception as e:
                    self.logger.warning(f"Failed to verify summary: {e}")
                    continue
            
            if not verifications:
                return {
                    'action': 'VERIFY',
                    'reward': -0.1,
                    'done': False,
                    'error': 'No verifications could be performed'
                }
            
            self.current_episode['verifications'].extend(verifications)
            
            # Calculate reward based on verification confidence
            avg_verification_confidence = sum(v.get('confidence', 0.0) for v in verifications) / len(verifications)
            reward = avg_verification_confidence * 0.3
            
            # Update episode confidence
            self.current_episode['confidence'] = avg_verification_confidence
            
            return {
                'action': 'VERIFY',
                'verifications': verifications,
                'reward': reward,
                'done': False
            }
            
        except Exception as e:
            self.logger.error(f"Verify action failed: {e}")
            return {
                'action': 'VERIFY',
                'reward': -0.1,
                'done': False,
                'error': f'Verification failed: {str(e)}'
            }
    
    def _execute_answer_action(self, query: str) -> Dict:
        """Execute answer action with error handling."""
        try:
            if not self.current_episode['verifications']:
                return {
                    'action': 'ANSWER',
                    'reward': -0.1,
                    'done': False,
                    'error': 'No verifications to base answer on'
                }
            
            # Generate final answer
            answer = self._generate_answer_from_verifications()
            self.current_episode['final_answer'] = answer
            
            # Calculate reward based on answer quality
            answer_quality = self.get_response_quality(answer, query)
            reward = answer_quality * 0.5
            
            # High reward for completing the task
            if answer_quality > 0.7:
                reward += 0.3
            
            return {
                'action': 'ANSWER',
                'answer': answer,
                'reward': reward,
                'done': True
            }
            
        except Exception as e:
            self.logger.error(f"Answer action failed: {e}")
            return {
                'action': 'ANSWER',
                'reward': -0.1,
                'done': False,
                'error': f'Answer generation failed: {str(e)}'
            }
    
    def _execute_refine_action(self, query: str) -> Dict:
        """Execute refine action with error handling."""
        try:
            # Refine the search or approach
            if self.current_episode['confidence'] < 0.5:
                # Try a different search approach
                refined_query = self._refine_query(query)
                search_results = self.web_search.search(refined_query, max_results=2)
                self.current_episode['search_results'].extend(search_results)
                
                reward = 0.1  # Small reward for refinement attempt
                return {
                    'action': 'REFINE',
                    'refined_query': refined_query,
                    'new_results': search_results,
                    'reward': reward,
                    'done': False
                }
            else:
                reward = -0.05  # Small penalty for unnecessary refinement
                return {
                    'action': 'REFINE',
                    'reward': reward,
                    'done': False,
                    'warning': 'Refinement not needed'
                }
                
        except Exception as e:
            self.logger.error(f"Refine action failed: {e}")
            return {
                'action': 'REFINE',
                'reward': -0.1,
                'done': False,
                'error': f'Refinement failed: {str(e)}'
            }
    
    def update_agent(self, state: Tuple, action: str, reward: float, 
                    next_state: Tuple) -> None:
        """Update the agent with experience.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
        """
        try:
            # Update Q-learning agent
            self.q_agent.update(state, action, reward, next_state)
            
            # Record reward
            self.reward_history.append(reward)
            self.total_reward += reward
            
            # Anneal epsilon periodically
            if len(self.reward_history) % 10 == 0:
                self.q_agent.anneal_epsilon()
                
        except Exception as e:
            self.logger.error(f"Failed to update agent: {e}")
    
    def get_response_quality(self, response: str, query: str) -> float:
        """Assess the quality of a response with error handling.
        
        Args:
            response: Generated response
            query: Original query
            
        Returns:
            Quality score between 0.0 and 1.0
        """
        try:
            if not response or not query:
                return 0.0
            
            # Use quality scorer
            quality_score = self.quality_scorer.score_response(response, query)
            
            # Additional heuristics
            response_length = len(response.split())
            query_length = len(query.split())
            
            # Length appropriateness (response should be reasonable length)
            length_score = min(1.0, response_length / max(query_length, 5))
            
            # Keyword overlap
            query_words = set(query.lower().split())
            response_words = set(response.lower().split())
            overlap = len(query_words.intersection(response_words))
            keyword_score = min(1.0, overlap / max(len(query_words), 1))
            
            # Combine scores
            final_score = (quality_score * 0.6 + length_score * 0.2 + keyword_score * 0.2)
            
            return min(1.0, max(0.0, final_score))
            
        except Exception as e:
            self.logger.error(f"Failed to assess response quality: {e}")
            return 0.0
    
    def _update_performance_metrics(self, processing_time: float, success: bool):
        """Update performance metrics."""
        self.performance_metrics['total_queries_processed'] += 1
        
        if success:
            self.performance_metrics['successful_queries'] += 1
        else:
            self.performance_metrics['failed_queries'] += 1
        
        # Update average response time
        total_queries = self.performance_metrics['total_queries_processed']
        current_avg = self.performance_metrics['average_response_time']
        self.performance_metrics['average_response_time'] = (
            (current_avg * (total_queries - 1) + processing_time) / total_queries
        )
        
        # Update other averages
        if success:
            self.performance_metrics['average_confidence'] = (
                (self.performance_metrics['average_confidence'] * (self.performance_metrics['successful_queries'] - 1) + 
                 self.current_episode['confidence']) / self.performance_metrics['successful_queries']
            )
            self.performance_metrics['average_steps'] = (
                (self.performance_metrics['average_steps'] * (self.performance_metrics['successful_queries'] - 1) + 
                 self.current_episode['steps']) / self.performance_metrics['successful_queries']
            )
    
    def save_agent_state(self, filepath: str) -> None:
        """Save the current agent state with error handling.
        
        Args:
            filepath: Path to save the agent state
        """
        try:
            # Convert Q-table tuples to strings for JSON serialization
            q_table_serializable = {}
            for (state, action), value in self.q_agent.Q.items():
                state_str = str(state)
                action_str = str(action)
                q_table_serializable[f"{state_str}|{action_str}"] = value
            
            agent_state = {
                'q_agent': q_table_serializable,
                'bandit_stats': self.bandit.get_arm_stats(),
                'action_history': self.action_history,
                'reward_history': self.reward_history,
                'episode_count': self.episode_count,
                'total_reward': self.total_reward,
                'config': self.config,
                'performance_metrics': self.performance_metrics,
                'timestamp': datetime.now().isoformat()
            }
            
            # Create directory if it doesn't exist
            directory = os.path.dirname(filepath)
            if directory:  # Only create directory if there is a directory path
                os.makedirs(directory, exist_ok=True)
            
            with open(filepath, 'w') as f:
                json.dump(agent_state, f, indent=2)
            
            self.logger.info(f"Agent state saved to {filepath}")
            
        except Exception as e:
            self.logger.error(f"Failed to save agent state: {e}")
            raise
    
    def load_agent_state(self, filepath: str) -> None:
        """Load agent state from file with error handling.
        
        Args:
            filepath: Path to load the agent state from
        """
        try:
            if not os.path.exists(filepath):
                self.logger.warning(f"Agent state file not found at {filepath}")
                return
            
            with open(filepath, 'r') as f:
                agent_state = json.load(f)
            
            # Restore Q-agent state (convert from serialized format)
            q_table_serializable = agent_state.get('q_agent', {})
            self.q_agent.Q = {}
            for key, value in q_table_serializable.items():
                try:
                    state_action = key.split('|', 1)
                    if len(state_action) == 2:
                        state_str, action_str = state_action
                        # Convert string representations back to tuples/values
                        state = eval(state_str) if state_str.startswith('(') else state_str
                        action = action_str
                        self.q_agent.Q[(state, action)] = value
                except Exception as e:
                    self.logger.warning(f"Failed to restore Q-table entry {key}: {e}")
                    continue
            
            # Restore bandit state
            bandit_stats = agent_state.get('bandit_stats', {})
            for arm, stats in bandit_stats.items():
                if arm in self.bandit.arms:
                    arm_idx = self.bandit.arms.index(arm)
                    self.bandit.arm_counts[arm_idx] = stats.get('count', 0)
                    self.bandit.arm_means[arm_idx] = stats.get('mean', 0.0)
                    self.bandit.arm_sums[arm_idx] = stats.get('sum', 0.0)
            
            # Restore other state
            self.action_history = agent_state.get('action_history', [])
            self.reward_history = agent_state.get('reward_history', [])
            self.episode_count = agent_state.get('episode_count', 0)
            self.total_reward = agent_state.get('total_reward', 0.0)
            self.config.update(agent_state.get('config', {}))
            
            # Restore performance metrics if available
            if 'performance_metrics' in agent_state:
                self.performance_metrics.update(agent_state['performance_metrics'])
            
            self.logger.info(f"Agent state loaded from {filepath}")
            
        except Exception as e:
            self.logger.error(f"Failed to load agent state: {e}")
            raise
    
    def get_agent_stats(self) -> Dict:
        """Get agent performance statistics with comprehensive metrics.
        
        Returns:
            Dictionary containing agent statistics
        """
        try:
            if not self.reward_history:
                return {
                    'episodes': 0,
                    'total_reward': 0.0,
                    'avg_reward': 0.0,
                    'best_reward': 0.0,
                    'action_counts': {},
                    'bandit_stats': self.bandit.get_arm_stats(),
                    'performance_metrics': self.performance_metrics
                }
            
            # Calculate reward statistics
            total_reward = sum(self.reward_history)
            avg_reward = total_reward / len(self.reward_history)
            best_reward = max(self.reward_history)
            
            # Calculate action counts
            action_counts = {}
            for action in self.action_history:
                action_counts[action] = action_counts.get(action, 0) + 1
            
            return {
                'episodes': self.episode_count,
                'total_reward': total_reward,
                'avg_reward': avg_reward,
                'best_reward': best_reward,
                'action_counts': action_counts,
                'bandit_stats': self.bandit.get_arm_stats(),
                'q_agent_epsilon': self.q_agent.epsilon,
                'q_table_size': len(self.q_agent.Q),
                'performance_metrics': self.performance_metrics
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get agent stats: {e}")
            return {
                'error': str(e),
                'performance_metrics': self.performance_metrics
            }
    
    def get_health_status(self) -> Dict:
        """Get comprehensive health status of the agent.
        
        Returns:
            Dictionary containing health status information
        """
        try:
            # Check tool availability
            tool_status = {
                'web_search': hasattr(self.web_search, 'search'),
                'summarizer': hasattr(self.summarizer, 'summarize'),
                'verifier': hasattr(self.verifier, 'verify'),
                'quality_scorer': hasattr(self.quality_scorer, 'score_response')
            }
            
            # Check RL components
            rl_status = {
                'q_agent': len(self.q_agent.Q) > 0,
                'bandit': len(self.bandit.arms) > 0,
                'state_encoder': hasattr(self.state_encoder, 'encode_text_state')
            }
            
            # Calculate success rate
            total_queries = self.performance_metrics['total_queries_processed']
            success_rate = (
                self.performance_metrics['successful_queries'] / total_queries 
                if total_queries > 0 else 0.0
            )
            
            return {
                'status': 'healthy' if success_rate > 0.8 else 'degraded' if success_rate > 0.5 else 'unhealthy',
                'success_rate': success_rate,
                'tool_status': tool_status,
                'rl_status': rl_status,
                'performance_metrics': self.performance_metrics,
                'last_update': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get health status: {e}")
            return {
                'status': 'error',
                'error': str(e),
                'last_update': datetime.now().isoformat()
            }
    
    def _assess_search_quality(self, search_results: List[Dict], query: str) -> float:
        """Assess the quality of search results."""
        try:
            if not search_results:
                return 0.0
            
            # Simple quality assessment based on result count and relevance
            result_count = len(search_results)
            relevance_score = 0.0
            
            for result in search_results:
                title = result.get('title', '').lower()
                text = result.get('text', '').lower()
                query_words = query.lower().split()
                
                # Count matching words
                matches = sum(1 for word in query_words if word in title or word in text)
                relevance_score += matches / len(query_words)
            
            avg_relevance = relevance_score / len(search_results)
            count_score = min(1.0, result_count / 3.0)  # Normalize to 3 results
            
            return (avg_relevance * 0.7 + count_score * 0.3)
            
        except Exception as e:
            self.logger.error(f"Failed to assess search quality: {e}")
            return 0.0
    
    def _assess_summary_quality(self, summaries: List[str], query: str) -> float:
        """Assess the quality of summaries."""
        try:
            if not summaries:
                return 0.0
            
            # Simple quality assessment
            total_length = sum(len(summary.split()) for summary in summaries)
            avg_length = total_length / len(summaries)
            
            # Prefer summaries of reasonable length (50-150 words)
            length_score = 1.0 if 50 <= avg_length <= 150 else max(0.0, 1.0 - abs(avg_length - 100) / 100)
            
            # Check for query relevance
            query_words = set(query.lower().split())
            relevance_score = 0.0
            
            for summary in summaries:
                summary_words = set(summary.lower().split())
                overlap = len(query_words.intersection(summary_words))
                relevance_score += overlap / max(len(query_words), 1)
            
            avg_relevance = relevance_score / len(summaries)
            
            return (length_score * 0.4 + avg_relevance * 0.6)
            
        except Exception as e:
            self.logger.error(f"Failed to assess summary quality: {e}")
            return 0.0
    
    def _generate_answer_from_verifications(self) -> str:
        """Generate final answer from verifications."""
        try:
            if not self.current_episode['verifications']:
                return "Unable to provide a verified answer."
            
            # Combine verified information
            verified_info = []
            for verification in self.current_episode['verifications']:
                if verification.get('confidence', 0.0) > 0.5:
                    verified_info.append(verification.get('summary', ''))
            
            if not verified_info:
                return "Unable to provide a verified answer."
            
            # Simple answer generation (in a real system, this would use more sophisticated NLP)
            combined_info = " ".join(verified_info)
            
            # Extract key information (simplified)
            words = combined_info.split()
            if len(words) > 20:
                # Take first 20 words as a simple summary
                return " ".join(words[:20]) + "..."
            else:
                return combined_info
                
        except Exception as e:
            self.logger.error(f"Failed to generate answer from verifications: {e}")
            return "Error generating answer."
    
    def _generate_final_response(self) -> str:
        """Generate the final response for the query."""
        try:
            if self.current_episode['final_answer']:
                return self.current_episode['final_answer']
            
            # Fallback: generate from available information
            if self.current_episode['summaries']:
                return self.current_episode['summaries'][-1]
            elif self.current_episode['search_results']:
                return f"Found {len(self.current_episode['search_results'])} relevant sources."
            else:
                return "Unable to find relevant information."
                
        except Exception as e:
            self.logger.error(f"Failed to generate final response: {e}")
            return "Error generating response."
    
    def _refine_query(self, query: str) -> str:
        """Refine the search query."""
        try:
            # Simple query refinement
            refined_words = []
            for word in query.split():
                if len(word) > 3:  # Keep longer words
                    refined_words.append(word)
            
            if not refined_words:
                refined_words = query.split()[:3]  # Keep first 3 words
            
            return " ".join(refined_words)
            
        except Exception as e:
            self.logger.error(f"Failed to refine query: {e}")
            return query  # Return original query as fallback


def main():
    """Test the agent controller."""
    try:
        controller = AgentController()
        print("Agent controller initialized successfully")
        
        # Test query processing
        test_query = "Who invented the polio vaccine?"
        result = controller.process_query(test_query)
        print(f"Query: {test_query}")
        print(f"Answer: {result['answer']}")
        print(f"Confidence: {result['confidence']:.3f}")
        print(f"Steps: {result['steps']}")
        print(f"Total Reward: {result['total_reward']:.3f}")
        print(f"Processing Time: {result['processing_time']:.2f}s")
        
        # Test health status
        health = controller.get_health_status()
        print(f"Health Status: {health['status']}")
        print(f"Success Rate: {health['success_rate']:.2f}")
        
        # Test agent stats
        stats = controller.get_agent_stats()
        print(f"Agent Stats: {len(stats)} metrics available")
        
    except Exception as e:
        print(f"Error in main: {e}")


if __name__ == "__main__":
    main()
