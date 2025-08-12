"""
Agent package for the reinforcement learning research agent.
"""

from .controller import AgentController
from .policy import (
    Policy, 
    EpsilonGreedyPolicy
)

__all__ = [
    'AgentController',
    'Policy',
    'EpsilonGreedyPolicy'
]
