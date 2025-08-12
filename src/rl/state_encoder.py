"""
State encoding functionality for the reinforcement learning research agent.
"""

from typing import Dict, List, Tuple, Optional, Any, Union
import json
import re


def encode_state(obs: Dict) -> Tuple[str, str, str, str]:
    """Encode observation into discrete state tuple.
    
    Args:
        obs: Observation dictionary containing state information
        
    Returns:
        Tuple of (confidence_bin, steps_bin, sources_reviewed_bin, query_quality_bin)
    """
    # Extract values from observation
    confidence = obs.get('confidence', 0.0)
    steps = obs.get('steps', 0)
    sources_reviewed = obs.get('sources_reviewed', 0)
    query = obs.get('query', '')
    
    # Bin confidence: [0,1] → [0–0.33, 0.34–0.66, 0.67–1.0]
    if confidence <= 0.33:
        confidence_bin = 'low'
    elif confidence <= 0.66:
        confidence_bin = 'med'
    else:
        confidence_bin = 'high'
    
    # Bin steps: {0-2, 3-4, 5+}
    if steps <= 2:
        steps_bin = 's0_2'
    elif steps <= 4:
        steps_bin = 's3_4'
    else:
        steps_bin = 's5p'
    
    # Bin sources reviewed: {0-1, 2-3, 4+}
    if sources_reviewed <= 1:
        sources_reviewed_bin = 'sr0_1'
    elif sources_reviewed <= 3:
        sources_reviewed_bin = 'sr2_3'
    else:
        sources_reviewed_bin = 'sr4p'
    
    # Bin query quality using simple heuristics
    query_quality_bin = _assess_query_quality(query)
    
    return (confidence_bin, steps_bin, sources_reviewed_bin, query_quality_bin)


def _assess_query_quality(query: str) -> str:
    """Assess query quality using simple heuristics.
    
    Args:
        query: Query string
        
    Returns:
        Quality bin: 'q_low', 'q_med', or 'q_high'
    """
    if not query:
        return 'q_low'
    
    # Count words and keywords (words longer than 3 chars)
    words = query.split()
    keywords = [word for word in words if len(word) > 3]
    
    # Simple heuristics
    if len(words) < 3 or len(keywords) < 1:
        return 'q_low'
    elif len(words) >= 6 and len(keywords) >= 3:
        return 'q_high'
    else:
        return 'q_med'


class StateEncoder:
    """Encoder for converting various state representations to numerical vectors."""
    
    def __init__(self, state_dim: int = 64, encoding_type: str = "dense"):
        """Initialize the state encoder.
        
        Args:
            state_dim: Dimension of the encoded state vector
            encoding_type: Type of encoding ("dense", "sparse", "hierarchical")
        """
        self.state_dim = state_dim
        self.encoding_type = encoding_type
        self.vocabulary = {}
        self.feature_names = []
    
    def encode_text_state(self, text: str) -> List[float]:
        """Encode text-based state into numerical vector.
        
        Args:
            text: Text representation of the state
            
        Returns:
            Encoded state vector
        """
        # Simple text encoding without numpy
        if not text:
            return [0.0] * self.state_dim
        
        # Basic feature extraction
        words = text.split()
        features = [
            len(text),  # text length
            len(words),  # word count
            len(set(words)),  # unique words
            sum(len(word) for word in words) / max(len(words), 1),  # avg word length
        ]
        
        # Pad or truncate to state_dim
        if len(features) < self.state_dim:
            features.extend([0.0] * (self.state_dim - len(features)))
        else:
            features = features[:self.state_dim]
        
        return features
    
    def encode_structured_state(self, state_dict: Dict) -> List[float]:
        """Encode structured state dictionary into numerical vector.
        
        Args:
            state_dict: Dictionary containing state information
            
        Returns:
            Encoded state vector
        """
        # Convert dict values to numerical features
        features = []
        for key, value in state_dict.items():
            if isinstance(value, (int, float)):
                features.append(float(value))
            elif isinstance(value, str):
                features.append(len(value))
            elif isinstance(value, list):
                features.append(len(value))
            else:
                features.append(0.0)
        
        # Pad or truncate to state_dim
        if len(features) < self.state_dim:
            features.extend([0.0] * (self.state_dim - len(features)))
        else:
            features = features[:self.state_dim]
        
        return features
    
    def encode_query_state(self, query: str, context: str = "") -> List[float]:
        """Encode query and context into state vector.
        
        Args:
            query: The current query
            context: Additional context information
            
        Returns:
            Encoded state vector
        """
        # Combine query and context
        combined_text = f"{query} {context}".strip()
        return self.encode_text_state(combined_text)
    
    def encode_search_results(self, results: List[Dict]) -> List[float]:
        """Encode search results into state vector.
        
        Args:
            results: List of search result dictionaries
            
        Returns:
            Encoded state vector
        """
        # Extract features from search results
        features = [
            len(results),  # number of results
            sum(len(str(result.get('title', ''))) for result in results),  # total title length
            sum(len(str(result.get('text', ''))) for result in results),  # total text length
        ]
        
        # Pad or truncate to state_dim
        if len(features) < self.state_dim:
            features.extend([0.0] * (self.state_dim - len(features)))
        else:
            features = features[:self.state_dim]
        
        return features
    
    def normalize_state(self, state_vector: List[float]) -> List[float]:
        """Normalize state vector to unit norm.
        
        Args:
            state_vector: Input state vector
            
        Returns:
            Normalized state vector
        """
        # Simple normalization without numpy
        magnitude = sum(x * x for x in state_vector) ** 0.5
        if magnitude == 0:
            return state_vector
        
        return [x / magnitude for x in state_vector]
    
    def get_state_features(self, state: Any) -> Dict[str, float]:
        """Extract features from a state.
        
        Args:
            state: Input state
            
        Returns:
            Dictionary of feature names and values
        """
        features = {}
        
        if isinstance(state, dict):
            for key, value in state.items():
                if isinstance(value, (int, float)):
                    features[key] = float(value)
                elif isinstance(value, str):
                    features[f"{key}_length"] = len(value)
                elif isinstance(value, list):
                    features[f"{key}_count"] = len(value)
        
        return features


class HierarchicalStateEncoder:
    """Hierarchical state encoder for complex state representations."""
    
    def __init__(self, levels: List[int]):
        """Initialize hierarchical encoder.
        
        Args:
            levels: List of dimensions for each hierarchical level
        """
        self.levels = levels
        self.encoders = []
    
    def encode_hierarchical_state(self, state_hierarchy: Dict) -> List[List[float]]:
        """Encode hierarchical state into multiple levels.
        
        Args:
            state_hierarchy: Hierarchical state representation
            
        Returns:
            List of encoded state vectors for each level
        """
        # Simple hierarchical encoding
        encoded_levels = []
        for level_dim in self.levels:
            level_features = [0.0] * level_dim
            encoded_levels.append(level_features)
        
        return encoded_levels


def main():
    """Test the state encoder."""
    encoder = StateEncoder(state_dim=64)
    print("State encoder initialized successfully")
    
    # Test encode_state function
    obs = {
        'confidence': 0.75,
        'steps': 3,
        'sources_reviewed': 2,
        'query': 'Who invented the polio vaccine?'
    }
    
    state = encode_state(obs)
    print(f"Encoded state: {state}")
    
    # Test text encoding
    text_vector = encoder.encode_text_state("Sample text for testing")
    print(f"Text vector length: {len(text_vector)}")


if __name__ == "__main__":
    main()
