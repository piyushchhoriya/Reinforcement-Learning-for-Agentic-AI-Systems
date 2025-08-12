"""
Quality assessment functionality for the reinforcement learning research agent.
"""

import re
from typing import Dict, List, Optional, Tuple


class QualityScorer:
    """Tool for assessing the quality of responses and content."""
    
    def __init__(self, weights: Optional[Dict] = None):
        """Initialize the quality scorer.
        
        Args:
            weights: Dictionary of weights for different quality metrics
        """
        self.weights = weights or {
            'accuracy': 0.3,
            'completeness': 0.25,
            'clarity': 0.2,
            'relevance': 0.15,
            'coherence': 0.1
        }
        
        # Domain weights for quality scoring
        self.domain_weights = {
            'gov': 1.0,
            'edu': 0.9,
            'news': 0.7,
            'blog': 0.4,
            'forum': 0.3
        }
    
    def score_response(self, text: str, query: str, domain: str = "unknown") -> float:
        """Score the quality of a response to a query.
        
        Args:
            text: The text to score
            query: The original query
            domain: Domain type (gov, edu, news, blog, forum)
            
        Returns:
            Quality score between 0 and 1
        """
        # Calculate readability score (with length penalty)
        readability_score = self._calculate_readability(text)
        
        # Calculate keyword overlap bonus
        keyword_score = self._calculate_keyword_overlap(text, query)
        
        # Get domain weight
        domain_weight = self.domain_weights.get(domain.lower(), 0.5)
        
        # Combine scores deterministically
        final_score = (readability_score * 0.4 + keyword_score * 0.6) * domain_weight
        
        return min(max(final_score, 0.0), 1.0)  # Ensure score is between 0 and 1
    
    def _calculate_readability(self, text: str) -> float:
        """Calculate readability score with length penalty."""
        if not text:
            return 0.0
        
        # Count words and sentences
        words = len(text.split())
        sentences = len(re.split(r'[.!?]+', text.strip()))
        
        if sentences == 0:
            return 0.0
        
        # Calculate average words per sentence
        avg_words_per_sentence = words / sentences
        
        # Ideal length is between 10-20 words per sentence
        if 10 <= avg_words_per_sentence <= 20:
            length_score = 1.0
        elif avg_words_per_sentence < 5:
            length_score = 0.3  # Too short
        elif avg_words_per_sentence > 30:
            length_score = 0.4  # Too long
        else:
            # Linear interpolation for intermediate values
            if avg_words_per_sentence < 10:
                length_score = 0.3 + (avg_words_per_sentence - 5) * 0.14
            else:
                length_score = 1.0 - (avg_words_per_sentence - 20) * 0.06
        
        # Penalty for very short or very long texts
        if words < 10:
            length_score *= 0.5
        elif words > 500:
            length_score *= 0.7
        
        return length_score
    
    def _calculate_keyword_overlap(self, text: str, query: str) -> float:
        """Calculate keyword overlap bonus."""
        if not query or not text:
            return 0.0
        
        # Extract keywords from query (words longer than 2 characters)
        query_words = set(word.lower() for word in re.findall(r'\b\w+\b', query.lower()) 
                         if len(word) > 2)
        
        if not query_words:
            return 0.0
        
        # Count matching keywords in text
        text_lower = text.lower()
        matches = sum(1 for word in query_words if word in text_lower)
        
        # Calculate overlap ratio
        overlap_ratio = matches / len(query_words)
        
        # Bonus for multiple matches of the same keyword
        total_matches = sum(text_lower.count(word) for word in query_words)
        frequency_bonus = min(total_matches / len(query_words), 2.0) / 2.0
        
        return min(overlap_ratio * 0.7 + frequency_bonus * 0.3, 1.0)
    
    def score_accuracy(self, response: str, ground_truth: str) -> float:
        """Score the accuracy of a response against ground truth.
        
        Args:
            response: The response to evaluate
            ground_truth: The correct answer
            
        Returns:
            Accuracy score between 0 and 1
        """
        # Simple substring matching for accuracy
        response_lower = response.lower()
        truth_lower = ground_truth.lower()
        
        if truth_lower in response_lower:
            return 1.0
        elif response_lower in truth_lower:
            return 0.8
        
        # Check for keyword overlap
        truth_words = set(re.findall(r'\b\w+\b', truth_lower))
        response_words = set(re.findall(r'\b\w+\b', response_lower))
        
        if not truth_words:
            return 0.0
        
        overlap = len(truth_words.intersection(response_words))
        return overlap / len(truth_words)
    
    def score_completeness(self, response: str, query: str) -> float:
        """Score how completely the response addresses the query.
        
        Args:
            response: The response to evaluate
            query: The original query
            
        Returns:
            Completeness score between 0 and 1
        """
        return self._calculate_keyword_overlap(response, query)
    
    def score_clarity(self, response: str) -> float:
        """Score the clarity and readability of the response.
        
        Args:
            response: The response to evaluate
            
        Returns:
            Clarity score between 0 and 1
        """
        return self._calculate_readability(response)
    
    def score_relevance(self, response: str, query: str) -> float:
        """Score the relevance of the response to the query.
        
        Args:
            response: The response to evaluate
            query: The original query
            
        Returns:
            Relevance score between 0 and 1
        """
        return self._calculate_keyword_overlap(response, query)
    
    def get_improvement_suggestions(self, response: str, scores: Dict) -> List[str]:
        """Generate suggestions for improving response quality.
        
        Args:
            response: The response to improve
            scores: Quality scores for the response
            
        Returns:
            List of improvement suggestions
        """
        suggestions = []
        
        if scores.get('clarity', 1.0) < 0.7:
            suggestions.append("Consider breaking down long sentences for better clarity.")
        
        if scores.get('relevance', 1.0) < 0.6:
            suggestions.append("Include more keywords from the original query.")
        
        if scores.get('completeness', 1.0) < 0.5:
            suggestions.append("Provide more comprehensive coverage of the topic.")
        
        if not suggestions:
            suggestions.append("Response quality is good. Consider adding more specific details.")
        
        return suggestions


def main():
    """Test the quality scoring functionality."""
    scorer = QualityScorer()
    
    # Test with different domains and content
    text = "Jonas Salk developed the first successful polio vaccine in 1955."
    query = "polio vaccine inventor"
    
    # Test different domains
    for domain in ['gov', 'edu', 'news', 'blog', 'forum']:
        score = scorer.score_response(text, query, domain)
        print(f"Domain: {domain}, Score: {score:.3f}")
    
    # Test with different text lengths
    short_text = "Jonas Salk invented polio vaccine."
    long_text = "Jonas Salk, a brilliant American medical researcher and virologist, developed the first successful polio vaccine in 1955 after years of dedicated research and clinical trials, which marked a major breakthrough in medical science and saved countless lives worldwide."
    
    print(f"\nShort text score: {scorer.score_response(short_text, query, 'gov'):.3f}")
    print(f"Long text score: {scorer.score_response(long_text, query, 'gov'):.3f}")


if __name__ == "__main__":
    main()
