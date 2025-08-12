"""
Fact verification functionality for the reinforcement learning research agent.
"""

import re
from typing import Dict, List, Tuple, Optional


class FactVerifier:
    """Tool for verifying the accuracy of facts and claims."""
    
    def __init__(self, confidence_threshold: float = 0.7):
        """Initialize the fact verifier.
        
        Args:
            confidence_threshold: Minimum confidence score for verification
        """
        self.confidence_threshold = confidence_threshold
    
    def verify_claim(self, claim: str, sources: List[str] = None) -> str:
        """Verify a factual claim against available sources.
        
        Args:
            claim: The claim to verify
            sources: List of source URLs or texts to check against
            
        Returns:
            Verification result: "supports", "neutral", or "refutes"
        """
        if not sources:
            return "neutral"
        
        # Convert to lowercase for matching
        claim_lower = claim.lower()
        claim_words = set(re.findall(r'\b\w+\b', claim_lower))
        
        support_score = 0
        refute_score = 0
        
        # Define refutation keywords
        refute_keywords = {'not', 'never', 'false', 'incorrect', 'wrong', 'denied', 'rejected'}
        
        for source in sources:
            source_lower = source.lower()
            
            # Check for direct support (claim keywords in source)
            claim_matches = sum(1 for word in claim_words if len(word) > 2 and word in source_lower)
            if claim_matches > 0:
                support_score += claim_matches
            
            # Check for refutation keywords
            refute_matches = sum(1 for word in refute_keywords if word in source_lower)
            if refute_matches > 0:
                refute_score += refute_matches
        
        # Determine result based on scores
        if refute_score > support_score:
            return "refutes"
        elif support_score > 0:
            return "supports"
        else:
            return "neutral"
    
    def check_contradictions(self, statements: List[str]) -> List[Dict]:
        """Check for contradictions between multiple statements.
        
        Args:
            statements: List of statements to check
            
        Returns:
            List of contradiction findings
        """
        contradictions = []
        
        for i, stmt1 in enumerate(statements):
            for j, stmt2 in enumerate(statements[i+1:], i+1):
                # Simple contradiction check based on negation
                if self._are_contradictory(stmt1, stmt2):
                    contradictions.append({
                        'statement1': stmt1,
                        'statement2': stmt2,
                        'type': 'negation'
                    })
        
        return contradictions
    
    def _are_contradictory(self, stmt1: str, stmt2: str) -> bool:
        """Check if two statements are contradictory."""
        # Simple check for negation patterns
        stmt1_lower = stmt1.lower()
        stmt2_lower = stmt2.lower()
        
        # Check if one contains negation and the other doesn't
        negations = ['not', 'never', 'no', 'false']
        has_neg1 = any(neg in stmt1_lower for neg in negations)
        has_neg2 = any(neg in stmt2_lower for neg in negations)
        
        return has_neg1 != has_neg2
    
    def verify(self, claim: str, query: str = "") -> Dict:
        """Verify a claim against the query context.
        
        Args:
            claim: The claim to verify
            query: The original query for context
            
        Returns:
            Dictionary containing verification result and confidence
        """
        # Simple verification based on keyword overlap
        claim_lower = claim.lower()
        query_lower = query.lower()
        
        # Count matching keywords
        query_words = set(query_lower.split())
        claim_words = set(claim_lower.split())
        
        if not query_words:
            confidence = 0.5
        else:
            overlap = len(query_words.intersection(claim_words))
            confidence = min(1.0, overlap / len(query_words))
        
        return {
            'claim': claim,
            'query': query,
            'confidence': confidence,
            'summary': claim[:100] + "..." if len(claim) > 100 else claim,
            'verified': confidence > 0.5
        }
    
    def verify_source_reliability(self, source: str) -> float:
        """Assess the reliability of a source.
        
        Args:
            source: URL or identifier of the source
            
        Returns:
            Reliability score between 0 and 1
        """
        # Simple domain-based reliability scoring
        source_lower = source.lower()
        
        if '.gov' in source_lower:
            return 0.9
        elif '.edu' in source_lower:
            return 0.8
        elif '.org' in source_lower:
            return 0.7
        elif '.com' in source_lower:
            return 0.5
        else:
            return 0.3
    
    def cross_reference(self, claim: str, multiple_sources: List[str]) -> Dict:
        """Cross-reference a claim across multiple sources.
        
        Args:
            claim: The claim to verify
            multiple_sources: List of sources to check
            
        Returns:
            Dictionary containing cross-reference results
        """
        results = []
        for source in multiple_sources:
            result = self.verify_claim(claim, [source])
            results.append({
                'source': source,
                'result': result,
                'reliability': self.verify_source_reliability(source)
            })
        
        # Aggregate results
        support_count = sum(1 for r in results if r['result'] == 'supports')
        refute_count = sum(1 for r in results if r['result'] == 'refutes')
        
        if support_count > refute_count:
            overall_result = 'supports'
        elif refute_count > support_count:
            overall_result = 'refutes'
        else:
            overall_result = 'neutral'
        
        return {
            'overall_result': overall_result,
            'support_count': support_count,
            'refute_count': refute_count,
            'neutral_count': len(results) - support_count - refute_count,
            'source_results': results
        }
    
    def detect_bias(self, text: str) -> Dict:
        """Detect potential bias in text content.
        
        Args:
            text: Text to analyze for bias
            
        Returns:
            Dictionary containing bias analysis results
        """
        # Simple bias detection based on loaded language
        biased_words = ['amazing', 'terrible', 'horrible', 'fantastic', 'awful', 'wonderful']
        text_lower = text.lower()
        
        bias_score = 0
        found_words = []
        
        for word in biased_words:
            if word in text_lower:
                bias_score += 1
                found_words.append(word)
        
        return {
            'bias_score': bias_score / len(biased_words),
            'biased_words': found_words,
            'is_biased': bias_score > 0
        }


def main():
    """Test the fact verification functionality."""
    verifier = FactVerifier()
    
    # Test claim verification
    claim = "Jonas Salk invented the polio vaccine"
    sources = [
        "Jonas Salk developed the first successful polio vaccine in 1955.",
        "The polio vaccine was created by Jonas Salk."
    ]
    result = verifier.verify_claim(claim, sources)
    print(f"Claim: {claim}")
    print(f"Result: {result}")
    
    # Test contradiction detection
    statements = [
        "Jonas Salk invented the polio vaccine",
        "Jonas Salk did not invent the polio vaccine"
    ]
    contradictions = verifier.check_contradictions(statements)
    print(f"Contradictions found: {len(contradictions)}")


if __name__ == "__main__":
    main()
