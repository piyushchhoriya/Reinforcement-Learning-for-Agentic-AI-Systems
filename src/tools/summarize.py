"""
Content summarization functionality for the reinforcement learning research agent.
"""

import re
import logging
import time
from typing import List, Dict, Optional, Tuple
from collections import Counter


class Summarizer:
    """Enhanced tool for summarizing text content with error handling."""
    
    def __init__(self, max_length: int = 150, min_length: int = 50, config: Optional[Dict] = None):
        """Initialize the summarizer.
        
        Args:
            max_length: Maximum length of summary
            min_length: Minimum length of summary
            config: Configuration dictionary
        """
        self.max_length = max_length
        self.min_length = min_length
        self.config = config or {}
        self.logger = logging.getLogger('Summarizer')
        
        # Performance tracking
        self.summary_stats = {
            'total_summaries': 0,
            'successful_summaries': 0,
            'failed_summaries': 0,
            'average_processing_time': 0.0,
            'average_summary_length': 0.0
        }
        
        # Text processing configuration
        self.sentence_end_patterns = r'[.!?]+'
        self.min_sentence_length = 10
        self.max_sentence_length = 200
        
        self.logger.info("Summarizer initialized successfully")
    
    def summarize(self, text: str, query: str = "", style: str = "extractive") -> Tuple[str, float]:
        """Generate a summary of the given text with comprehensive error handling.
        
        Args:
            text: Text to summarize
            query: Original query for confidence calculation
            style: Summary style ("extractive" or "abstractive")
            
        Returns:
            Tuple of (summary, confidence_score)
        """
        start_time = time.time()
        self.logger.info(f"Summarizing text (length: {len(text)}, style: {style})")
        
        try:
            # Input validation
            if not text or not text.strip():
                raise ValueError("Text cannot be empty")
            
            text = text.strip()
            if len(text) < self.min_length:
                self.logger.warning(f"Text is too short ({len(text)} chars), returning as-is")
                return text, 0.8
            
            if len(text) > 10000:
                self.logger.warning(f"Text is very long ({len(text)} chars), truncating")
                text = text[:10000]
            
            # Update statistics
            self.summary_stats['total_summaries'] += 1
            
            # Generate summary based on style
            if style == "extractive":
                summary = self.extractive_summarize(text)
            elif style == "abstractive":
                summary = self.abstractive_summarize(text)
            else:
                self.logger.warning(f"Unknown style '{style}', using extractive")
                summary = self.extractive_summarize(text)
            
            # Calculate confidence based on keyword overlap
            confidence = self._calculate_confidence(text, query, summary)
            
            # Update statistics
            processing_time = time.time() - start_time
            self._update_summary_stats(processing_time, len(summary), True)
            
            self.logger.info(f"Summary generated successfully in {processing_time:.2f}s")
            return summary, confidence
            
        except Exception as e:
            self.logger.error(f"Failed to summarize text: {e}")
            self._update_summary_stats(time.time() - start_time, 0, False)
            
            # Return fallback summary
            fallback_summary = self._generate_fallback_summary(text)
            return fallback_summary, 0.3
    
    def _calculate_confidence(self, text: str, query: str, summary: str) -> float:
        """Calculate confidence score based on keyword overlap and summary quality.
        
        Args:
            text: Original text
            query: Original query
            summary: Generated summary
            
        Returns:
            Confidence score between 0 and 1
        """
        try:
            if not query:
                # Base confidence on summary quality if no query provided
                return self._assess_summary_quality(summary, text)
            
            # Convert to lowercase for matching
            text_lower = text.lower()
            query_words = set(query.lower().split())
            summary_words = set(summary.lower().split())
            
            # Count matching keywords
            query_matches = 0
            summary_matches = 0
            
            for word in query_words:
                if len(word) > 2:  # Only count words longer than 2 chars
                    if word in text_lower:
                        query_matches += 1
                    if word in summary_words:
                        summary_matches += 1
            
            # Calculate confidence as weighted combination
            if len(query_words) == 0:
                return 0.5
            
            query_coverage = query_matches / len(query_words)
            summary_coverage = summary_matches / len(query_words)
            summary_quality = self._assess_summary_quality(summary, text)
            
            # Weighted combination
            confidence = (query_coverage * 0.4 + summary_coverage * 0.4 + summary_quality * 0.2)
            return min(confidence, 1.0)
            
        except Exception as e:
            self.logger.error(f"Failed to calculate confidence: {e}")
            return 0.5
    
    def _assess_summary_quality(self, summary: str, original_text: str) -> float:
        """Assess the quality of a summary.
        
        Args:
            summary: Generated summary
            original_text: Original text
            
        Returns:
            Quality score between 0 and 1
        """
        try:
            if not summary or not original_text:
                return 0.0
            
            # Length appropriateness
            summary_length = len(summary.split())
            original_length = len(original_text.split())
            
            if original_length == 0:
                return 0.0
            
            compression_ratio = summary_length / original_length
            
            # Prefer compression ratios between 0.1 and 0.3
            if 0.1 <= compression_ratio <= 0.3:
                length_score = 1.0
            else:
                length_score = max(0.0, 1.0 - abs(compression_ratio - 0.2) / 0.2)
            
            # Content preservation (simplified)
            summary_words = set(summary.lower().split())
            original_words = set(original_text.lower().split())
            
            if len(original_words) == 0:
                return 0.0
            
            word_overlap = len(summary_words.intersection(original_words))
            content_score = min(1.0, word_overlap / len(original_words))
            
            # Readability (simple check for sentence structure)
            sentences = re.split(self.sentence_end_patterns, summary)
            valid_sentences = [s.strip() for s in sentences if len(s.strip()) > 5]
            readability_score = min(1.0, len(valid_sentences) / max(len(sentences), 1))
            
            # Combine scores
            quality = (length_score * 0.3 + content_score * 0.4 + readability_score * 0.3)
            return min(quality, 1.0)
            
        except Exception as e:
            self.logger.error(f"Failed to assess summary quality: {e}")
            return 0.5
    
    def extractive_summarize(self, text: str, num_sentences: int = 3) -> str:
        """Generate extractive summary by selecting key sentences with error handling.
        
        Args:
            text: Text to summarize
            num_sentences: Number of sentences to include
            
        Returns:
            Extractive summary
        """
        try:
            # Split into sentences
            sentences = re.split(self.sentence_end_patterns, text.strip())
            sentences = [s.strip() for s in sentences if s.strip()]
            
            if not sentences:
                return text[:self.max_length] + "..." if len(text) > self.max_length else text
            
            # Filter sentences by length
            valid_sentences = []
            for sentence in sentences:
                if self.min_sentence_length <= len(sentence) <= self.max_sentence_length:
                    valid_sentences.append(sentence)
            
            if not valid_sentences:
                # If no valid sentences, use original sentences
                valid_sentences = sentences
            
            # Score sentences based on word frequency
            word_freq = Counter()
            for sentence in valid_sentences:
                words = re.findall(r'\b\w+\b', sentence.lower())
                word_freq.update(words)
            
            # Score sentences
            sentence_scores = []
            for sentence in valid_sentences:
                words = re.findall(r'\b\w+\b', sentence.lower())
                score = sum(word_freq[word] for word in words)
                sentence_scores.append((score, sentence))
            
            # Sort by score and select top sentences
            sentence_scores.sort(key=lambda x: x[0], reverse=True)
            selected_sentences = [sentence for score, sentence in sentence_scores[:num_sentences]]
            
            # Sort by original order
            selected_sentences.sort(key=lambda s: text.find(s))
            
            # Join sentences
            summary = '. '.join(selected_sentences) + '.'
            
            # Truncate if too long
            if len(summary) > self.max_length:
                summary = summary[:self.max_length] + "..."
            
            return summary
            
        except Exception as e:
            self.logger.error(f"Extractive summarization failed: {e}")
            return self._generate_fallback_summary(text)
    
    def abstractive_summarize(self, text: str) -> str:
        """Generate abstractive summary by creating new text with error handling.
        
        Args:
            text: Text to summarize
            
        Returns:
            Abstractive summary
        """
        try:
            # For this implementation, we'll use a simple approach
            # In production, this would use more sophisticated NLP techniques
            
            # Extract key phrases
            sentences = re.split(self.sentence_end_patterns, text.strip())
            sentences = [s.strip() for s in sentences if s.strip()]
            
            if not sentences:
                return text[:self.max_length] + "..." if len(text) > self.max_length else text
            
            # Use the first sentence as base
            base_sentence = sentences[0]
            
            # Extract key words
            words = re.findall(r'\b\w+\b', base_sentence.lower())
            word_freq = Counter(words)
            
            # Get most common words (excluding common stop words)
            stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
            key_words = [word for word, freq in word_freq.most_common(10) 
                        if word not in stop_words and len(word) > 3]
            
            # Create simple abstractive summary
            if key_words:
                summary = f"This text discusses {', '.join(key_words[:3])}. "
                summary += base_sentence[:100] + "..." if len(base_sentence) > 100 else base_sentence
            else:
                summary = base_sentence
            
            # Truncate if too long
            if len(summary) > self.max_length:
                summary = summary[:self.max_length] + "..."
            
            return summary
            
        except Exception as e:
            self.logger.error(f"Abstractive summarization failed: {e}")
            return self._generate_fallback_summary(text)
    
    def _generate_fallback_summary(self, text: str) -> str:
        """Generate a fallback summary when normal summarization fails.
        
        Args:
            text: Original text
            
        Returns:
            Fallback summary
        """
        try:
            # Simple fallback: take first sentence or first 100 characters
            if len(text) <= 100:
                return text
            
            # Try to find first sentence
            sentences = re.split(self.sentence_end_patterns, text.strip())
            if sentences and sentences[0].strip():
                return sentences[0].strip() + "."
            
            # Fallback to first 100 characters
            return text[:100] + "..."
            
        except Exception as e:
            self.logger.error(f"Fallback summary generation failed: {e}")
            return "Summary generation failed."
    
    def _update_summary_stats(self, processing_time: float, summary_length: int, success: bool):
        """Update summary statistics."""
        if success:
            self.summary_stats['successful_summaries'] += 1
        else:
            self.summary_stats['failed_summaries'] += 1
        
        # Update average processing time
        total_summaries = self.summary_stats['total_summaries']
        current_avg_time = self.summary_stats['average_processing_time']
        self.summary_stats['average_processing_time'] = (
            (current_avg_time * (total_summaries - 1) + processing_time) / total_summaries
        )
        
        # Update average summary length
        current_avg_length = self.summary_stats['average_summary_length']
        self.summary_stats['average_summary_length'] = (
            (current_avg_length * (self.summary_stats['successful_summaries'] - 1) + summary_length) / 
            self.summary_stats['successful_summaries']
        )
    
    def get_summary_stats(self) -> Dict:
        """Get summary performance statistics.
        
        Returns:
            Dictionary containing summary statistics
        """
        total_summaries = self.summary_stats['total_summaries']
        success_rate = (
            self.summary_stats['successful_summaries'] / total_summaries 
            if total_summaries > 0 else 0.0
        )
        
        return {
            **self.summary_stats,
            'success_rate': success_rate,
            'failure_rate': 1.0 - success_rate
        }
    
    def get_health_status(self) -> Dict:
        """Get health status of the summarizer.
        
        Returns:
            Dictionary containing health status
        """
        try:
            # Test summarization with a simple text
            test_text = "This is a test text for summarization. It contains multiple sentences. The summarizer should be able to process this."
            test_summary, test_confidence = self.summarize(test_text, "test")
            
            return {
                'status': 'healthy' if test_summary and test_confidence > 0.5 else 'degraded',
                'summary_stats': self.get_summary_stats(),
                'test_summary_length': len(test_summary),
                'test_confidence': test_confidence,
                'last_check': time.time()
            }
            
        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e),
                'last_check': time.time()
            }
    
    def update_config(self, new_config: Dict):
        """Update summarizer configuration.
        
        Args:
            new_config: New configuration dictionary
        """
        try:
            self.config.update(new_config)
            
            # Update configurable parameters
            if 'max_length' in new_config:
                self.max_length = new_config['max_length']
            if 'min_length' in new_config:
                self.min_length = new_config['min_length']
            if 'min_sentence_length' in new_config:
                self.min_sentence_length = new_config['min_sentence_length']
            if 'max_sentence_length' in new_config:
                self.max_sentence_length = new_config['max_sentence_length']
            
            self.logger.info("Summarizer configuration updated successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to update configuration: {e}")
            raise


def main():
    """Test the summarization functionality."""
    try:
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        
        # Initialize summarizer
        summarizer = Summarizer()
        print("Summarizer initialized successfully")
        
        # Test texts
        test_texts = [
            "Jonas Salk was an American medical researcher and virologist who developed one of the first successful polio vaccines. The vaccine was tested on over 1.8 million children and proved to be safe and effective. Salk's work has been instrumental in nearly eradicating polio worldwide.",
            "Albert Einstein published his theory of special relativity in 1905, revolutionizing our understanding of space and time. He later completed his general theory of relativity in 1915, describing gravity as a curvature of spacetime. Einstein's work has had profound implications for physics and cosmology.",
            "Marie Curie discovered radioactivity and isolated the elements polonium and radium. She won Nobel Prizes in both Physics and Chemistry for her pioneering research. Curie's work laid the foundation for modern nuclear physics and medical applications of radiation."
        ]
        
        for i, text in enumerate(test_texts, 1):
            print(f"\nTest {i}:")
            print(f"Original text: {text[:100]}...")
            
            # Test extractive summarization
            summary, confidence = summarizer.summarize(text, query="scientist discovery", style="extractive")
            print(f"Extractive summary: {summary}")
            print(f"Confidence: {confidence:.3f}")
            
            # Test abstractive summarization
            summary, confidence = summarizer.summarize(text, query="scientist discovery", style="abstractive")
            print(f"Abstractive summary: {summary}")
            print(f"Confidence: {confidence:.3f}")
        
        # Test statistics
        stats = summarizer.get_summary_stats()
        print(f"\nSummary Statistics:")
        print(f"  Total summaries: {stats['total_summaries']}")
        print(f"  Success rate: {stats['success_rate']:.2f}")
        print(f"  Average processing time: {stats['average_processing_time']:.2f}s")
        print(f"  Average summary length: {stats['average_summary_length']:.1f} words")
        
        # Test health status
        health = summarizer.get_health_status()
        print(f"\nHealth Status: {health['status']}")
        
    except Exception as e:
        print(f"Error in main: {e}")


if __name__ == "__main__":
    main()
