#!/usr/bin/env python3
"""
Advanced AI Note Summarizer Test Script
Tests all the new advanced summarization methods
"""

import sys
import os

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app import (
    extractive_summarize, keyword_summarize, bullet_point_summarize,
    abstractive_summarize, topic_modeling_summarize, sentiment_aware_summarize,
    entity_extraction_summarize, generate_wordcloud, advanced_summarize_text
)

import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def test_advanced_summarization():
    """Test all advanced summarization methods"""
    
    # Test content - a comprehensive meeting note
    test_content = """
    Quarterly Business Review Meeting - Q4 2024
    
    Date: December 15, 2024
    Attendees: Sarah Johnson (CEO), Mike Davis (CTO), Lisa Chen (CFO), John Smith (VP Sales)
    
    Executive Summary:
    Our Q4 performance exceeded expectations with 15% revenue growth and successful product launches.
    However, we face challenges with customer retention and need to address technical debt.
    
    Financial Performance:
    - Revenue: $2.5M (15% increase from Q3)
    - Profit margin: 28% (target was 25%)
    - Customer acquisition cost: $150 (down from $180)
    - Customer lifetime value: $2,200 (up from $1,900)
    
    Product Development:
    - Successfully launched mobile app v2.0 with 50,000 downloads
    - Completed AI-powered recommendation engine
    - Reduced app crash rate by 40%
    - Customer satisfaction score: 4.6/5.0
    
    Sales & Marketing:
    - Acquired 2,500 new customers (target: 2,000)
    - Launched successful social media campaign with 500K impressions
    - Partnership with TechCorp generated $300K in revenue
    - Sales team performance: 110% of quota
    
    Challenges & Issues:
    - Customer churn rate increased to 8% (target: 5%)
    - Technical debt affecting development velocity
    - Server downtime: 2.5 hours (target: <1 hour)
    - Team burnout concerns raised by 3 developers
    
    Action Items:
    1. Sarah: Review customer retention strategy by Jan 15
    2. Mike: Create technical debt reduction plan
    3. Lisa: Analyze churn reasons and propose solutions
    4. John: Implement customer feedback system
    
    Next Quarter Goals:
    - Reduce customer churn to 5%
    - Launch enterprise product
    - Achieve 20% revenue growth
    - Improve team satisfaction scores
    
    Budget Allocation:
    - R&D: 30% ($750K)
    - Marketing: 25% ($625K)
    - Sales: 20% ($500K)
    - Operations: 15% ($375K)
    - Other: 10% ($250K)
    
    Meeting concluded at 4:30 PM. Next review scheduled for March 15, 2025.
    """
    
    print("🧪 Testing Advanced AI Note Summarizer")
    print("=" * 60)
    
    methods = [
        ('Bullet Points', 'bullet'),
        ('Extractive', 'extractive'),
        ('Keyword-based', 'keyword'),
        ('Abstractive', 'abstractive'),
        ('Topic Modeling', 'topic'),
        ('Sentiment Analysis', 'sentiment'),
        ('Entity Extraction', 'entity')
    ]
    
    for method_name, method in methods:
        print(f"\n📋 Testing {method_name} Summarization:")
        print("-" * 40)
        
        try:
            if method == 'bullet':
                result = bullet_point_summarize(test_content)
            elif method == 'extractive':
                result = extractive_summarize(test_content, 5)
            elif method == 'keyword':
                result = keyword_summarize(test_content, 10)
            elif method == 'abstractive':
                result = abstractive_summarize(test_content, 3)
            elif method == 'topic':
                result = topic_modeling_summarize(test_content, 3)
            elif method == 'sentiment':
                result = sentiment_aware_summarize(test_content)
            elif method == 'entity':
                result = entity_extraction_summarize(test_content)
            
            print(result)
            print(f"✅ {method_name} completed successfully")
            
        except Exception as e:
            print(f"❌ Error in {method_name}: {str(e)}")
    
    # Test advanced summarization with visuals
    print(f"\n🎨 Testing Advanced Summarization with Visuals:")
    print("-" * 40)
    
    try:
        result = advanced_summarize_text(test_content, method='auto', include_visuals=True)
        
        if isinstance(result, dict):
            print("Summary:")
            print(result['summary'])
            print(f"\nMethod used: {result['method']}")
            
            if result['metadata']:
                print("\nMetadata:")
                for key, value in result['metadata'].items():
                    print(f"  {key}: {value}")
            
            if result['visuals'] and result['visuals'].get('wordcloud'):
                print("\n✅ Wordcloud generated successfully")
            else:
                print("\n⚠️ Wordcloud not available")
        else:
            print(result)
            
    except Exception as e:
        print(f"❌ Error in advanced summarization: {str(e)}")

def test_individual_methods():
    """Test individual methods with different content types"""
    
    print(f"\n🔬 Testing Different Content Types:")
    print("=" * 60)
    
    # Test content types
    content_types = {
        "Meeting Notes": """
        Team Standup Meeting - January 10, 2025
        
        Updates:
        - John: Completed user authentication module
        - Sarah: Working on database optimization
        - Mike: Fixed 3 critical bugs in production
        - Lisa: Started work on new feature
        
        Blockers:
        - Sarah needs help with performance issues
        - Mike waiting for design approval
        
        Action Items:
        - Schedule code review for authentication module
        - Set up performance monitoring
        - Update documentation
        """,
        
        "Research Paper": """
        Machine Learning Applications in Healthcare
        
        Abstract:
        This study examines the effectiveness of machine learning algorithms in predicting patient outcomes.
        We analyzed data from 10,000 patients across 5 hospitals using various ML models including
        Random Forest, Neural Networks, and Support Vector Machines.
        
        Results:
        - Random Forest achieved 85% accuracy
        - Neural Networks showed 87% accuracy
        - SVM performed at 82% accuracy
        - Ensemble methods reached 89% accuracy
        
        Conclusion:
        Machine learning shows significant promise in healthcare applications, with ensemble methods
        providing the best performance. Further research is needed in real-world clinical settings.
        """,
        
        "Product Review": """
        iPhone 15 Pro Review - Amazing Performance, Expensive Price
        
        Pros:
        - Incredible camera quality with 48MP sensor
        - A17 Pro chip is blazing fast
        - Beautiful titanium design
        - Excellent battery life
        
        Cons:
        - Very expensive at $999
        - Limited storage options
        - No significant design changes
        - Expensive accessories
        
        Overall Rating: 4.5/5
        The iPhone 15 Pro is an excellent phone with amazing performance, but the high price makes
        it hard to recommend for budget-conscious users.
        """
    }
    
    for content_type, content in content_types.items():
        print(f"\n📝 Testing {content_type}:")
        print("-" * 30)
        
        # Test sentiment analysis
        try:
            sentiment_result = sentiment_aware_summarize(content)
            print("Sentiment Analysis:")
            print(sentiment_result[:200] + "..." if len(sentiment_result) > 200 else sentiment_result)
        except Exception as e:
            print(f"❌ Sentiment analysis failed: {str(e)}")
        
        # Test entity extraction
        try:
            entity_result = entity_extraction_summarize(content)
            print("\nEntity Extraction:")
            print(entity_result[:200] + "..." if len(entity_result) > 200 else entity_result)
        except Exception as e:
            print(f"❌ Entity extraction failed: {str(e)}")

if __name__ == "__main__":
    print("🚀 Advanced AI Note Summarizer Test Suite")
    print("=" * 60)
    
    # Test basic methods
    test_advanced_summarization()
    
    # Test different content types
    test_individual_methods()
    
    print(f"\n🎉 All tests completed!")
    print(f"\nTo use these features in the web app:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Start the Flask app: python app.py")
    print("3. Create or edit a note and try different summarization methods")
    print("4. Enable visualizations to see wordclouds and metadata") 