#!/usr/bin/env python3
"""
Test script for the AI Note Summarizer feature
This script demonstrates how the summarization works without needing the full web interface.
"""

import os
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def test_summarization():
    """Test the AI summarization feature"""
    
    # Configure Google Gemini API
    GEMINI_API_KEY = os.getenv('AIzaSyCXd5MwgRh1sWxLxbbXyOdFcMLkG5u5jNo')
    if not GEMINI_API_KEY:
        print("❌ GEMINI_API_KEY not found in environment variables")
        print("Please create a .env file with your API key:")
        print("GEMINI_API_KEY=your_api_key_here")
        return False
    
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel('gemini-pro')
        print("✅ Gemini API configured successfully")
    except Exception as e:
        print(f"❌ Error configuring Gemini API: {e}")
        return False
    
    # Test content
    test_content = """
    Meeting Notes - Project Alpha Kickoff
    
    Date: July 27, 2024
    Attendees: John Smith, Sarah Johnson, Mike Davis, Lisa Chen
    
    Agenda:
    1. Project Overview
    2. Timeline Discussion
    3. Resource Allocation
    4. Risk Assessment
    5. Next Steps
    
    Discussion Points:
    
    Project Overview:
    - Project Alpha aims to develop a new customer relationship management system
    - Target completion date: December 2024
    - Budget: $500,000
    - Team size: 8 developers, 2 designers, 1 project manager
    
    Timeline Discussion:
    - Phase 1 (Requirements & Design): August-September
    - Phase 2 (Development): October-November
    - Phase 3 (Testing & Deployment): December
    - Each phase will have weekly check-ins and monthly reviews
    
    Resource Allocation:
    - Frontend development: 3 developers
    - Backend development: 3 developers
    - Database design: 1 developer
    - UI/UX design: 2 designers
    - Project management: 1 PM
    - Additional QA resources may be needed in Phase 3
    
    Risk Assessment:
    - High risk: Integration with existing legacy systems
    - Medium risk: Data migration from old CRM
    - Low risk: User training and adoption
    - Mitigation strategies discussed for each risk
    
    Next Steps:
    1. Finalize project charter by end of week
    2. Set up project management tools and workflows
    3. Schedule kickoff meeting with development team
    4. Begin stakeholder interviews for requirements gathering
    5. Create detailed project timeline with milestones
    
    Action Items:
    - John: Prepare project charter document
    - Sarah: Set up Jira project and configure workflows
    - Mike: Schedule development team kickoff meeting
    - Lisa: Create stakeholder interview schedule
    
    Questions/Concerns:
    - Need clarification on integration requirements with ERP system
    - Budget approval pending from finance department
    - Security requirements need to be defined
    
    Meeting concluded at 3:30 PM.
    """
    
    print("\n📝 Test Content:")
    print("=" * 50)
    print(test_content[:200] + "...")
    print("=" * 50)
    
    # Generate summary
    try:
        prompt = f"""
        Please summarize the following meeting notes into key points. 
        Make it concise and well-structured with bullet points.
        Focus on action items, decisions, and important information.
        
        Text to summarize:
        {test_content}
        """
        
        print("\n🤖 Generating AI Summary...")
        response = model.generate_content(prompt)
        summary = response.text.strip()
        
        print("\n✨ AI Summary:")
        print("=" * 50)
        print(summary)
        print("=" * 50)
        
        print("\n✅ Summarization test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error generating summary: {e}")
        return False

if __name__ == "__main__":
    print("🧪 Testing AI Note Summarizer")
    print("=" * 50)
    
    success = test_summarization()
    
    if success:
        print("\n🎉 All tests passed! The AI summarizer is working correctly.")
        print("\nTo use this feature in the web app:")
        print("1. Make sure your .env file has the GEMINI_API_KEY")
        print("2. Start the Flask app: python app.py")
        print("3. Create or edit a note and use the 'Summarize' button")
    else:
        print("\n❌ Tests failed. Please check your API key and try again.") 