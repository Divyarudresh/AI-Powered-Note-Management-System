# NoteAura with AI Summarizer

A modern web application for managing notes with AI-powered summarization, built with Python Flask, SQLite, and Google Gemini API.

## Features

- Create, read, update, and delete notes
- **AI Note Summarizer** - Automatically summarize long notes into key points
- User authentication and authorization
- Category and tag management
- Todo list management
- Clean and responsive user interface
- Real-time updates
- Flash messages for user feedback
- Mobile-friendly design

## Prerequisites

- Python 3.7 or higher
- pip (Python package installer)
- Google Gemini API key (for AI summarization feature)

## Installation

1. Clone this repository or download the source code.

2. Create a virtual environment (recommended):
```bash
python -m venv venv
```

3. Activate the virtual environment:
- On Windows:
```bash
venv\Scripts\activate
```
- On macOS/Linux:
```bash
source venv/bin/activate
```

4. Install the required packages:
```bash
pip install -r requirements.txt
```

5. Set up Google Gemini API (for AI summarization):
   - Get your API key from [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Create a `.env` file in the project root
   - Add your API key: `GEMINI_API_KEY=your_api_key_here`
   - See `env_example.txt` for reference

## Running the Application

1. Make sure your virtual environment is activated.

2. Run the Flask application:
```bash
python app.py
```

3. Open your web browser and navigate to:
```
http://localhost:5000
```

## Usage

### Basic Note Management
- Click "Create New Note" to add a new note
- Click "Edit" on any note to modify its content
- Click "Delete" to remove a note
- Notes are automatically sorted by last updated time

### AI Note Summarizer
- **Summarize existing notes**: Click the "Summarize" button on any note card
- **Summarize while writing**: Use the "Summarize Content" button in the create/edit forms
- **Regenerate summaries**: Click "Regenerate Summary" to get a different summary
- **Copy summaries**: Use the "Copy Summary" button to copy to clipboard
- **Create summary notes**: Convert summaries into new notes

### Use Cases
- **Meeting notes**: Quickly extract key action items and decisions
- **Study materials**: Condense long research into main points
- **Research notes**: Summarize findings and conclusions
- **Long documents**: Break down complex content into digestible points

## Technologies Used

- Flask - Web framework
- SQLAlchemy - Database ORM
- SQLite - Database
- Google Gemini API - AI text summarization
- Bootstrap 5 - Frontend framework
- Bootstrap Icons - Icon library 