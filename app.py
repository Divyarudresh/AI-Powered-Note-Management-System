import json
import urllib.parse
import urllib.request
import urllib.error
import socket

class WebTranslator:
    def __init__(self):
        self.languages = {
            # Common languages (names as displayed in UI)
            "English": "en",
            "Spanish": "es",
            "French": "fr",
            "German": "de",
            "Italian": "it",
            "Portuguese": "pt",
            "Russian": "ru",
            "Japanese": "ja",
            "Chinese (Simplified)": "zh-CN",
            "Chinese (Traditional)": "zh-TW",
            "Nepali": "ne",
            "Sinhala": "si",
            "Swahili": "sw",
            "Turkish": "tr",
            "Vietnamese": "vi",
            "Korean": "ko",
            "Dutch": "nl",
            "Greek": "el",
            "Polish": "pl",
            "Czech": "cs",
            "Swedish": "sv",
            "Danish": "da",
            "Finnish": "fi",
            "Hungarian": "hu",
            "Romanian": "ro",
            "Bulgarian": "bg",
            "Croatian": "hr",
            "Serbian": "sr",
            "Slovak": "sk",
            "Ukrainian": "uk",
            "Hebrew": "he",
            "Indonesian": "id",
            "Malay": "ms",
            "Thai": "th",
            # Indian and other regional languages
            "Hindi": "hi",
            "Arabic": "ar",
            "Tamil": "ta",
            "Telugu": "te",
            "Kannada": "kn",
            "Malayalam": "ml",
            "Bengali": "bn",
            "Punjabi": "pa",
            "Gujarati": "gu",
            "Marathi": "mr",
            "Urdu": "ur",
            "Odia": "or",
            "Assamese": "as",
            "Bhojpuri": "bho",
            "Rajasthani": "raj",
            "Maithili": "mai",
            "Sanskrit": "sa",
            "Kashmiri": "ks",
            "Sindhi": "sd",
            "Dogri": "doi",
            "Tulu": "tcy",
            "Manipuri": "mni",
            "Konkani": "kok",
            "Khasi": "kha",
            "Garo": "grt",
            "Mizo": "lus",  
            "Bhili/Bhilodi": "bhb",
            "Bodo": "brx",
            "Santhali": "sat"
            
        }

    def translate(self, text: str, target_language_name: str, source_language_name: str | None = None) -> str:
        """Translate text using Google (unofficial) with MyMemory fallback.
        
        Parameters:
            text: Input text
            target_language_name: Human-readable language name from self.languages
            source_language_name: Optional human-readable source language; defaults to auto-detect
        """
        if target_language_name not in self.languages:
            raise ValueError(f"Target language '{target_language_name}' is not supported.")

        target_lang = self.languages[target_language_name]
        source_lang = None
        if source_language_name:
            if source_language_name == "Auto Detect":
                source_lang = "auto"
            elif source_language_name in self.languages:
                source_lang = self.languages[source_language_name]
            else:
                raise ValueError(f"Source language '{source_language_name}' is not supported.")
        else:
            source_lang = "auto"

        # Try Google first, then fallback to MyMemory
        try:
            return self.translate_via_google(text, source_lang, target_lang)
        except Exception:
            return self.translate_via_mymemory(text, source_lang, target_lang)

    def translate_via_google(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translate using Google Translate (unofficial public endpoint)."""
        encoded_text = urllib.parse.quote(text)
        url = (
            "https://translate.googleapis.com/translate_a/single?client=gtx"
            f"&sl={source_lang}&tl={target_lang}&dt=t&q={encoded_text}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=15) as response:
                data = json.loads(response.read().decode("utf-8"))
                if data and data[0]:
                    translated_text = ""
                    for part in data[0]:
                        if part and part[0]:
                            translated_text += part[0]
                    if translated_text:
                        return translated_text
        except urllib.error.URLError as e:
            raise RuntimeError("Network error during Google Translate (possible DNS/connection issue)") from e
        except socket.gaierror as e:
            raise RuntimeError("DNS resolution failed while contacting Google Translate") from e
        raise RuntimeError("Google Translate returned no result")

    def translate_via_mymemory(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translate using MyMemory API as fallback."""
        if source_lang in (None, "auto"):
            source_lang = "en"
        base_url = "https://api.mymemory.translated.net/get"
        params = urllib.parse.urlencode({
            "q": text,
            "langpair": f"{source_lang}|{target_lang}",
        })
        req = urllib.request.Request(f"{base_url}?{params}", headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=15) as response:
                data = json.loads(response.read().decode("utf-8"))
                if "responseData" in data and "translatedText" in data["responseData"]:
                    return data["responseData"]["translatedText"]
                raise RuntimeError("MyMemory returned unexpected response")
        except urllib.error.URLError as e:
            raise RuntimeError("Network error during MyMemory request (possible DNS/connection issue)") from e
        except socket.gaierror as e:
            raise RuntimeError("DNS resolution failed while contacting MyMemory API") from e


if __name__ == "__main__":
    translator = WebTranslator()
    text_to_translate = "Hello, how are you?"
    target_language = "Tamil"

    try:
        translation = translator.translate(text_to_translate, target_language)
        print(f"Original: {text_to_translate}")
        print(f"Translated ({target_language}): {translation}")
    except Exception as e:
        print(f"Error: {e}")

from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
import markdown2
import re
import os
import google.genai as genai
from dotenv import load_dotenv
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.probability import FreqDist
import re
from collections import Counter
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from textblob import TextBlob
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import io
import base64
from PIL import Image
import tempfile
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"D:\\app\\tesseract.exe"
import speech_recognition as sr
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from io import BytesIO
import yt_dlp
import requests
import html
import xml.etree.ElementTree as ET
import time
import random
  
# Load environment variables
load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_secret_key_here'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///notes.db'

# Custom template filter for newlines to <br> tags
@app.template_filter('nl2br')
def nl2br_filter(text):
    return text.replace('\n', '<br>') if text else ''

# Configure Google Gemini API
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY', 'AIzaSyCXd5MwgRh1sWxLxbbXyOdFcMLkG5u5jNo')
GEMINI_MODEL_NAME = 'gemini-2.5-flash-lite'
if GEMINI_API_KEY:
    try:
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    except Exception as e:
        gemini_client = None
        print(f"Warning: Failed to initialize Gemini client: {e}")
else:
    gemini_client = None

# Download NLTK data for summarization
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Note: spaCy removed for simplicity - using TextBlob for entity extraction instead

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Models
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(128))
    notes = db.relationship('Note', backref='author', lazy=True)
    todos = db.relationship('Todo', backref='author', lazy=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Category(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(50), nullable=False)
    notes = db.relationship('Note', backref='category', lazy=True)
    todos = db.relationship('Todo', backref='category', lazy=True)

class Note(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(100), nullable=False)
    content = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    category_id = db.Column(db.Integer, db.ForeignKey('category.id'))
    is_public = db.Column(db.Boolean, default=False)
    tags = db.Column(db.String(200))

class Todo(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(100), nullable=False)
    description = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    due_date = db.Column(db.DateTime)
    completed = db.Column(db.Boolean, default=False)
    priority = db.Column(db.Integer, default=0)  # 0: Low, 1: Medium, 2: High
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    category_id = db.Column(db.Integer, db.ForeignKey('category.id'))

@login_manager.user_loader
def load_user(user_id):
    if not user_id:
        return None
    try:
        # Use Session.get to avoid SQLAlchemy Query.get legacy warning
        return db.session.get(User, int(user_id))
    except (ValueError, TypeError):
        # If casting to int fails, attempt to fetch with the original value
        return db.session.get(User, user_id)

# Routes
@app.route('/')
def index():
    search_query = request.args.get('search', '')
    category_id = request.args.get('category', type=int)
    
    query = Note.query
    if search_query:
        query = query.filter(
            (Note.title.ilike(f'%{search_query}%')) |
            (Note.content.ilike(f'%{search_query}%')) |
            (Note.tags.ilike(f'%{search_query}%'))
        )
    if category_id:
        query = query.filter_by(category_id=category_id)
    
    if current_user.is_authenticated:
        notes = query.filter(
            (Note.user_id == current_user.id) |
            (Note.is_public == True)
        ).order_by(Note.updated_at.desc()).all()
    else:
        notes = query.filter_by(is_public=True).order_by(Note.updated_at.desc()).all()
    
    categories = Category.query.all()
    languages = list(WebTranslator().languages.keys())
    return render_template('index.html', notes=notes, categories=categories, 
                         search_query=search_query, selected_category=category_id,
                         languages=languages)

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        
        if User.query.filter_by(username=username).first():
            flash('Username already exists', 'error')
            return redirect(url_for('register'))
        
        if User.query.filter_by(email=email).first():
            flash('Email already registered', 'error')
            return redirect(url_for('register'))
        
        user = User(username=username, email=email)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            login_user(user)
            flash('Logged in successfully!', 'success')
            return redirect(url_for('index'))
        
        flash('Invalid username or password', 'error')
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('Logged out successfully!', 'success')
    return redirect(url_for('index'))

@app.route('/create', methods=['GET', 'POST'])
@login_required
def create():
    if request.method == 'POST':
        title = request.form['title']
        content = request.form['content']
        category_id = request.form.get('category_id', type=int)
        tags = request.form.get('tags', '')
        is_public = 'is_public' in request.form
        
        if not title or not content:
            flash('Title and content are required!', 'error')
            return redirect(url_for('create'))
        
        note = Note(
            title=title,
            content=content,
            user_id=current_user.id,
            category_id=category_id,
            tags=tags,
            is_public=is_public
        )
        db.session.add(note)
        db.session.commit()
        flash('Note created successfully!', 'success')
        return redirect(url_for('index'))
    
    categories = Category.query.all()
    return render_template('create.html', categories=categories)

@app.route('/edit/<int:id>', methods=['GET', 'POST'])
@login_required
def edit(id):
    note = Note.query.get_or_404(id)
    if note.user_id != current_user.id:
        flash('You do not have permission to edit this note', 'error')
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        title = request.form['title']
        content = request.form['content']
        category_id = request.form.get('category_id', type=int)
        tags = request.form.get('tags', '')
        is_public = 'is_public' in request.form
        
        if not title or not content:
            flash('Title and content are required!', 'error')
            return redirect(url_for('edit', id=id))
        
        note.title = title
        note.content = content
        note.category_id = category_id
        note.tags = tags
        note.is_public = is_public
        db.session.commit()
        flash('Note updated successfully!', 'success')
        return redirect(url_for('index'))
    
    categories = Category.query.all()
    return render_template('edit.html', note=note, categories=categories)

@app.route('/delete/<int:id>')
@login_required
def delete(id):
    note = Note.query.get_or_404(id)
    if note.user_id != current_user.id:
        flash('You do not have permission to delete this note', 'error')
        return redirect(url_for('index'))
    
    db.session.delete(note)
    db.session.commit()
    flash('Note deleted successfully!', 'success')
    return redirect(url_for('index'))

@app.route('/preview/<int:id>')
def preview(id):
    note = Note.query.get_or_404(id)
    if not note.is_public and (not current_user.is_authenticated or note.user_id != current_user.id):
        flash('You do not have permission to view this note', 'error')
        return redirect(url_for('index'))
    
    html_content = markdown2.markdown(note.content)

    # Optional inline translation beside preview via query param: ?translate_to=Tamil
    translated_text = None
    translate_error = None
    translate_to = request.args.get('translate_to')
    if translate_to:
        try:
            translator = WebTranslator()
            translated_text = translator.translate(note.content, translate_to)
        except Exception as e:
            translate_error = str(e)

    return render_template(
        'preview.html',
        note=note,
        html_content=html_content,
        translated_text=translated_text,
        translate_to=translate_to,
        translate_error=translate_error,
    )

@app.route('/api/translate', methods=['POST'])
@login_required
def api_translate():
    try:
        payload = request.get_json(silent=True) or {}
        text = payload.get('text', '')
        target_language_name = payload.get('target_language')
        source_language_name = payload.get('source_language')

        note_id = payload.get('note_id')
        if note_id and not text:
            note = Note.query.get_or_404(int(note_id))
            if note.user_id != current_user.id:
                return jsonify({'error': 'Permission denied'}), 403
            text = note.content

        if not text:
            return jsonify({'error': 'No text provided'}), 400
        if not target_language_name:
            return jsonify({'error': 'No target language provided'}), 400

        translator = WebTranslator()
        translated = translator.translate(text, target_language_name, source_language_name)
        return jsonify({
            'translated_text': translated,
            'target_language': target_language_name
        })
    except ValueError as ve:
        return jsonify({'error': str(ve)}), 400
    except Exception as e:
        return jsonify({'error': f'Translation failed: {str(e)}'}), 500

@app.route('/categories')
@login_required
def manage_categories():
    categories = Category.query.all()
    return render_template('categories.html', categories=categories)

@app.route('/category/add', methods=['POST'])
@login_required
def add_category():
    name = request.form.get('name')
    if name:
        category = Category(name=name)
        db.session.add(category)
        db.session.commit()
        flash('Category added successfully!', 'success')
    return redirect(url_for('manage_categories'))

@app.route('/category/delete/<int:id>')
@login_required
def delete_category(id):
    category = Category.query.get_or_404(id)
    if category.notes:
        flash('Cannot delete category with associated notes', 'error')
    else:
        db.session.delete(category)
        db.session.commit()
        flash('Category deleted successfully!', 'success')
    return redirect(url_for('manage_categories'))

@app.route('/todos')
@login_required
def todos():
    category_id = request.args.get('category', type=int)
    show_completed = request.args.get('show_completed', type=bool)
    
    query = Todo.query.filter_by(user_id=current_user.id)
    if category_id:
        query = query.filter_by(category_id=category_id)
    if not show_completed:
        query = query.filter_by(completed=False)
    
    todos = query.order_by(Todo.priority.desc(), Todo.due_date.asc()).all()
    categories = Category.query.all()
    return render_template('todos.html', todos=todos, categories=categories, 
                         selected_category=category_id, show_completed=show_completed)

@app.route('/todo/add', methods=['POST'])
@login_required
def add_todo():
    title = request.form.get('title')
    description = request.form.get('description')
    due_date_str = request.form.get('due_date')
    priority = request.form.get('priority', type=int)
    category_id = request.form.get('category_id', type=int)
    
    if not title:
        flash('Title is required!', 'error')
        return redirect(url_for('todos'))
    
    due_date = None
    if due_date_str:
        try:
            due_date = datetime.strptime(due_date_str, '%Y-%m-%d')
        except ValueError:
            flash('Invalid date format', 'error')
            return redirect(url_for('todos'))
    
    todo = Todo(
        title=title,
        description=description,
        due_date=due_date,
        priority=priority or 0,
        category_id=category_id,
        user_id=current_user.id
    )
    
    db.session.add(todo)
    db.session.commit()
    flash('Todo added successfully!', 'success')
    return redirect(url_for('todos'))

@app.route('/todo/<int:id>/toggle')
@login_required
def toggle_todo(id):
    todo = Todo.query.get_or_404(id)
    if todo.user_id != current_user.id:
        flash('You do not have permission to modify this todo', 'error')
        return redirect(url_for('todos'))
    
    todo.completed = not todo.completed
    db.session.commit()
    flash('Todo status updated!', 'success')
    return redirect(url_for('todos'))

@app.route('/todo/<int:id>/edit', methods=['POST'])
@login_required
def edit_todo(id):
    todo = Todo.query.get_or_404(id)
    if todo.user_id != current_user.id:
        flash('You do not have permission to edit this todo', 'error')
        return redirect(url_for('todos'))
    
    title = request.form.get('title')
    description = request.form.get('description')
    due_date_str = request.form.get('due_date')
    priority = request.form.get('priority', type=int)
    category_id = request.form.get('category_id', type=int)
    
    if not title:
        flash('Title is required!', 'error')
        return redirect(url_for('todos'))
    
    due_date = None
    if due_date_str:
        try:
            due_date = datetime.strptime(due_date_str, '%Y-%m-%d')
        except ValueError:
            flash('Invalid date format', 'error')
            return redirect(url_for('todos'))
    
    todo.title = title
    todo.description = description
    todo.due_date = due_date
    todo.priority = priority or 0
    todo.category_id = category_id
    
    db.session.commit()
    flash('Todo updated successfully!', 'success')
    return redirect(url_for('todos'))

@app.route('/todo/<int:id>/delete')
@login_required
def delete_todo(id):
    todo = Todo.query.get_or_404(id)
    if todo.user_id != current_user.id:
        flash('You do not have permission to delete this todo', 'error')
        return redirect(url_for('todos'))
    
    db.session.delete(todo)
    db.session.commit()
    flash('Todo deleted successfully!', 'success')
    return redirect(url_for('todos'))

def extractive_summarize(text, max_sentences=5):
    """Extractive summarization using NLTK"""
    try:
        # Tokenize into sentences
        sentences = sent_tokenize(text)
        
        # Remove very short sentences
        sentences = [s for s in sentences if len(s.split()) > 3]
        
        if len(sentences) <= max_sentences:
            return text
        
        # Tokenize words and remove stopwords
        stop_words = set(stopwords.words('english'))
        word_tokens = word_tokenize(text.lower())
        filtered_words = [word for word in word_tokens if word.isalnum() and word not in stop_words]
        
        # Calculate word frequencies
        freq_dist = FreqDist(filtered_words)
        
        # Score sentences based on word frequency
        sentence_scores = {}
        for sentence in sentences:
            words = word_tokenize(sentence.lower())
            score = sum(freq_dist[word] for word in words if word.isalnum())
            sentence_scores[sentence] = score
        
        # Get top sentences
        top_sentences = sorted(sentence_scores.items(), key=lambda x: x[1], reverse=True)[:max_sentences]
        top_sentences = [s[0] for s in sorted(top_sentences, key=lambda x: sentences.index(x[0]))]
        
        return ' '.join(top_sentences)
    except Exception as e:
        return f"Error in extractive summarization: {str(e)}"

def keyword_summarize(text, max_keywords=10):
    """Keyword-based summarization"""
    try:
        # Tokenize and clean text
        words = word_tokenize(text.lower())
        stop_words = set(stopwords.words('english'))
        filtered_words = [word for word in words if word.isalnum() and word not in stop_words and len(word) > 2]
        
        # Get most common words
        word_freq = Counter(filtered_words)
        keywords = word_freq.most_common(max_keywords)
        
        # Extract sentences containing keywords
        sentences = sent_tokenize(text)
        keyword_sentences = []
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            if any(keyword in sentence_lower for keyword, _ in keywords[:5]):
                keyword_sentences.append(sentence)
        
        if keyword_sentences:
            return ' '.join(keyword_sentences[:3])
        else:
            return extractive_summarize(text, 3)
    except Exception as e:
        return f"Error in keyword summarization: {str(e)}"

def bullet_point_summarize(text):
    """Create bullet point summary from key sentences"""
    try:
        # Get extractive summary
        summary = extractive_summarize(text, 5)
        sentences = sent_tokenize(summary)
        
        # Convert to bullet points
        bullet_points = []
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                # Clean up the sentence
                sentence = re.sub(r'^\d+\.\s*', '', sentence)  # Remove numbering
                bullet_points.append(f"• {sentence}")
        
        return '\n'.join(bullet_points)
    except Exception as e:
        return f"Error in bullet point summarization: {str(e)}"

def abstractive_summarize(text, max_sentences=3):
    """Abstractive summarization using sentence transformation"""
    try:
        sentences = sent_tokenize(text)
        if len(sentences) <= max_sentences:
            return text
        
        # Use TextBlob for basic abstractive summarization
        blob = TextBlob(text)
        
        # Get noun phrases and key concepts
        noun_phrases = list(blob.noun_phrases)
        
        # Create abstractive summary by combining key concepts
        summary_sentences = []
        for sentence in sentences[:max_sentences]:
            # Enhance sentence with key concepts
            enhanced = sentence
            for phrase in noun_phrases[:3]:  # Use top 3 noun phrases
                if phrase.lower() not in sentence.lower():
                    enhanced += f" (related to {phrase})"
            summary_sentences.append(enhanced)
        
        return ' '.join(summary_sentences)
    except Exception as e:
        return f"Error in abstractive summarization: {str(e)}"

def topic_modeling_summarize(text, num_topics=3):
    """Topic modeling using LDA"""
    try:
        sentences = sent_tokenize(text)
        if len(sentences) < 3:
            return text
        
        # Preprocess text
        stop_words = set(stopwords.words('english'))
        processed_sentences = []
        
        for sentence in sentences:
            words = word_tokenize(sentence.lower())
            words = [word for word in words if word.isalnum() and word not in stop_words and len(word) > 2]
            processed_sentences.append(' '.join(words))
        
        # Create TF-IDF vectorizer
        vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(processed_sentences)
        
        # Apply LDA
        lda = LatentDirichletAllocation(n_components=num_topics, random_state=42)
        lda.fit(tfidf_matrix)
        
        # Get topic words
        feature_names = vectorizer.get_feature_names_out()
        topics = []
        
        for topic_idx, topic in enumerate(lda.components_):
            top_words = [feature_names[i] for i in topic.argsort()[-5:]]
            topics.append(f"Topic {topic_idx + 1}: {', '.join(top_words)}")
        
        # Get representative sentences for each topic
        topic_sentences = []
        for topic_idx in range(num_topics):
            topic_dist = lda.transform(tfidf_matrix)[:, topic_idx]
            best_sentence_idx = topic_dist.argmax()
            if best_sentence_idx < len(sentences):
                topic_sentences.append(sentences[best_sentence_idx])
        
        summary = "Topics identified:\n" + '\n'.join(topics) + "\n\nKey sentences:\n" + '\n'.join(topic_sentences)
        return summary
    except Exception as e:
        return f"Error in topic modeling: {str(e)}"

def sentiment_aware_summarize(text):
    """Sentiment-aware summarization"""
    try:
        if not text or len(text.strip()) < 10:
            return "Text is too short for sentiment analysis."
        
        sentences = sent_tokenize(text)
        if len(sentences) < 2:
            return text
        
        # Analyze sentiment for each sentence
        sentence_sentiments = []
        for sentence in sentences:
            try:
                blob = TextBlob(sentence)
                sentiment = blob.sentiment.polarity
                sentence_sentiments.append((sentence, sentiment))
            except Exception:
                # If TextBlob fails for a sentence, skip it
                continue
        
        if not sentence_sentiments:
            return "Unable to analyze sentiment for this text."
        
        # Categorize sentences by sentiment
        positive_sentences = [s for s, pol in sentence_sentiments if pol > 0.1]
        negative_sentences = [s for s, pol in sentence_sentiments if pol < -0.1]
        neutral_sentences = [s for s, pol in sentence_sentiments if -0.1 <= pol <= 0.1]
        
        # Create sentiment-aware summary
        summary_parts = []
        
        # Overall sentiment
        try:
            overall_blob = TextBlob(text)
            overall_sentiment = overall_blob.sentiment.polarity
            sentiment_label = "Positive" if overall_sentiment > 0.1 else "Negative" if overall_sentiment < -0.1 else "Neutral"
            summary_parts.append(f"Overall Sentiment: {sentiment_label} ({overall_sentiment:.2f})")
        except Exception:
            summary_parts.append("Overall Sentiment: Unable to determine")
        
        if positive_sentences:
            summary_parts.append("\n🌟 Positive Points:")
            summary_parts.extend([f"• {s}" for s in positive_sentences[:2]])
        
        if negative_sentences:
            summary_parts.append("\n⚠️ Concerns/Issues:")
            summary_parts.extend([f"• {s}" for s in negative_sentences[:2]])
        
        if neutral_sentences:
            summary_parts.append("\n📋 Key Information:")
            summary_parts.extend([f"• {s}" for s in neutral_sentences[:2]])
        
        # If no categories have sentences, provide a fallback
        if len(summary_parts) <= 1:
            summary_parts.append("\n📋 Key Information:")
            summary_parts.extend([f"• {s}" for s in sentences[:3]])
        
        return '\n'.join(summary_parts)
    except Exception as e:
        return f"Error in sentiment analysis: {str(e)}"

def entity_extraction_summarize(text):
    """Entity-based summarization using TextBlob"""
    try:
        if not text or len(text.strip()) < 10:
            return "Text is too short for entity extraction."
        
        blob = TextBlob(text)
        
        # Extract noun phrases (entities)
        try:
            noun_phrases = list(blob.noun_phrases)
        except Exception:
            noun_phrases = []
        
        # Extract sentences containing noun phrases
        sentences = sent_tokenize(text)
        entity_sentences = []
        
        for sentence in sentences:
            try:
                sentence_blob = TextBlob(sentence)
                if len(sentence_blob.noun_phrases) > 0:
                    entity_sentences.append(sentence)
            except Exception:
                continue
        
        # Categorize entities by frequency
        entity_freq = Counter(noun_phrases)
        top_entities = entity_freq.most_common(10)
        
        # Create entity-based summary
        summary_parts = ["🔍 Key Entities Found:"]
        
        if top_entities:
            summary_parts.append("\nMost Mentioned:")
            for entity, count in top_entities[:5]:
                summary_parts.append(f"• {entity} (mentioned {count} times)")
        else:
            summary_parts.append("\nNo specific entities found.")
        
        summary_parts.append("\n📝 Key Sentences with Entities:")
        if entity_sentences:
            for sentence in entity_sentences[:3]:
                summary_parts.append(f"• {sentence}")
        else:
            summary_parts.append("• No sentences with specific entities found.")
            # Fallback to extractive summary
            fallback_summary = extractive_summarize(text, 3)
            summary_parts.append(f"• {fallback_summary}")
        
        return '\n'.join(summary_parts)
    except Exception as e:
        return f"Error in entity extraction: {str(e)}"

def generate_wordcloud(text):
    """Generate wordcloud visualization"""
    try:
        # Clean text
        words = word_tokenize(text.lower())
        stop_words = set(stopwords.words('english'))
        filtered_words = [word for word in words if word.isalnum() and word not in stop_words and len(word) > 2]
        text_for_wordcloud = ' '.join(filtered_words)
        
        # Generate wordcloud
        wordcloud = WordCloud(width=400, height=200, background_color='white').generate(text_for_wordcloud)
        
        # Convert to base64 for web display
        img_buffer = io.BytesIO()
        plt.figure(figsize=(8, 4))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(img_buffer, format='png', bbox_inches='tight', dpi=150)
        plt.close()
        
        img_buffer.seek(0)
        img_str = base64.b64encode(img_buffer.getvalue()).decode()
        return f"data:image/png;base64,{img_str}"
    except Exception as e:
        return None

def advanced_summarize_text(text, max_length=2000, method='auto', include_visuals=False):
    """Advanced summarization with multiple methods"""
    if not text or len(text.strip()) < 50:
        return "Text is too short to summarize effectively."
    
    result = {
        'summary': '',
        'method': method,
        'visuals': {},
        'metadata': {}
    }
    
    # Try Gemini API first if available
    if gemini_client and method in ['auto', 'gemini']:
        try:
            prompt = f"""
            Please summarize the following text into key points. 
            Make it concise and well-structured with bullet points.
            Keep the summary under {max_length} characters.
            
            Text to summarize:
            {text}
            """
            
            response = gemini_client.models.generate_content(model=GEMINI_MODEL_NAME, contents=prompt)
            result['summary'] = response.text.strip()
            result['method'] = 'gemini'
        except Exception as e:
            if method == 'gemini':
                result['summary'] = f"Error generating summary: {str(e)}"
            # Fall back to local methods
    
    # Use local summarization methods
    if not result['summary'] or method != 'gemini':
        if method in ['auto', 'bullet']:
            result['summary'] = bullet_point_summarize(text)
        elif method == 'extractive':
            result['summary'] = extractive_summarize(text, 5)
        elif method == 'keyword':
            result['summary'] = keyword_summarize(text, 10)
        elif method == 'abstractive':
            result['summary'] = abstractive_summarize(text, 3)
        elif method == 'topic':
            result['summary'] = topic_modeling_summarize(text, 3)
        elif method == 'sentiment':
            result['summary'] = sentiment_aware_summarize(text)
        elif method == 'entity':
            result['summary'] = entity_extraction_summarize(text)
        else:
            result['summary'] = bullet_point_summarize(text)
    
    # Add metadata and visuals
    if include_visuals:
        result['visuals']['wordcloud'] = generate_wordcloud(text)
        
        # Add text statistics
        blob = TextBlob(text)
        result['metadata'] = {
            'word_count': len(text.split()),
            'sentence_count': len(sent_tokenize(text)),
            'sentiment': blob.sentiment.polarity,
            'subjectivity': blob.sentiment.subjectivity,
            'reading_time': len(text.split()) // 200  # Rough estimate
        }
    
    return result

def summarize_text(text, max_length=2000, method='auto'):
    """Backward compatibility wrapper"""
    result = advanced_summarize_text(text, max_length, method, include_visuals=False)
    if isinstance(result, dict):
        return result['summary']
    return result

@app.route('/summarize', methods=['POST'])
@login_required
def summarize_note():
    """Summarize a note using AI"""
    note_id = request.form.get('note_id', type=int)
    content = request.form.get('content', '')
    method = request.form.get('method', 'auto')
    max_length = request.form.get('max_length', type=int) or 2000
    include_visuals = request.form.get('include_visuals', 'false').lower() == 'true'
    
    if note_id:
        note = Note.query.get_or_404(note_id)
        if note.user_id != current_user.id:
            return jsonify({'error': 'Permission denied'}), 403
        content = note.content
    
    if not content:
        return jsonify({'error': 'No content to summarize'}), 400
    
    result = advanced_summarize_text(content, max_length=max_length, method=method, include_visuals=include_visuals)
    return jsonify(result)

@app.route('/summarize/<int:id>')
@login_required
def summarize_note_page(id):
    """Display summarization page for a specific note"""
    note = Note.query.get_or_404(id)
    if note.user_id != current_user.id:
        flash('You do not have permission to view this note', 'error')
        return redirect(url_for('index'))
    
    summary = summarize_text(note.content)
    return render_template('summarize.html', note=note, summary=summary)








@app.route('/image_to_text', methods=['GET', 'POST'])
@login_required
def image_to_text():
    extracted_text = None
    error = None
    if request.method == 'POST':
        if 'image' not in request.files:
            error = 'No file part'
        else:
            file = request.files['image']
            if file.filename == '':
                error = 'No selected file'
            else:
                try:
                    img = Image.open(file.stream).convert('L')  # Grayscale
                    # Binarize (thresholding)
                    img = img.point(lambda x: 0 if x < 140 else 255, '1')
                    custom_config = r'--oem 3 --psm 6'
                    extracted_text = pytesseract.image_to_string(img, lang='eng', config=custom_config)
                except Exception as e:
                    error = f'Error processing image: {str(e)}'
    return render_template('image_to_text.html', extracted_text=extracted_text, error=error)

@app.route('/add_note_from_image_text', methods=['POST'])
@login_required
def add_note_from_image_text():
    text = request.form.get('extracted_text')
    if text:
        note = Note(
            title="Extracted Image Text Note",
            content=text,
            user_id=current_user.id
        )
        db.session.add(note)
        db.session.commit()
        flash('Note created from extracted image text!', 'success')
    else:
        flash('No text to add as note.', 'error')
    return redirect(url_for('index'))

@app.route('/ocr_image_api', methods=['POST'])
@login_required
def ocr_image_api():
    if 'image' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    try:
        img = Image.open(file.stream).convert('L')
        img = img.point(lambda x: 0 if x < 140 else 255, '1')
        custom_config = r'--oem 3 --psm 6'
        text = pytesseract.image_to_string(img, lang='eng', config=custom_config)
        return jsonify({'text': text})
    except Exception as e:
        return jsonify({'error': f'Error processing image: {str(e)}'}), 500

@app.route('/api/stt', methods=['POST'])
@login_required
def api_stt():
    """Accept a WAV audio file and return transcribed text using SpeechRecognition (Google)."""
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400
    file = request.files['audio']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400
    language = request.form.get('language', 'en-US')
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
            file.save(tmp.name)
            temp_path = tmp.name
        recognizer = sr.Recognizer()
        with sr.AudioFile(temp_path) as source:
            audio = recognizer.record(source)
        try:
            text = recognizer.recognize_google(audio, language=language)
        except sr.UnknownValueError:
            text = ''
        except sr.RequestError as e:
            return jsonify({'error': f'STT request failed: {e}'}), 502
        finally:
            try:
                os.unlink(temp_path)
            except Exception:
                pass
        return jsonify({'text': text})
    except Exception as e:
        return jsonify({'error': f'STT failed: {str(e)}'}), 500

@app.route('/api/handwritten_extract', methods=['POST'])
@login_required
def api_handwritten_extract():
    """Extract handwritten text from uploaded image using Gemini AI."""
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        # Check if Gemini API is available
        if not gemini_client:
            return jsonify({'error': 'Gemini API not configured. Please set GEMINI_API_KEY in environment variables.'}), 500
        
        # Open and process the image
        img = Image.open(file.stream)
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Use Gemini to extract handwritten text
        prompt = """Extract all the handwritten text from this image accurately. 
        Return only the text without any additional commentary, formatting, or markdown.
        Preserve the original line breaks and spacing as much as possible.
        If the image contains printed text mixed with handwritten text, extract both but clearly indicate which is handwritten."""
        
        response = gemini_client.models.generate_content(model=GEMINI_MODEL_NAME, contents=[prompt, img])
        extracted_text = response.text
        
        # Clean the text (remove markdown formatting)
        cleaned_text = clean_extracted_text(extracted_text)
        
        return jsonify({
            'text': cleaned_text,
            'success': True
        })
        
    except Exception as e:
        return jsonify({'error': f'Error extracting handwritten text: {str(e)}'}), 500

def clean_extracted_text(text):
    """Clean extracted text by removing markdown formatting"""
    import re
    # Remove bold markers
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    # Remove italic markers
    text = re.sub(r'\*(.*?)\*', r'\1', text)
    # Remove code blocks
    text = re.sub(r'`{1,3}', '', text)
    # Remove excessive whitespace
    text = re.sub(r'\n\s*\n', '\n\n', text)
    return text.strip()

@app.route('/download_note_pdf/<int:id>')
@login_required
def download_note_pdf(id):
    """Download a note as PDF"""
    note = Note.query.get_or_404(id)
    
    # Check permissions
    if not note.is_public and note.user_id != current_user.id:
        flash('You do not have permission to download this note', 'error')
        return redirect(url_for('index'))
    
    # Register Unicode fonts for better character support
    try:
        # Try to register system fonts that support Unicode
        import platform
        system = platform.system()
        
        if system == "Windows":
            # Windows system fonts
            try:
                pdfmetrics.registerFont(TTFont('DejaVuSans', 'C:/Windows/Fonts/dejavu/DejaVuSans.ttf'))
                pdfmetrics.registerFont(TTFont('DejaVuSans-Bold', 'C:/Windows/Fonts/dejavu/DejaVuSans-Bold.ttf'))
                unicode_font = 'DejaVuSans'
                unicode_font_bold = 'DejaVuSans-Bold'
            except:
                # Fallback to Arial Unicode MS if available
                try:
                    pdfmetrics.registerFont(TTFont('ArialUnicode', 'C:/Windows/Fonts/ARIALUNI.TTF'))
                    unicode_font = 'ArialUnicode'
                    unicode_font_bold = 'ArialUnicode'
                except:
                    # Use built-in fonts as last resort
                    unicode_font = 'Helvetica'
                    unicode_font_bold = 'Helvetica-Bold'
        else:
            # Linux/Mac - try common fonts
            try:
                pdfmetrics.registerFont(TTFont('DejaVuSans', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
                unicode_font = 'DejaVuSans'
                unicode_font_bold = 'DejaVuSans'
            except:
                unicode_font = 'Helvetica'
                unicode_font_bold = 'Helvetica-Bold'
    except:
        # Fallback to built-in fonts
        unicode_font = 'Helvetica'
        unicode_font_bold = 'Helvetica-Bold'
    
    # Create PDF in memory
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=72, leftMargin=72, 
                           topMargin=72, bottomMargin=18)
    
    # Get styles with Unicode font support
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontName=unicode_font_bold,
        fontSize=18,
        spaceAfter=30,
        alignment=TA_CENTER,
        textColor=colors.darkblue
    )
    
    content_style = ParagraphStyle(
        'CustomContent',
        parent=styles['Normal'],
        fontName=unicode_font,
        fontSize=12,
        spaceAfter=12,
        alignment=TA_LEFT
    )
    
    meta_style = ParagraphStyle(
        'MetaInfo',
        parent=styles['Normal'],
        fontName=unicode_font,
        fontSize=10,
        spaceAfter=6,
        alignment=TA_LEFT,
        textColor=colors.grey
    )
    
    # Build PDF content
    story = []
    
    # Title
    story.append(Paragraph(note.title, title_style))
    story.append(Spacer(1, 12))
    
    # Metadata
    category_name = note.category.name if note.category else "No Category"
    story.append(Paragraph(f"<b>Category:</b> {category_name}", meta_style))
    story.append(Paragraph(f"<b>Author:</b> {note.author.username}", meta_style))
    story.append(Paragraph(f"<b>Created:</b> {note.created_at.strftime('%B %d, %Y at %I:%M %p')}", meta_style))
    if note.updated_at != note.created_at:
        story.append(Paragraph(f"<b>Updated:</b> {note.updated_at.strftime('%B %d, %Y at %I:%M %p')}", meta_style))
    if note.tags:
        story.append(Paragraph(f"<b>Tags:</b> {note.tags}", meta_style))
    story.append(Paragraph(f"<b>Status:</b> {'Public' if note.is_public else 'Private'}", meta_style))
    story.append(Spacer(1, 20))
    
    # Content
    # Convert markdown-like content to plain text for PDF while preserving Unicode
    content_text = note.content.replace('**', '').replace('*', '').replace('#', '').replace('`', '')
    content_paragraphs = content_text.split('\n\n')
    
    for para in content_paragraphs:
        if para.strip():
            # Ensure proper Unicode handling
            clean_para = para.strip()
            # Escape any problematic characters for reportlab
            clean_para = clean_para.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            story.append(Paragraph(clean_para, content_style))
            story.append(Spacer(1, 6))
    
    # Build PDF
    doc.build(story)
    
    # Get PDF content
    pdf_content = buffer.getvalue()
    buffer.close()
    
    # Create response
    from flask import make_response
    import urllib.parse
    
    response = make_response(pdf_content)
    response.headers['Content-Type'] = 'application/pdf'
    
    # Safely encode filename for HTTP headers
    safe_filename = note.title.replace(" ", "_").replace("/", "_").replace("\\", "_")
    safe_filename = urllib.parse.quote(safe_filename.encode('utf-8'))
    response.headers['Content-Disposition'] = f'attachment; filename="{safe_filename}.pdf"'
    
    return response

@app.route('/api/youtube_extract', methods=['POST'])
@login_required
def api_youtube_extract():
    """Extract text from YouTube video using transcript or AI analysis"""
    try:
        url = request.form.get('url', '').strip()
        if not url:
            return jsonify({'error': 'No YouTube URL provided'}), 400
        
        # Validate YouTube URL
        youtube_regex = (
            r'(https?://)?(www\.)?'
            r'(youtube|youtu|youtube-nocookie)\.(com|be)/'
            r'(watch\?v=|embed/|v/|.+\?v=)?([^&=%\?]{11})')
        
        if not re.match(youtube_regex, url):
            return jsonify({'error': 'Invalid YouTube URL'}), 400
        
        # Try to extract transcript
        transcript_result = _get_youtube_transcript(url)
        
        if transcript_result["success"]:
            # Format the transcript content
            formatted_content = _format_youtube_content(
                transcript_result["title"],
                transcript_result["description"], 
                transcript_result["transcript"]
            )
            return jsonify({'success': True, 'text': formatted_content})
        else:
            # If no transcript, try AI analysis
            ai_result = _perform_youtube_ai_analysis(url)
            if ai_result["success"]:
                return jsonify({'success': True, 'text': ai_result["analysis"]})
            else:
                return jsonify({'error': f"No transcript available and AI analysis failed: {ai_result['error']}"}), 400
                
    except Exception as e:
        return jsonify({'error': f'Error processing YouTube video: {str(e)}'}), 500

def _is_valid_youtube_url(url):
    """Validate YouTube URL"""
    youtube_regex = (
        r'(https?://)?(www\.)?'
        r'(youtube|youtu|youtube-nocookie)\.(com|be)/'
        r'(watch\?v=|embed/|v/|.+\?v=)?([^&=%\?]{11})')
    
    return re.match(youtube_regex, url) is not None

def _extract_video_id(youtube_url):
    """Extract video ID from various YouTube URL formats"""
    patterns = [
        r'(?:youtube\.com/watch\?v=|youtu\.be/|youtube\.com/embed/)([^&?/\s]+)',
        r'youtube\.com/watch\?.*v=([^&?/\s]+)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, youtube_url)
        if match:
            return match.group(1)
    return None

def _get_youtube_transcript(url):
    """Try to get transcript content using multiple methods"""
    try:
        # Method 1: yt-dlp based extraction
        ydl_opts = {
            'quiet': True,
            'no_warnings': True,
            'extract_flat': False,
            'writesubtitles': True,
            'writeautomaticsub': True,
            'subtitleslangs': ['en', 'a.en', 'en-orig', 'en-US', 'en-GB'],
            'skip_download': True,
            'ratelimit': 1024000,
            'sleep_interval': 2,
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            title = info.get('title', 'Unknown Title')
            description = info.get('description', 'No description available')
            
            # Try to get transcript using yt-dlp method
            transcript = _get_video_transcript_ytdlp(info)
            
            if transcript and _is_valid_transcript(transcript):
                return {
                    "success": True, 
                    "transcript": transcript, 
                    "title": title,
                    "description": description
                }
            
            # Method 2: Fallback to youtube-transcript-api
            video_id = info.get('id')
            if video_id:
                fallback_result = _get_video_transcript_fallback(video_id)
                if fallback_result["success"]:
                    return {
                        "success": True, 
                        "transcript": fallback_result["transcript"], 
                        "title": title,
                        "description": description
                    }
            
            return {"success": False, "error": "No transcript available"}
                
    except Exception as e:
        return {"success": False, "error": f"Extraction error: {str(e)}"}

def _is_valid_transcript(transcript):
    """Check if the transcript is valid and contains substantial content"""
    if not transcript:
        return False
    if "No transcript available" in transcript:
        return False
    if "Error extracting transcript" in transcript:
        return False
    if "Could not parse transcript" in transcript:
        return False
    if len(transcript.strip()) < 100:  # Minimum length check
        return False
    return True

def _get_video_transcript_ytdlp(info):
    """Extract transcript using yt-dlp method"""
    try:
        # Check for automatic captions
        automatic_captions = info.get('automatic_captions', {})
        subtitles = info.get('subtitles', {})
        
        # Try to get English captions
        english_codes = ['en', 'a.en', 'en-orig', 'en-US', 'en-GB']
        
        for lang_code in english_codes:
            if lang_code in automatic_captions:
                for caption_format in automatic_captions[lang_code]:
                    if caption_format['ext'] in ['vtt', 'srv3', 'srv2', 'srv1', 'ttml', 'xml']:
                        transcript_text = _download_and_parse_captions(caption_format['url'], caption_format['ext'])
                        if transcript_text and len(transcript_text.strip()) > 100:
                            return transcript_text
            
            if lang_code in subtitles:
                for subtitle_format in subtitles[lang_code]:
                    if subtitle_format['ext'] in ['vtt', 'srv3', 'srv2', 'srv1', 'ttml', 'xml']:
                        transcript_text = _download_and_parse_captions(subtitle_format['url'], subtitle_format['ext'])
                        if transcript_text and len(transcript_text.strip()) > 100:
                            return transcript_text
        
        return None
        
    except Exception as e:
        return None

def _download_and_parse_captions(url, format_type):
    """Download and parse captions with error handling"""
    try:
        session = requests.Session()
        session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        })
        
        time.sleep(1 + random.random())
        response = session.get(url, timeout=15)
        
        if response.status_code == 429:
            return None
        elif response.status_code != 200:
            return None
            
        content = response.text
        
        if format_type in ['xml', 'ttml']:
            return _parse_xml_captions(content)
        else:
            return _parse_vtt_captions(content)
        
    except Exception:
        return None

def _parse_xml_captions(xml_content):
    """Parse XML captions"""
    try:
        text_matches = re.findall(r'<text[^>]*>(.*?)</text>', xml_content, flags=re.DOTALL)
        if not text_matches:
            return None
        
        clean_texts = []
        for text in text_matches:
            clean_text = html.unescape(text.strip())
            if clean_text and clean_text != '[Music]':
                clean_text = re.sub(r'\s+', ' ', clean_text)
                clean_texts.append(clean_text)
        
        return ' '.join(clean_texts) if clean_texts else None
    except Exception:
        return None

def _parse_vtt_captions(vtt_content):
    """Parse VTT captions"""
    try:
        lines = vtt_content.split('\n')
        transcript_lines = []
        
        for line in lines:
            line = line.strip()
            if (not line or line.startswith('WEBVTT') or line.startswith('NOTE') or
                '-->' in line or line.isdigit() or line == '[Music]'):
                continue
            
            clean_line = html.unescape(line)
            clean_line = re.sub(r'<[^>]+>', '', clean_line)
            clean_line = re.sub(r'^\d+\s*', '', clean_line)
            clean_line = re.sub(r'\s+', ' ', clean_line).strip()
            
            if clean_line:
                transcript_lines.append(clean_line)
        
        return ' '.join(transcript_lines) if transcript_lines else None
    except Exception:
        return None

def _get_video_transcript_fallback(video_id):
    """Get video transcript using youtube-transcript-api as fallback"""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound
        
        try:
            # Add delay to avoid rate limiting
            time.sleep(1 + random.random())
            
            transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
            full_transcript = " ".join([entry['text'] for entry in transcript_list])
            return {"success": True, "transcript": full_transcript}
        except (TranscriptsDisabled, NoTranscriptFound):
            return {"success": False, "error": "No transcript available"}
        except Exception as e:
            return {"success": False, "error": f"Transcript error: {str(e)}"}
            
    except ImportError:
        return {"success": False, "error": "youtube-transcript-api not installed"}

def _format_youtube_content(title, description, transcript):
    """Format YouTube content for display"""
    formatted_content = f"🎬 VIDEO TITLE:\n{title}\n\n"
    formatted_content += f"📝 VIDEO DESCRIPTION:\n{description}\n\n"
    formatted_content += "=" * 60 + "\n"
    formatted_content += "🎤 VIDEO TRANSCRIPT:\n"
    formatted_content += "=" * 60 + "\n\n"
    formatted_content += transcript
    formatted_content += f"\n\n{'=' * 60}\n"
    formatted_content += f"📊 Transcript Length: {len(transcript)} characters\n"
    formatted_content += "✅ Content extracted successfully!\n"
    
    return formatted_content

def _perform_youtube_ai_analysis(url):
    """Perform AI analysis when no transcript is available"""
    try:
        video_id = _extract_video_id(url)
        if not video_id:
            return {"success": False, "error": "Could not extract video ID"}
        
        # Get basic video information
        try:
            ydl_opts = {'quiet': True, 'skip_download': True}
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                title = info.get('title', 'Unknown Title')
                description = info.get('description', 'No description available')
                duration = info.get('duration', 0)
                uploader = info.get('uploader', 'Unknown uploader')
                
                video_info = {
                    'title': title,
                    'description': description,
                    'duration': duration,
                    'uploader': uploader,
                    'url': url
                }
        except:
            # If we can't get detailed info, use minimal info
            video_info = {
                'title': 'Unknown Title',
                'description': 'No description available',
                'url': url
            }
        
        # Perform AI analysis using Gemini
        try:
            # Use the global Gemini client if available, otherwise create a new one
            if gemini_client:
                client = gemini_client
            else:
                API_KEY = os.getenv('GEMINI_API_KEY', 'AIzaSyCXd5MwgRh1sWxLxbbXyOdFcMLkG5u5jNo')
                if not API_KEY:
                    return {"success": False, "error": "Gemini API key not configured"}
                client = genai.Client(api_key=API_KEY)
            
            prompt = f"""
            Analyze this YouTube video based on the available metadata and provide a comprehensive analysis.

            VIDEO INFORMATION:
            - Title: {video_info['title']}
            - Description: {video_info['description']}
            - Uploader: {video_info.get('uploader', 'Unknown')}
            - Duration: {_format_duration(video_info.get('duration', 0))}
            - URL: {video_info['url']}

            Since no transcript is available, provide an analysis based on the title and description:

            1. **Content Prediction**: What this video is likely about based on the title and description
            2. **Key Topics**: Main themes and subjects that might be covered
            3. **Target Audience**: Who would be interested in this content
            4. **Video Purpose**: Educational, entertainment, tutorial, review, etc.
            5. **Potential Value**: What viewers might gain from watching
            6. **Style Estimation**: Likely presentation style and format

            Provide a detailed, well-structured analysis in clear plain text without markdown formatting.
            """
            
            response = client.models.generate_content(model=GEMINI_MODEL_NAME, contents=prompt)
            cleaned_response = _clean_gemini_response(response.text)
            
            formatted_analysis = f"🤖 AI ANALYSIS (No Transcript Available)\n"
            formatted_analysis += "=" * 60 + "\n\n"
            formatted_analysis += f"🎬 Video: {video_info['title']}\n"
            formatted_analysis += f"👤 Uploader: {video_info.get('uploader', 'Unknown')}\n"
            formatted_analysis += f"⏱️ Duration: {_format_duration(video_info.get('duration', 0))}\n"
            formatted_analysis += "=" * 60 + "\n\n"
            formatted_analysis += cleaned_response
            formatted_analysis += f"\n\n{'=' * 60}\n"
            formatted_analysis += "💡 Note: This analysis is based on video metadata since no transcript was available.\n"
            
            return {"success": True, "analysis": formatted_analysis}
            
        except Exception as e:
            return {"success": False, "error": f"AI analysis failed: {str(e)}"}
            
    except Exception as e:
        return {"success": False, "error": f"AI analysis failed: {str(e)}"}

def _format_duration(seconds):
    """Format duration from seconds to HH:MM:SS"""
    if not seconds:
        return "Unknown"
    
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    seconds = seconds % 60
    
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    else:
        return f"{minutes:02d}:{seconds:02d}"

def _clean_gemini_response(text):
    """Remove markdown formatting from Gemini response"""
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    text = re.sub(r'\*(.*?)\*', r'\1', text)
    text = re.sub(r'#+\s?', '', text)
    text = re.sub(r'`{1,3}', '', text)
    text = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', text)
    text = re.sub(r'\n\s*\n', '\n\n', text)
    return text.strip()

# Initialize database with some default categories
def init_db():
    with app.app_context():
        db.create_all()
        if not Category.query.first():
            default_categories = ['Work', 'Personal', 'Ideas', 'To-Do']
            for category_name in default_categories:
                category = Category(name=category_name)
                db.session.add(category)
            db.session.commit()

if __name__ == '__main__':
    init_db()
    app.run(debug=True) 