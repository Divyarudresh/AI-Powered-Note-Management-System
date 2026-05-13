import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import threading
import yt_dlp
import re
import requests
import html
import xml.etree.ElementTree as ET
import google.generativeai as genai
import time
import random

# Configure the API key for Gemini
API_KEY = "AIzaSyCXd5MwgRh1sWxLxbbXyOdFcMLkG5u5jNo"
genai.configure(api_key=API_KEY)

# Initialize the Gemini model
model = genai.GenerativeModel(model_name="gemini-2.0-flash-001")
chat = model.start_chat()

class YouTubeAnalyzerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("YouTube Video Analyzer with Gemini")
        self.root.geometry("800x600")
        self.root.configure(bg='#f0f0f0')
        
        self.setup_gui()
        
    def setup_gui(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(3, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="YouTube Video Analyzer", 
                               font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, pady=(0, 20))
        
        # YouTube URL input section
        url_label = ttk.Label(main_frame, text="YouTube URL:", font=('Arial', 10, 'bold'))
        url_label.grid(row=1, column=0, sticky=tk.W, pady=(0, 5))
        
        url_frame = ttk.Frame(main_frame)
        url_frame.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=(0, 15))
        url_frame.columnconfigure(0, weight=1)
        
        self.url_entry = ttk.Entry(url_frame, font=('Arial', 10))
        self.url_entry.grid(row=0, column=0, sticky=(tk.W, tk.E), padx=(0, 10))
        self.url_entry.bind('<Return>', lambda e: self.analyze_video())
        
        self.analyze_button = ttk.Button(url_frame, text="Analyze Video", 
                                        command=self.analyze_video)
        self.analyze_button.grid(row=0, column=1)
        
        # Progress bar
        self.progress = ttk.Progressbar(main_frame, mode='indeterminate')
        self.progress.grid(row=3, column=0, sticky=(tk.W, tk.E), pady=(0, 15))
        
        # Analysis Results section
        results_label = ttk.Label(main_frame, text="Analysis Results:", font=('Arial', 10, 'bold'))
        results_label.grid(row=4, column=0, sticky=tk.W, pady=(0, 5))
        
        self.results_text = scrolledtext.ScrolledText(main_frame, 
                                                     wrap=tk.WORD, 
                                                     width=80, 
                                                     height=25,
                                                     font=('Arial', 10))
        self.results_text.grid(row=5, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready to analyze YouTube videos")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, relief=tk.SUNKEN)
        status_bar.grid(row=6, column=0, sticky=(tk.W, tk.E), pady=(10, 0))
        
        # Configure grid weights for main frame
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(5, weight=1)
        
    def is_valid_youtube_url(self, url):
        """Validate YouTube URL"""
        youtube_regex = (
            r'(https?://)?(www\.)?'
            r'(youtube|youtu|youtube-nocookie)\.(com|be)/'
            r'(watch\?v=|embed/|v/|.+\?v=)?([^&=%\?]{11})')
        
        return re.match(youtube_regex, url) is not None

    def extract_video_id(self, youtube_url):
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

    def get_video_transcript_fallback(self, video_id):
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

    def clean_gemini_response(self, text):
        """Remove markdown formatting from Gemini response"""
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
        text = re.sub(r'\*(.*?)\*', r'\1', text)
        text = re.sub(r'#+\s?', '', text)
        text = re.sub(r'`{1,3}', '', text)
        text = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)
        return text.strip()

    def analyze_video(self):
        """Analyze YouTube video in a separate thread"""
        url = self.url_entry.get().strip()
        
        if not url:
            messagebox.showwarning("Warning", "Please enter a YouTube URL")
            return
            
        if not self.is_valid_youtube_url(url):
            messagebox.showwarning("Warning", "Please enter a valid YouTube URL")
            return
        
        # Disable analyze button and show progress
        self.analyze_button.config(state=tk.DISABLED)
        self.progress.start(10)
        self.status_var.set("Analyzing YouTube video...")
        
        # Clear previous results
        self.results_text.config(state=tk.NORMAL)
        self.results_text.delete(1.0, tk.END)
        self.results_text.config(state=tk.NORMAL)
        
        # Run analysis in separate thread
        thread = threading.Thread(target=self._analyze_video_thread, args=(url,))
        thread.daemon = True
        thread.start()
    
    def _analyze_video_thread(self, youtube_url):
        """Thread function for YouTube analysis"""
        try:
            # First try to get transcript using code1 method (yt-dlp)
            self.root.after(0, self._update_status, "Extracting transcript...")
            self.root.after(0, self._update_results, "🔍 Searching for video transcript...\n\n")
            
            transcript_result = self._get_transcript_content(youtube_url)
            
            if transcript_result["success"]:
                # Transcript found - display it directly
                self.root.after(0, self._update_status, "Transcript found! Displaying content...")
                self.root.after(0, self._update_results, "✅ TRANSCRIPT FOUND!\n")
                self.root.after(0, self._update_results, "=" * 60 + "\n\n")
                
                # Display the transcript content
                formatted_transcript = self._format_transcript_for_display(
                    transcript_result["title"],
                    transcript_result["description"], 
                    transcript_result["transcript"]
                )
                self.root.after(0, self._update_results, formatted_transcript)
                self.root.after(0, self._update_status, "Transcript displayed successfully!")
                
            else:
                # No transcript found - use AI analysis
                self.root.after(0, self._update_status, "No transcript found. Using AI analysis...")
                self.root.after(0, self._update_results, "❌ No transcript available\n")
                self.root.after(0, self._update_results, "🤖 Switching to AI analysis...\n")
                self.root.after(0, self._update_results, "=" * 60 + "\n\n")
                
                # Perform AI analysis based on available information
                ai_result = self._perform_ai_analysis(youtube_url)
                if ai_result["success"]:
                    self.root.after(0, self._update_results, ai_result["analysis"])
                    self.root.after(0, self._update_status, "AI analysis complete!")
                else:
                    self.root.after(0, self._update_results, f"❌ AI analysis failed: {ai_result['error']}\n")
                    self.root.after(0, self._update_status, "Analysis failed")
            
        except Exception as e:
            self.root.after(0, self._update_status, f"Error: {str(e)}")
            self.root.after(0, self._update_results, f"\n❌ Error: {str(e)}\n")
        
        finally:
            # Re-enable analyze button and stop progress
            self.root.after(0, self._analysis_complete)
    
    def _get_transcript_content(self, url):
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
                
                # Try to get transcript using code1 method
                transcript = self._get_video_transcript_code1(info)
                
                if transcript and self._is_valid_transcript(transcript):
                    return {
                        "success": True, 
                        "transcript": transcript, 
                        "title": title,
                        "description": description
                    }
                
                # Method 2: Fallback to youtube-transcript-api
                video_id = info.get('id')
                if video_id:
                    fallback_result = self.get_video_transcript_fallback(video_id)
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
    
    def _is_valid_transcript(self, transcript):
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
    
    def _get_video_transcript_code1(self, info):
        """Extract transcript using code1 method"""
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
                            transcript_text = self._download_and_parse_captions(caption_format['url'], caption_format['ext'])
                            if transcript_text and len(transcript_text.strip()) > 100:
                                return transcript_text
                
                if lang_code in subtitles:
                    for subtitle_format in subtitles[lang_code]:
                        if subtitle_format['ext'] in ['vtt', 'srv3', 'srv2', 'srv1', 'ttml', 'xml']:
                            transcript_text = self._download_and_parse_captions(subtitle_format['url'], subtitle_format['ext'])
                            if transcript_text and len(transcript_text.strip()) > 100:
                                return transcript_text
            
            return None
            
        except Exception as e:
            return None
    
    def _download_and_parse_captions(self, url, format_type):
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
                return self._parse_xml_captions(content)
            else:
                return self._parse_vtt_captions(content)
            
        except Exception:
            return None
    
    def _parse_xml_captions(self, xml_content):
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
    
    def _parse_vtt_captions(self, vtt_content):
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
    
    def _format_transcript_for_display(self, title, description, transcript):
        """Format transcript content for display in the text box"""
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
    
    def _perform_ai_analysis(self, youtube_url):
        """Perform AI analysis when no transcript is available"""
        try:
            video_id = self.extract_video_id(youtube_url)
            if not video_id:
                return {"success": False, "error": "Could not extract video ID"}
            
            # Get basic video information
            try:
                ydl_opts = {'quiet': True, 'skip_download': True}
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(youtube_url, download=False)
                    title = info.get('title', 'Unknown Title')
                    description = info.get('description', 'No description available')
                    duration = info.get('duration', 0)
                    uploader = info.get('uploader', 'Unknown uploader')
                    
                    video_info = {
                        'title': title,
                        'description': description,
                        'duration': duration,
                        'uploader': uploader,
                        'url': youtube_url
                    }
            except:
                # If we can't get detailed info, use minimal info
                video_info = {
                    'title': 'Unknown Title',
                    'description': 'No description available',
                    'url': youtube_url
                }
            
            # Perform AI analysis
            self.root.after(0, self._update_status, "Performing AI analysis...")
            
            prompt = f"""
            Analyze this YouTube video based on the available metadata and provide a comprehensive analysis.

            VIDEO INFORMATION:
            - Title: {video_info['title']}
            - Description: {video_info['description']}
            - Uploader: {video_info.get('uploader', 'Unknown')}
            - Duration: {self._format_duration(video_info.get('duration', 0))}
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
            
            response = chat.send_message(prompt)
            cleaned_response = self.clean_gemini_response(response.text)
            
            formatted_analysis = f"🤖 AI ANALYSIS (No Transcript Available)\n"
            formatted_analysis += "=" * 60 + "\n\n"
            formatted_analysis += f"🎬 Video: {video_info['title']}\n"
            formatted_analysis += f"👤 Uploader: {video_info.get('uploader', 'Unknown')}\n"
            formatted_analysis += f"⏱️ Duration: {self._format_duration(video_info.get('duration', 0))}\n"
            formatted_analysis += "=" * 60 + "\n\n"
            formatted_analysis += cleaned_response
            formatted_analysis += f"\n\n{'=' * 60}\n"
            formatted_analysis += "💡 Note: This analysis is based on video metadata since no transcript was available.\n"
            
            return {"success": True, "analysis": formatted_analysis}
            
        except Exception as e:
            return {"success": False, "error": f"AI analysis failed: {str(e)}"}
    
    def _format_duration(self, seconds):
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
    
    def _update_results(self, text):
        """Update results text area (thread-safe)"""
        self.results_text.config(state=tk.NORMAL)
        self.results_text.insert(tk.END, text)
        self.results_text.see(tk.END)
        self.results_text.config(state=tk.NORMAL)
    
    def _update_status(self, message):
        """Update status bar (thread-safe)"""
        self.status_var.set(message)
    
    def _analysis_complete(self):
        """Called when analysis is complete (thread-safe)"""
        self.analyze_button.config(state=tk.NORMAL)
        self.progress.stop()

def main():
    """Main function to start the application"""
    try:
        root = tk.Tk()
        app = YouTubeAnalyzerApp(root)
        root.mainloop()
    except Exception as e:
        print(f"Error starting application: {e}")

if __name__ == "__main__":
    main()