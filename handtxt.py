import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import google.generativeai as genai
import PIL.Image
import os
import threading
import re

class HandwrittenTextExtractor:
    def _init_(self, root):
        self.root = root
        self.root.title("Handwritten Text Extractor")
        self.root.geometry("800x700")
        self.root.configure(bg='#f0f0f0')
        
        # Configure Gemini API
        self.API_KEY = "AIzaSyCXd5MwgRh1sWxLxbbXyOdFcMLkG5u5jNo"
        genai.configure(api_key=self.API_KEY)
        self.model = genai.GenerativeModel(model_name="gemini-2.0-flash-001")
        
        self.setup_ui()
        
    def setup_ui(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Title
        title_label = ttk.Label(main_frame, text="Handwritten Text Extractor", 
                               font=('Arial', 16, 'bold'))
        title_label.pack(pady=10)
        
        # Description
        desc_label = ttk.Label(main_frame, 
                              text="Upload an image with handwritten text and extract the text",
                              font=('Arial', 10),
                              wraplength=600)
        desc_label.pack(pady=5)
        
        # Upload section
        upload_frame = ttk.LabelFrame(main_frame, text="Image Upload", padding="15")
        upload_frame.pack(fill=tk.X, pady=10)
        
        # File selection
        file_frame = ttk.Frame(upload_frame)
        file_frame.pack(fill=tk.X, pady=5)
        
        self.file_path = tk.StringVar()
        file_entry = ttk.Entry(file_frame, textvariable=self.file_path, width=60, state='readonly')
        file_entry.pack(side=tk.LEFT, padx=(0, 10), fill=tk.X, expand=True)
        
        browse_btn = ttk.Button(file_frame, text="Browse Image", command=self.browse_image)
        browse_btn.pack(side=tk.RIGHT)
        
        # Supported formats
        formats_label = ttk.Label(upload_frame, 
                                 text="Supported formats: JPG, JPEG, PNG, BMP, TIFF, WEBP",
                                 font=('Arial', 8),
                                 foreground='gray')
        formats_label.pack(pady=5)
        
        # Extract button
        self.extract_btn = ttk.Button(upload_frame, text="Extract Text", 
                                     command=self.start_extraction,
                                     state=tk.DISABLED)
        self.extract_btn.pack(pady=10)
        
        # Progress bar
        self.progress = ttk.Progressbar(upload_frame, mode='indeterminate')
        self.progress.pack(fill=tk.X, pady=5)
        
        # Results section
        results_frame = ttk.LabelFrame(main_frame, text="Extracted Text", padding="15")
        results_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Text area for extracted text
        self.text_display = scrolledtext.ScrolledText(results_frame, 
                                                     height=15,
                                                     font=('Arial', 10),
                                                     wrap=tk.WORD)
        self.text_display.pack(fill=tk.BOTH, expand=True)
        
        # Analysis buttons frame
        analysis_frame = ttk.Frame(results_frame)
        analysis_frame.pack(fill=tk.X, pady=10)
        
        self.analyze_btn = ttk.Button(analysis_frame, text="Analyze Text", 
                                     command=self.analyze_text,
                                     state=tk.DISABLED)
        self.analyze_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        self.clear_btn = ttk.Button(analysis_frame, text="Clear", 
                                   command=self.clear_text)
        self.clear_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        self.copy_btn = ttk.Button(analysis_frame, text="Copy to Clipboard", 
                                  command=self.copy_to_clipboard)
        self.copy_btn.pack(side=tk.LEFT)
        
        # Status bar
        self.status_var = tk.StringVar(value="Ready to upload image")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, 
                              relief=tk.SUNKEN, font=('Arial', 8))
        status_bar.pack(fill=tk.X, pady=(10, 0))
        
    def browse_image(self):
        file_types = [
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif *.webp"),
            ("All files", ".")
        ]
        
        filename = filedialog.askopenfilename(
            title="Select an image file",
            filetypes=file_types
        )
        
        if filename:
            self.file_path.set(filename)
            self.extract_btn.config(state=tk.NORMAL)
            self.status_var.set(f"Selected: {os.path.basename(filename)}")
            
            # Clear previous results
            self.text_display.delete(1.0, tk.END)
            self.analyze_btn.config(state=tk.DISABLED)
    
    def start_extraction(self):
        if not self.file_path.get():
            messagebox.showerror("Error", "Please select an image file first.")
            return
        
        # Disable buttons during processing
        self.extract_btn.config(state=tk.DISABLED)
        self.analyze_btn.config(state=tk.DISABLED)
        self.progress.start(10)
        self.status_var.set("Extracting text from image...")
        
        # Run extraction in separate thread to prevent GUI freezing
        thread = threading.Thread(target=self.extract_text)
        thread.daemon = True
        thread.start()
    
    def extract_text(self):
        try:
            image_path = self.file_path.get()
            
            if not os.path.exists(image_path):
                self.show_error("Image file not found. Please select a valid file.")
                return
            
            # Open and process the image
            img = PIL.Image.open(image_path)
            
            # Use Gemini to extract text
            prompt = """Extract all the handwritten text from this image accurately. 
            Return only the text without any additional commentary, formatting, or markdown.
            Preserve the original line breaks and spacing as much as possible."""
            
            response = self.model.generate_content([prompt, img])
            extracted_text = response.text
            
            # Update GUI in main thread
            self.root.after(0, self.display_results, extracted_text)
            
        except Exception as e:
            self.root.after(0, self.show_error, f"Error extracting text: {str(e)}")
    
    def display_results(self, extracted_text):
        self.progress.stop()
        
        # Clean the text
        cleaned_text = self.clean_text(extracted_text)
        
        # Display in text area
        self.text_display.delete(1.0, tk.END)
        self.text_display.insert(1.0, cleaned_text)
        
        # Enable analyze button if we have text
        if cleaned_text.strip():
            self.analyze_btn.config(state=tk.NORMAL)
        
        self.extract_btn.config(state=tk.NORMAL)
        self.status_var.set("Text extraction completed successfully")
    
    def analyze_text(self):
        extracted_text = self.text_display.get(1.0, tk.END).strip()
        if not extracted_text:
            messagebox.showwarning("Warning", "No text to analyze.")
            return
        
        # Disable button during analysis
        self.analyze_btn.config(state=tk.DISABLED)
        self.progress.start(10)
        self.status_var.set("Analyzing text...")
        
        # Run analysis in separate thread
        thread = threading.Thread(target=self.perform_analysis, args=(extracted_text,))
        thread.daemon = True
        thread.start()
    
    def perform_analysis(self, text):
        try:
            prompt = f"""Please analyze this handwritten text that was extracted from an image:

            {text}

            Provide a comprehensive analysis including:
            - Main topics and themes
            - Key points and information
            - Writing style and tone
            - Any notable observations

            Use clear, organized formatting without markdown symbols."""
            
            response = self.model.generate_content(prompt)
            analysis_text = response.text
            
            # Update GUI in main thread
            self.root.after(0, self.display_analysis, analysis_text)
            
        except Exception as e:
            self.root.after(0, self.show_error, f"Error analyzing text: {str(e)}")
    
    def display_analysis(self, analysis_text):
        self.progress.stop()
        
        # Clean the analysis text
        cleaned_analysis = self.clean_text(analysis_text)
        
        # Append analysis to text area
        self.text_display.insert(tk.END, "\n\n" + "="*50 + "\n")
        self.text_display.insert(tk.END, "TEXT ANALYSIS:\n")
        self.text_display.insert(tk.END, "="*50 + "\n\n")
        self.text_display.insert(tk.END, cleaned_analysis)
        
        self.analyze_btn.config(state=tk.NORMAL)
        self.status_var.set("Text analysis completed")
    
    def clean_text(self, text):
        """Remove markdown formatting from text"""
        # Remove bold markers
        text = re.sub(r'\\(.?)\\*', r'\1', text)
        # Remove italic markers
        text = re.sub(r'\(.?)\*', r'\1', text)
        # Remove code blocks
        text = re.sub(r'`{1,3}', '', text)
        # Remove excessive whitespace
        text = re.sub(r'\n\s*\n', '\n\n', text)
        return text.strip()
    
    def clear_text(self):
        self.text_display.delete(1.0, tk.END)
        self.analyze_btn.config(state=tk.DISABLED)
        self.status_var.set("Text cleared")
    
    def copy_to_clipboard(self):
        text = self.text_display.get(1.0, tk.END).strip()
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.status_var.set("Text copied to clipboard")
        else:
            messagebox.showwarning("Warning", "No text to copy.")
    
    def show_error(self, message):
        self.progress.stop()
        self.extract_btn.config(state=tk.NORMAL)
        self.analyze_btn.config(state=tk.DISABLED)
        self.status_var.set("Error occurred")
        messagebox.showerror("Error", message)

def main():
    root = tk.Tk()
    app = HandwrittenTextExtractor(root)
    root.mainloop()

if __name__ == "__main__":
    main()