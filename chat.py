import google.generativeai as genai

# Configure the API key
API_KEY = "AIzaSyCXd5MwgRh1sWxLxbbXyOdFcMLkG5u5jNo"
genai.configure(api_key=API_KEY)

# Initialize the Gemini model
model = genai.GenerativeModel(model_name="gemini-2.0-flash-001")
chat = model.start_chat()

print("Gemini Chatbot is ready! Type 'exit' to quit.")

# Main chat loop
while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        print("Goodbye!")
        break
    
    response = chat.send_message(user_input)
    print("Gemini:", response.text)