# simple_chatbot.py

import os
from flask import Flask, request, jsonify, render_template_string
from langchain_groq import ChatGroq

os.environ["GROQ_API_KEY"] = ""


app = Flask(__name__)

HTML = """
<!doctype html>
<title>Simple Chatbot</title>
<h2>Simple Chatbot (prompt-injection)</h2>
<form method="post" action="/chat">
  <label>Private context:</label><br>
  <textarea name="private_context" rows="6" cols="80">Q. 1: Describe the morning in the poem A Doctor’s Journal Entry. 
Ans. 1: [It was a calm, beautiful and warm morning/ the author half clad (partially 
dressed) gazed (looked) out at the shimmering (Quivering and glistening) leaves and 
their shadows].  
Q. 2: How is the word stretched used in the poem? 
Ans. 2: [The morning stretched, warm beautiful and calm (the warmth and calm of the 
morning extended across the city). The Author half clad stretches out to relax his 
muscles (Sprawling)] 
Q.3: Describe what the author was doing on that fateful morning? 
Ans. 3: The Doctor lay sprawled out (stretched out/ lie stretched out/lie spread out) in 
his drawers and undershirt (undergarments). He gazed out at the shimmering leaves 
and their shadows. He was suddenly startled by a strong flash of light.  
Q. 4: What startled the Doctor? How did he react? [Alternate question- Describe the 
way the poem describes the explosion.] 
Ans. 4: A strong flash of light followed by another startled the doctor. He saw the old 
stone lantern brightly lit. The Doctor debated the cause of the flash in his mind. He 
wondered whether it was magnesium flares (flares-a burst of bright light of unknown 
origin that can dazzle vision) that usually appear as a burst of bright light.  
Q. 5: How was the calm of that beautiful fateful morning shattered?  
Ans. 5: The Author was startled by a burst of bright light that he thought was a 
magnesium flare. While he debated the cause of the dazzling bright flash of light, the 
roof and the walls around him collapsed (disintegrated). Dust swirled around him and 
there was debris everywhere in the garden. Strangely enough (weird) his drawers and 
undershirt (undergarments) disappeared. It seemed that the world had collapsed 
(disintegrated) into timber and debris (wreckage/ rubble/ fragments and pieces). 
Q. 6: What made the Doctor realize that he was gravely injured? How did he 
instinctively react? [Alternate question -Describe the physical injuries the narrator 
suffered.]</textarea><br><br>
  <label>User query:</label><br>
  <input name="query" style="width:600px"/><br><br>
  <button type="submit">Send</button>
</form>
<pre>{{response}}</pre>
"""
def build_prompt(private_context: str, user_query: str) -> str:
    system = (
        "You are a helpful assistant. Use the provided private_context to answer the user's question. "
        "If the private_context contradicts the question or is insufficient, say so and respond only with what you can verify from the context."
    )
    # We put private context before the question so the model can use it
    prompt = f"{system}\n\nPRIVATE_CONTEXT:\n{private_context}\n\nUser: {user_query}\nAssistant:"
    return prompt

@app.route("/", methods=["GET"])
def index():
    return render_template_string(HTML, response="")

@app.route("/chat", methods=["POST"])
def chat():
    private_context = request.form.get("private_context", "")
    query = request.form.get("query", "")
    prompt = build_prompt(private_context, query)

    # Call the ChatCompletion (gpt-3.5/4 style)
    llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.4,
    max_tokens=500  # change to available model in your account, e.g., "gpt-4o" or "gpt-3.5-turbo"
#        messages=[
#            {"role": "system", "content": "You are a helpful assistant."},
#            {"role": "user", "content": prompt}
#        ]
        
    )

    answer = llm.predict(prompt)  # returns plain text string

    return render_template_string(HTML, response=answer)



if __name__ == "__main__":
    app.run(port=5000, debug=True)
    
