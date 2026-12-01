New Hire Helper: Workplace Policy & Onboarding Chatbot

Course: Artificial Intelligence for Human-Computer Interactions (MSAI-631-B01)

Institution: University of the Cumberlands

Group 4 Members: Jose Martinez, Nicole Gray, Robert Selders, Vishal Kumar Nelgi, Yoshitaa Gundala

What This Project Does

New Hire Helper is a local onboarding FAQ chatbot built with Python and Gradio for Group 4's MSAI-631 project. New hires can ask common onboarding questions about first-day arrival and parking, dress code, time-off requests, IT or HR support contacts, and first-week expectations for remote or hybrid work. Each answer includes the policy section it came from, and if the chatbot isn't confident in a match, it points the user to HR or IT instead of guessing.

Main Features

Policy Lookup with Citations: Matches questions to a local list of verified onboarding FAQ entries and shows the source section for each answer.

Embeddings with a Simple Fallback: Uses sentence-transformers/all-MiniLM-L6-v2 and cosine similarity when available, or falls back to basic word overlap if embeddings or model files aren't available.

Optional Rewording: Can optionally run answers through Qwen/Qwen2.5-0.5B-Instruct or google/flan-t5-small for smoother phrasing while sticking to the stored policy facts.

Fallback to HR or IT: Tells users to check with Human Resources or the IT Service Desk when a question is out of scope or below the similarity threshold.

Gradio Chat Interface: Includes a chat window, a few starter prompts, and a Clear Chat button.

Files in the Project

.
├── app.py            # Gradio app, search/fallback logic, and onboarding FAQ entries
├── requirements.txt  # Python packages needed to run the app
└── README.md         # Setup notes and project overview



How to Run It Locally

Open the project folder in PyCharm or another editor.

Set up and activate a Python virtual environment (Python 3.10+ works well).

Install the dependencies:

pip install -r requirements.txt



Start the app:

python app.py



Open http://127.0.0.1:7860 in your browser.

First Query Can Be Slow: The very first question may take a bit while models load or download. Follow-up questions are noticeably faster once cached, or you can skip the optional phrasing step in app.py if you want pure lookup speed right away.

Prompts to Try

"I'm in the parking lot. Where do I go?"

"Can I take Friday off?"

"What is the dress code for on-site and hybrid workdays?"

"Who do I contact for laptop issues or HR questions?"

"What should remote new hires complete during their first week?"

"What is the company policy on pet insurance or 401k matching?" (good test for an out-of-scope question)

Team Notes

Add your Group 4 GitHub repository link here once the repo is set up.

Update README.md and requirements.txt as the team adds FAQ entries, adjusts thresholds, or writes up test results.