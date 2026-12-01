# New Hire Helper: Onboarding Chatbot

**Course:** Artificial Intelligence for Human-Computer Interactions (MSAI-631-B01), University of the Cumberlands
**Group 4:** Jose Martinez, Nicole Gray, Robert Selders, Vishal Kumar Nelgi, Yoshitaa Gundala

## What it does

New Hire Helper is a chatbot that answers common questions from new employees, such as where to park, what to wear, how to request time off, and who to contact for IT or HR help.

- It answers **only** from a list of approved company policies, and it shows which handbook section each answer came from.
- If it isn't confident, it **doesn't guess**. It tells the person to contact HR or IT instead.
- It runs on your own computer, for free. No accounts or API keys are needed.

## Files

| File | What it is |
| --- | --- |
| `app.py` | The whole chatbot: the policy list, the matching logic, and the chat screen |
| `requirements.txt` | The Python packages the app needs |
| `README.MD` | This guide |

## How to run it

You need **Python 3.8 or newer**. We tested with Python 3.8 and Gradio 4.44.1 on a Mac.

**1. Open Terminal and go to the project folder.** If you use conda, turn on your environment first:

```
conda activate MSAI631_MBF
cd path/to/New-Hire-Helper
```

**2. Install the packages** (only needed the first time):

```
pip install -r requirements.txt
```

**3. Start the app:**

```
python app.py
```

**4. Open http://127.0.0.1:7860 in your web browser.**

The first question takes a little longer because the app downloads a small AI model (about 90 MB). After that, answers are fast. To stop the app, click in Terminal and press **Ctrl + C**.

## How it works (in plain words)

1. You type a question.
2. An AI model called **MiniLM** turns your question into numbers that capture its meaning.
3. The app compares it to each policy and gives each one a **score from 0 to 1**.
4. If the best score is **0.25 or higher**, the bot shows that policy's approved answer and its source.
5. If the score is lower, the bot sends you to HR or IT instead of guessing.

The app can also use a second AI model (Qwen) to reword answers, but this is **turned off**, because in our testing it changed the meaning of a policy.

## Questions to try

| Question | What should happen |
| --- | --- |
| Can I take Friday off? | Time-off policy (POL-03), score about 0.41 |
| I'm in the parking lot. Where do I go? | First-day arrival answer (POL-01), score 0.90 |
| What is the CEO's salary? | Sent to HR or IT, score about 0.09 |
| What is the dress code for on-site and hybrid workdays? | Dress code policy (POL-02) |
| Who do I contact for laptop issues or HR questions? | IT and HR contacts (POL-04) |
| What should remote new hires complete during their first week? | Remote onboarding (POL-05) |

Under each answer, a small line shows how it was found. It should say **"Semantic Embeddings,"** which means the AI model is working.

## Troubleshooting

- **The line under each answer says "Lexical Fallback."** The AI model didn't load, so the app is matching words instead of meaning. Check that `pip install -r requirements.txt` finished without errors.
- **Error: "Data incompatible with tuples format."** Your Gradio version is too old. Run `pip install -r requirements.txt` to get Gradio 4.44 or newer.
- **Error: "No matching distribution found for gradio."** Your Python version is too old for the newest Gradio. The current `requirements.txt` already handles this, so pull the latest version from GitHub.
- **"ModuleNotFoundError."** You're probably not in the right environment. Run `conda activate MSAI631_MBF` and try again.
- **"Port 7860 is in use."** The app is already running in another Terminal window. Stop it with Ctrl + C.

## Changing the policies

The policies are in the `POLICY_FAQ_ENTRIES` list near the top of `app.py`. To add one, copy an existing entry and change its ID, topic, section, question, and answer. Restart the app to see the change.
