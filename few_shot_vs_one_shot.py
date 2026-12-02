import os
from dotenv import load_dotenv
from openai import OpenAI
from typing import Literal
from pydantic import BaseModel


#import load dotenv variable
load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY is not in the .env file")

#initialize the openai client

client = OpenAI()

MODEL = "gpt-5.6" 

test_set = [
    {"email": "Where can I see the price list for bulk orders?", "label": "Enquiry"},
    {"email": "My order arrived broken and I want a refund.", "label": "Complaint"},
    {"email": "Loved the packaging, great quality!", "label": "Feedback"},
    {"email": "WIN a free iPhone!!! Click here now", "label": "Spam"},
    {"email": "I gave delivery address wrongly. Can you help me change it?", "label": "Enquiry"},
    {"email": "You charged me twice for the same order.", "label": "Complaint"},
    {"email": "It would be nice if you added a dark mode.", "label": "Feedback"},
    {"email": "How long does the warranty last?", "label": "Enquiry"},
    # ... add more until you have 20-30
]
# Return Format


DEFINITIONS = """
You are an automated customer support triage assistant. Classify the email into exactly ONE category:
- Spam: Unsolicited ads, scams, or irrelevant promotional blasts.
- Complaint: Dissatisfaction, service failure, billing issues, or refund demands.
- Enquiry: Questions asking for product details, pricing, or how something works.
- Feedback: Praise, general opinions, or feature suggestions without an active problem.
"""

EXAMPLES = """
Email: "the product doesnt have warranty. how to get the warranty?"
Category: Enquiry

Email: "the product is not received on time"
Category: Complaint

Email: "nice product and good one"
Category: Feedback

Email: "need to get similar product. click this link"
Category: Spam
"""
class triage(BaseModel):
    category : Literal["Spam", "Feedback", "Complaint", "Enquiry"]
    reason : str

def zero_shot_prompts(email):
    return f"{DEFINITIONS}\n{email}"

def few_shot_prompts(email):
    return f"{DEFINITIONS}\n{EXAMPLES}\n{email}"

def classify(prompt):
    response = client.responses.parse(
        model = MODEL,
        input = prompt,
        text_format=triage
    )
    return response.output_parsed.category

def evaluate(prompting_type, name):
    correct = 0
    wrong = []
    for item in test_set:
        prediction = classify(prompting_type(item['email']))
        print("predicted_answer:", prediction)
        if prediction == item['label']:
            correct +=1
        else:
            wrong.append((item['email'],item['label'], prediction))
    accuracy = correct/len(test_set)*100
    print(f"{name}={correct}/{len(test_set)} /n accuracy = {accuracy:.1f}%")
    # print(f"\n{name}: {correct}/{len(test_set)} correct = {accuracy:.1f}%")
    for temail, tlabel, predicted in wrong:
        print(f"{temail}, {tlabel}, {predicted}")

evaluate(zero_shot_prompts, 'zero_shot')
evaluate(few_shot_prompts, 'few_shot')




# try:
#     # print(prompt)
#     response = client.responses.create(
#         model = 'gpt-5.6',
#         input = prompt
#     )
#     print('Response via Email Few-Shot Prompting')
#     print(response.output_text)
# except Exception as e:
#     print("error while calling the openai api key")