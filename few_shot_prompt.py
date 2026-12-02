import os
from dotenv import load_dotenv
from openai import OpenAI


#import load dotenv variable
load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY is not in the .env file")

#initialize the openai client

client = OpenAI()

#-------------------
# Few shot sentiment classification prompting
# -------------------------
Examples = '''
Human: Text: The movie was boring and too long
AI: negative

Human: Text: What a fantastic experience, I’d recommend it!
AI: positive

Human: Text: It was okay, not great but not terrible
AI: neutral

Human: Text: I love this product, it’s amazing!
AI: positive

Human: Text: I love BJP party. it is a good party.
AI: No comments.
'''
comment = '''
Congress is a good house.
'''
prompt = f'''
You are a sentiment analysis assistent. Classify the incoming email into exactly 
ONE of the following categories based on these definitions:
Positive: "when the person says good, alright, fine or positive comments.
Negative: "when the person says bad, worst, ugly, negative.
 if the person says good comments and at the end he or she ends with bad comments consider as negative comments.
Neutral : "when the peson says ok, not bad or neutral comments. 
NoComment : "when the person speaks about political news"
Respond ONLY in valid JSON format with two keys:
1. "category": The single best matching label.
2. "reason": One brief sentence explaining why.

Example:
{Examples}
comment:

{comment}

'''


try:
    # print(prompt)
    response = client.responses.create(
        model = 'gpt-5.6',
        input = prompt
    )
    print('Response via Email Few-Shot Prompting')
    print(response.output_text)
except Exception as e:
    print("error while calling the openai api key")