import pandas as pd
import json

# Load the Excel file
file_path = 'data/finetune_data/vaping_addiction_finetune.xlsx'
data = pd.read_excel(file_path)


# Define the system content
system_content = (
                 '''Task: You are responsible for identifying tweets that explicitly and specifically mention the addictive nature of e-cigarettes or the nicotine contained within them.
                        Labeling Criteria:
                        A tweet should be labeled as '1' if it explicitly meets any of the following conditions:
                        1. The tweet clearly states that e-cigarettes or nicotine in them are addictive.
                        2. The tweet explicitly and directly mentions the content that is related to ecig addiction or nicotine addiction.
                        3. The user mentions having been addicted to e-cigarettes or nicotine in the past.
                        4. The user expresses that they are currently addicted to vaping or nicotine.
                        If the tweet does not meet any of these criteria, label it as '0'.
                        Guidelines:
                        - Do not infer or assume addiction. Only label tweets as '1' if addiction is explicitly mentioned.
                        - The statement must be specific to addiction—general references to vaping or nicotine are not sufficient.
                        Example of a tweet that meets the criteria ('1'):
                        "@chaenglbs I started smoking cigs for appetite suppression when I was 14. Worst decision of my life. It took me 5 years to quit, and vapes are even harder to quit. I can't even imagine."'''
)

# Extract relevant data from the sampled dataset
relevant_data = data[['tweet_text', 'vaping_addiction']]



def create_prompt(tweet, attribute):
    prompts = {
        "vaping_addiction": f"""Please analyze the following tweet. \nTweet: {tweet}"""
    }
    return prompts[attribute]




attributes = [
    "vaping_addiction"
]



# Convert to required format
formatted_data = []
for _, row in relevant_data.iterrows():
    for attribute in attributes:
        tweet = row['tweet_text']
        user_content = create_prompt(tweet, attribute)
        assistant_content = f"{row[attribute]}"
        
        message = [
            {
                "role": "system",
                "content": system_content,
            },
            {
                "role": "user",
                "content": user_content,
            },
            {
                "role": "assistant",
                "content": assistant_content,
            }
        ]
        
        formatted_data.append({"messages": message})

# Save to JSONL file
output_path = 'data/finetune_data/vaping_addiction_finetune.jsonl'
with open(output_path, 'w') as outfile:

    for entry in formatted_data:
        json.dump(entry, outfile)


        outfile.write('\n')

print(f"Sampled data has been saved to {output_path}")
