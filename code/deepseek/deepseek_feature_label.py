from openai import OpenAI
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_excel('data/hand-coding/hand_code_500_final.xlsx')
df_true = df[['chemical_toxicity']]
df_true = df_true.dropna()
text = df['tweet_text'].tolist()


client = OpenAI(api_key="sk-xxxx-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", base_url="https://api.deepseek.com")

prediction = []

for text in tqdm(text):
    system_content = '''You are an expert in analyzing Twitter social media text.
                        Determine if the tweet explicitly mention that e-cigarette (or any other vaping products) is chemical, contains the chemical substance or e-cigarette causes chemical toxicity. Label the tweet as '1' if it contains such mentions, otherwise label it as '0'.
                        Example:
                        Tweet: "@KatTimpf Good job with vape. Doesn't make anyone look attractive. Never mind metals in your lungs. God bless."
                        Label: 1
                        Your response should strictly be either 0 or 1.'''
    user_content = f"""Please analyze the following tweet. \n Tweet: {text}"""

    message = [
        {
            "role": "system",
            "content": system_content,
        },
        {
            "role": "user",
            "content": user_content,
        }
    ]
    try:    
        temperature=1.3
        max_tokens=1024
        frequency_penalty=0.0
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages = message,
            temperature=temperature,
            max_tokens=max_tokens,
            frequency_penalty=frequency_penalty
        )
        prediction.append(response.choices[0].message.content)
    except Exception as e:
        print(f"An error occurred: {e}")
        prediction.append('Error')

df_pred = pd.DataFrame(prediction, columns=['chemical_toxicity'])

metrics = {
    'Accuracy': [],
    'Precision': [],
    'Recall': [],
    'F1 Score': []
}

error_dfs = {}

for column in df_true.columns:
    y_true = df_true[column]
    y_pred = df_pred[column].astype(int)
    error_indices = y_true.index[y_true != y_pred].tolist()
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='binary')
    recall = recall_score(y_true, y_pred, average='binary')
    f1 = f1_score(y_true, y_pred, average='binary')
    
    metrics['Accuracy'].append(accuracy)
    metrics['Precision'].append(precision)
    metrics['Recall'].append(recall)
    metrics['F1 Score'].append(f1)

    if error_indices:
        error_rows = df.loc[error_indices].copy()
        error_rows['true_label'] = df_true.loc[error_indices, column].values
        error_rows['predicted_label'] = df_pred.loc[error_indices, column].values
        error_dfs[column] = error_rows[['id_str', 'tweet_text', 'true_label', 'predicted_label']]

results = pd.DataFrame(metrics, index=df_true.columns)

print(results)

