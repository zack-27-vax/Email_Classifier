import pandas as pd
import spacy
from collections import Counter

nlp = spacy.load("en_core_web_sm")

df = pd.read_csv("Big_Projects/Big_Projects/Email_Classifier/Emails.csv")

print("".center(23, "="))
print("EMAIL CLASSIFIER REPORT")
print("".center(23, "="))


def classify_email(text):
  text = text.lower()
  
  if "refund" in text:
    return "Complaint"
  elif "thank" in text:
    return "Praise"
  elif "?" in text: 
    return "Question"
  else:
    return "Request"


df["possible_label"] = df["email"].apply(classify_email)


print(f"\nTotal Emails: {df["possible_label"].count()}")

complaints = (df["possible_label"] == "Complaint").sum()
question = (df["possible_label"] == "Question").sum()
praise = (df["possible_label"] == "Praise").sum()
request = (df["possible_label"] == "Request").sum()
print(f"\nComplaint: {complaints}")
print(f"Questions: {question}")
print(f"Praise: {praise}")
print(f"Request: {request}")


df["email_length"] = df["email"].str.split().str.len()
print(f"\nEmail Average: {df["email_length"].mean()} word")


df["token"] = df['email'].apply(
  lambda text: [token.lemma_.lower() for token in nlp(text)
                if not token.is_stop and not token.is_punct and not token.is_space and not token.like_num])
words = []
for token in df["token"]:
  words.extend(token)

counter = Counter(words)
common_word = pd.Series(dict(counter.most_common(5)))
print("\nTop Words: ")
print(common_word)