"""
Text preprocessing utilities for Twitter data.
"""
import re
import string
import logging
import pandas as pd
import nltk
import spacy
import gensim
from typing import List, Tuple

# Configure logging
logger = logging.getLogger(__name__)

# Download NLTK resources if not already downloaded
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')

# Define stopwords
STOP_WORDS = list(set(nltk.corpus.stopwords.words('english')).union({'http', 'https', 'amp', 'com'}))

# Compile regex patterns
EMOJI_PATTERN = re.compile(
    "[" u"\U0001F600-\U0001F64F"  # emoticons
    u"\U0001F300-\U0001F5FF"      # symbols & pictographs
    u"\U0001F680-\U0001F6FF"      # transport & map symbols
    u"\U0001F1E0-\U0001F1FF"      # flags (iOS)
    "]+", flags=re.UNICODE
)

MY_PUNCTUATION = '!\"$%&\'()*+,-./:;<=>?[\\]^_`{|}~•@.\"\"-,`'

# Regex patterns for tweets
URL_PATTERN = re.compile(
    r'(https?://(?:www\.|(?!www))[a-zA-Z0-9][a-zA-Z0-9-]+[a-zA-Z0-9]\.[^\s]{2,}|'
    r'https?://(?:www\.|(?!www))[a-zA-Z0-9]\.[^\s]{2,}|www\.[a-zA-Z0-9]\.[^\s]{2,})'
)
HASHTAGS_PATTERN = re.compile(r'#\w+')
MENTIONS_PATTERN = re.compile(r'@\w+')


class TwitterPreprocessor:
    """Class for preprocessing Twitter text data."""
    
    def __init__(self, text: str):
        """Initialize with text to preprocess.
        
        Args:
            text: The text to preprocess
        """
        self.text = text

    def fully_preprocess(self):
        """Apply all preprocessing steps in sequence.
        
        Returns:
            self: For method chaining
        """
        return (
            self.remove_urls()
            .remove_users()
            .remove_mentions()
            .lowercase()
            .remove_new_lines()
            .remove_single_quotes()
            .remove_emoji()
            # .remove_hashtags()  # Commented out to retain hashtags
            .remove_twitter_reserved_words()
            .remove_punctuation()
            .remove_single_letter_words()
            .remove_blank_spaces()
            .remove_stopwords()
        )

    def remove_urls(self):
        """Remove URLs from text."""
        self.text = re.sub(URL_PATTERN, '', self.text)
        return self

    def remove_punctuation(self):
        """Remove punctuation from text."""
        self.text = self.text.translate(str.maketrans('', '', string.punctuation))
        self.text = re.sub('[' + re.escape(MY_PUNCTUATION) + ']+', ' ', self.text)
        return self

    def remove_mentions(self):
        """Remove @mentions from text."""
        self.text = re.sub(MENTIONS_PATTERN, '', self.text)
        return self

    def remove_hashtags(self):
        """Remove hashtags from text."""
        self.text = re.sub(HASHTAGS_PATTERN, '', self.text)
        return self

    def remove_twitter_reserved_words(self):
        """Remove Twitter reserved words (RT, FAV, VIA)."""
        self.text = re.sub(r'\b(RT|FAV|VIA)\b', '', self.text, flags=re.IGNORECASE)
        return self

    def remove_single_letter_words(self):
        """Remove single letter words."""
        self.text = re.sub(r'(?<![\\w-])\\w(?![\\w-])', '', self.text)
        return self

    def remove_blank_spaces(self):
        """Remove extra whitespace."""
        self.text = re.sub(r'\s{2,}|\t', ' ', self.text)
        self.text = re.sub(r'\s+', ' ', self.text)
        return self

    def remove_new_lines(self):
        """Remove newlines."""
        self.text = re.sub(r'\s+', ' ', self.text)
        return self

    def remove_single_quotes(self):
        """Remove single quotes."""
        self.text = self.text.replace("'", "")
        return self

    def remove_emoji(self):
        """Remove emoji."""
        self.text = EMOJI_PATTERN.sub('', self.text)
        return self

    def remove_users(self):
        """Remove user mentions including RT @user."""
        self.text = re.sub(r'(RT\s@[A-Za-z]+[A-Za-z0-9-_]+)', '', self.text)
        self.text = re.sub(r'(@[A-Za-z]+[A-Za-z0-9-_]+)', '', self.text)
        return self

    def remove_stopwords(self, extra_stopwords=None):
        """Remove stopwords from text.
        
        Args:
            extra_stopwords: Additional stopwords to remove
        """
        if extra_stopwords is None:
            extra_stopwords = []
        words = nltk.word_tokenize(self.text)
        all_stopwords = set(STOP_WORDS).union(set(extra_stopwords))
        self.text = ' '.join([w for w in words if w.lower() not in all_stopwords])
        return self

    def lowercase(self):
        """Convert text to lowercase."""
        self.text = self.text.lower()
        return self


def clean_tweet(tweet: str) -> str:
    """Clean a tweet using the TwitterPreprocessor.
    
    Args:
        tweet: Raw tweet text
        
    Returns:
        str: Cleaned tweet text
    """
    p = TwitterPreprocessor(tweet)
    p.fully_preprocess()
    return p.text


def tokenize_tweet(tweet: str) -> List[str]:
    """Tokenize a tweet.
    
    Args:
        tweet: Tweet text
        
    Returns:
        List[str]: List of tokens
    """
    return gensim.utils.simple_preprocess(str(tweet), deacc=True)


def lemmatize_tokens(tokens: List[str], nlp, allowed_postags=['NOUN', 'ADJ', 'VERB', 'ADV']) -> List[str]:
    """Lemmatize tokens using spaCy.
    
    Args:
        tokens: List of tokens
        nlp: spaCy model
        allowed_postags: POS tags to keep
        
    Returns:
        List[str]: Lemmatized tokens
    """
    doc = nlp(" ".join(tokens))
    return [token.lemma_ for token in doc if token.pos_ in allowed_postags and token.lemma_ not in STOP_WORDS]


def preprocess_data(input_file: str, min_doc_length: int = 3) -> Tuple[List[str], List[List[str]]]:
    """Preprocess tweets from an input file.
    
    Args:
        input_file: Path to the input file (Excel or CSV)
        min_doc_length: Minimum document length to keep
        
    Returns:
        Tuple containing processed text data and tokenized data
    """
    logger.info(f"Loading data from {input_file}")
    
    # Load data based on file extension
    if input_file.endswith('.xlsx'):
        df = pd.read_excel(input_file)
    elif input_file.endswith('.csv'):
        df = pd.read_csv(input_file)
    else:
        raise ValueError("Input file must be .xlsx or .csv")
    
    # Ensure there's a tweet_text column
    if 'tweet_text' not in df.columns:
        raise ValueError("Input file must contain a 'tweet_text' column")
    
    tweets = df['tweet_text'].astype(str)
    
    # Load spaCy model
    try:
        nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
    except OSError:
        logger.warning("Downloading spaCy model 'en_core_web_sm'")
        import subprocess
        subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
        nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
    
    logger.info("Cleaning tweets")
    cleaned_tweets = tweets.apply(clean_tweet)
    
    logger.info("Tokenizing tweets")
    tokenized_tweets = cleaned_tweets.apply(tokenize_tweet)
    
    logger.info("Lemmatizing tweets")
    lemmatized_tweets = tokenized_tweets.apply(lambda x: lemmatize_tokens(x, nlp))
    
    # Prepare data for BERTopic and CoherenceModel
    data = lemmatized_tweets.apply(lambda tokens: ' '.join(tokens)).tolist()
    tokenized_data = lemmatized_tweets.tolist()
    
    # Ensure there are no empty documents
    doc_lengths = [len(doc.split()) for doc in data]
    logger.info(f"Minimum document length: {min(doc_lengths) if doc_lengths else 0}")
    logger.info(f"Documents with less than {min_doc_length} words: {sum(1 for length in doc_lengths if length < min_doc_length)}")
    
    # Remove empty or very short documents
    filtered_data = [(doc, tokens) for doc, tokens in zip(data, tokenized_data) 
                    if len(doc.split()) >= min_doc_length]
    
    if not filtered_data:
        raise ValueError(f"No documents with at least {min_doc_length} words found after preprocessing")
    
    # Unzip the filtered data
    data, tokenized_data = zip(*filtered_data)
    
    logger.info(f"Preprocessed {len(data)} documents")
    return list(data), list(tokenized_data) 