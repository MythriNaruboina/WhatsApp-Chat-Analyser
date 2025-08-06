from urlextract import URLExtract
from wordcloud import WordCloud
import pandas as pd
from collections import Counter
import emoji
import os
from textblob import TextBlob

extract = URLExtract()

def fetch_stats(selected_user, df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    num_messages = df.shape[0]
    words = []
    for message in df['message']:
        if isinstance(message, str):
            words.extend(message.split())
    num_media_messages = df['is_media'].sum()
    links = []
    for message in df['message']:
        if isinstance(message, str):
            links.extend(extract.find_urls(message))
    return num_messages, len(words), num_media_messages, len(links)

def most_busy_users(df):
    x = df['user'].value_counts().head()
    percent_df = round((df['user'].value_counts() / df.shape[0]) * 100, 2).reset_index().rename(
        columns={'index': 'name', 'user': 'percent'})
    return x, percent_df

def create_wordcloud(selected_user, df):
    stop_path = os.path.join(os.path.dirname(__file__), 'stop_hinglish.txt')
    with open(stop_path, 'r', encoding='utf-8') as f:
        stop_words = f.read().splitlines()
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    temp = df[(df['user'] != 'group_notification') & (df['message'] != '\n')]
    def remove_stop_words(message):
        if not isinstance(message, str):
            return ""
        return " ".join([word for word in message.lower().split() if word not in stop_words])
    temp['message'] = temp['message'].apply(remove_stop_words)
    wc = WordCloud(width=500, height=500, min_font_size=10, background_color='white', colormap='tab20')
    return wc.generate(" ".join(temp['message'].dropna()))

def most_common_words(selected_user, df):
    stop_path = os.path.join(os.path.dirname(__file__), 'stop_hinglish.txt')
    with open(stop_path, 'r', encoding='utf-8') as f:
        stop_words = f.read().splitlines()
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    temp = df[(df['user'] != 'group_notification') & (df['message'] != '\n')]
    words = []
    for message in temp['message']:
        if isinstance(message, str):
            words.extend([word for word in message.lower().split() if word not in stop_words])
    return pd.DataFrame(Counter(words).most_common(20))

def emoji_helper(selected_user, df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    emojis = []
    for message in df['message']:
        if isinstance(message, str):
            emojis.extend([char for char in message if emoji.is_emoji(char)])
    return pd.DataFrame(Counter(emojis).most_common(len(Counter(emojis))))

def monthly_timeline(selected_user, df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    timeline = df.groupby(['year', 'month_num', 'month']).count()['message'].reset_index()
    timeline['time'] = timeline.apply(lambda row: f"{row['month']}-{row['year']}", axis=1)
    return timeline

def daily_timeline(selected_user, df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    return df.groupby('only_date').count()['message'].reset_index()

def week_activity_map(selected_user, df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    return df['day_name'].value_counts()

def month_activity_map(selected_user, df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    return df['month'].value_counts()

def activity_heatmap(selected_user, df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    if 'day_name' not in df.columns or 'period' not in df.columns or 'message' not in df.columns:
        return pd.DataFrame()
    return df.pivot_table(index='day_name', columns='period', values='message', aggfunc='count').fillna(0)

def get_sentiment(message):
    if not isinstance(message, str) or not message.strip():
        return "neutral"
    analysis = TextBlob(message)
    if analysis.sentiment.polarity > 0.1:
        return "positive"
    elif analysis.sentiment.polarity < -0.1:
        return "negative"
    else:
        return "neutral"

def sentiment_stats(selected_user, df):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    sentiments = df['message'].apply(get_sentiment)
    return sentiments.value_counts()

def search_messages(df, keyword, selected_user='Overall'):
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    return df[df['message'].str.contains(keyword, case=False, na=False)]

