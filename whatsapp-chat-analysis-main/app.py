import streamlit as st
import preprocessor, helper
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Whatsapp Chat Analyzer", layout="wide")

# Modern color palette
PRIMARY = "#075e54"
SECONDARY = "#25d366"
ACCENT = "#128c7e"
BG = "#ece5dd"
TEXT = "#22223b"
PASTEL = "#b3d4ff"
ORANGE = "#ffa300"
PURPLE = "#ab47bc"
RED = "#e60049"
TEAL = "#50e991"

st.markdown(
    f"""
    <style>
    .main {{background-color: {BG};}}
    .block-container {{padding-top: 2rem;}}
    .st-bb {{background-color: {PRIMARY} !important;}}
    .st-cg {{color: {PRIMARY} !important;}}
    </style>
    """, unsafe_allow_html=True
)

st.sidebar.title("📱 Whatsapp Chat Analyzer")

with st.expander("ℹ️ How to use this app", expanded=True):
    st.markdown("""
    - **Upload** your exported WhatsApp chat (.txt).
    - **Select** a participant or 'Overall' for group stats.
    - **Explore** timelines, word clouds, emoji stats, and more.
    - **Try the new features**: message search, sentiment, activity heatmaps, and streaks!
    """)

uploaded_file = st.sidebar.file_uploader("Upload your WhatsApp chat (.txt) file")

if uploaded_file is not None:
    bytes_data = uploaded_file.getvalue()
    data = bytes_data.decode("utf-8")
    try:
        df = preprocessor.preprocess(data)
    except Exception as e:
        st.error(f"⚠️ Error processing file: {e}")
        st.stop()
    if df.empty or 'user' not in df.columns:
        st.warning("❌ No messages found or file format not supported.")
        st.stop()

    user_list = df['user'].unique().tolist()
    if 'group_notification' in user_list:
        user_list.remove('group_notification')
    user_list.sort()
    user_list.insert(0, "Overall")
    selected_user = st.sidebar.selectbox("Show analysis w.r.t.", user_list)

    # Message search
    st.sidebar.markdown("---")
    search_keyword = st.sidebar.text_input("🔍 Search messages for keyword")
    if search_keyword:
        st.title(f"Search Results for '{search_keyword}'")
        results = helper.search_messages(df, search_keyword, selected_user)
        if not results.empty:
            st.dataframe(results[['date', 'user', 'message']])
        else:
            st.info("No messages found with this keyword.")

    if st.sidebar.button("Show Analysis"):
        st.title("Top Statistics")
        num_messages, words, num_media_messages, num_links = helper.fetch_stats(selected_user, df)
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Messages", num_messages)
        col2.metric("Total Words", words)
        col3.metric("Media Shared", num_media_messages)
        col4.metric("Links Shared", num_links)

        # Monthly timeline
        st.title("Monthly Timeline")
        timeline = helper.monthly_timeline(selected_user, df)
        fig, ax = plt.subplots()
        ax.plot(timeline['time'], timeline['message'], color=PRIMARY)
        plt.xticks(rotation='vertical')
        st.pyplot(fig)

        # Daily timeline
        st.title("Daily Timeline")
        daily_timeline = helper.daily_timeline(selected_user, df)
        fig, ax = plt.subplots()
        ax.plot(daily_timeline['only_date'], daily_timeline['message'], color=SECONDARY)
        plt.xticks(rotation='vertical')
        st.pyplot(fig)

        # Activity Map
        st.title('Activity Map')
        col1, col2 = st.columns(2)
        with col1:
            st.header("Most busy day")
            busy_day = helper.week_activity_map(selected_user, df)
            fig, ax = plt.subplots()
            ax.bar(busy_day.index, busy_day.values, color=PURPLE)
            plt.xticks(rotation='vertical')
            st.pyplot(fig)
        with col2:
            st.header("Most busy month")
            busy_month = helper.month_activity_map(selected_user, df)
            fig, ax = plt.subplots()
            ax.bar(busy_month.index, busy_month.values, color=ORANGE)
            plt.xticks(rotation='vertical')
            st.pyplot(fig)

        # Weekly Heatmap
        st.title("Weekly Activity Heatmap")
        user_heatmap = helper.activity_heatmap(selected_user, df)
        fig, ax = plt.subplots()
        if user_heatmap.empty:
            st.warning("No activity to display for the heatmap.")
        else:
            sns.heatmap(user_heatmap, cmap='YlGnBu', ax=ax)
            st.pyplot(fig)

        # Most busy users (only for overall)
        if selected_user == 'Overall':
            st.title("Most Busy Users")
            x, new_df = helper.most_busy_users(df)
            col1, col2 = st.columns(2)
            with col1:
                fig, ax = plt.subplots()
                ax.bar(x.index, x.values, color=RED)
                plt.xticks(rotation='vertical')
                st.pyplot(fig)
            with col2:
                st.dataframe(new_df)

        st.title("Word Cloud")
        df_wc = helper.create_wordcloud(selected_user, df)
        fig, ax = plt.subplots()
        ax.imshow(df_wc, interpolation='bilinear')
        ax.axis("off")
        st.pyplot(fig)

        st.title("Most Common Words")
        most_common_df = helper.most_common_words(selected_user, df)
        fig, ax = plt.subplots()
        ax.barh(most_common_df[0], most_common_df[1], color=TEAL)
        plt.xticks(rotation='horizontal')
        st.pyplot(fig)

        st.title("Emoji Analysis")
        emoji_df = helper.emoji_helper(selected_user, df)
        if not emoji_df.empty:
            col1, col2 = st.columns(2)
            with col1:
                st.dataframe(emoji_df)
            with col2:
                fig, ax = plt.subplots()
                ax.pie(emoji_df[1].head(), labels=emoji_df[0].head(), autopct="%0.2f")
                st.pyplot(fig)
        else:
            st.info("No emojis found in the selected conversation.")

        st.title("Sentiment Analysis")
        sentiment_counts = helper.sentiment_stats(selected_user, df)
        fig, ax = plt.subplots()
        ax.pie(sentiment_counts, labels=sentiment_counts.index, autopct="%0.2f")
        st.pyplot(fig)

