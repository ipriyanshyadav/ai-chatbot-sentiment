import streamlit as st
import requests

API_BASE_URL = "http://127.0.0.1:8000"


def get_chat_response(message: str):
    url = f"{API_BASE_URL}/chat"
    resp = requests.post(url, json={"message": message})
    resp.raise_for_status()
    return resp.json()  # {reply, sentiment, score}


def sentiment_emoji(sentiment: str) -> str:
    if sentiment == "positive":
        return "😊"
    elif sentiment == "negative":
        return "😟"
    elif sentiment == "neutral":
        return "😐"
    return "🤖"


def analyze_conversation_sentiment(chat_history):
    
    user_messages = [
        item for item in chat_history
        if item.get("role") == "user" and "sentiment" in item
    ]

    if not user_messages:
        return {
            "overall": "neutral",
            "score": 0.0,
            "counts": {"positive": 0, "negative": 0, "neutral": 0},
            "summary_text": "No user messages to analyze."
        }


    value_map = {"positive": 1.0, "negative": -1.0, "neutral": 0.0}

    total_weight = 0.0
    weighted_sum = 0.0
    counts = {"positive": 0, "negative": 0, "neutral": 0}

    for msg in user_messages:
        s = msg.get("sentiment", "neutral")
        score = float(msg.get("score", 1.0))
        val = value_map.get(s, 0.0)

        counts[s] = counts.get(s, 0) + 1
        weighted_sum += val * score
        total_weight += score

    avg_score = weighted_sum / total_weight if total_weight > 0 else 0.0


    if avg_score > 0.2:
        overall = "positive"
    elif avg_score < -0.2:
        overall = "negative"
    else:
        overall = "neutral"


    first_sent = user_messages[0]["sentiment"]
    last_sent = user_messages[-1]["sentiment"]

    direction_text = ""
    if first_sent != last_sent:
        direction_text = f"The conversation started {first_sent} and ended {last_sent}. "
    else:
        direction_text = f"The conversation stayed mostly {first_sent} throughout. "

    overall_text = (
        f"Overall emotional direction is **{overall}** "
        f"(aggregated sentiment score ≈ {avg_score:.2f}). "
    )

    count_text = (
        f"User messages: {counts.get('positive', 0)} positive, "
        f"{counts.get('neutral', 0)} neutral, "
        f"{counts.get('negative', 0)} negative."
    )

    summary_text = direction_text + overall_text + count_text

    return {
        "overall": overall,
        "score": avg_score,
        "counts": counts,
        "summary_text": summary_text,
    }


def main():
    st.set_page_config(page_title="AI Chatbot with Sentiment Analysis", layout="centered")

    st.title("💬 AI Chatbot with Sentiment Analysis")
    st.markdown(
        """
        This is an **AI-powered chatbot** that:
        - understands your text
        - detects the **sentiment** (positive / neutral / negative)
        - adapts its **response tone** based on your emotion

        Backend: **FastAPI + PyTorch (Transformers)**  
        Frontend: **Streamlit**
        """
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


    for item in st.session_state.chat_history:
        role = item["role"]
        text = item["text"]
        sentiment = item.get("sentiment")
        score = item.get("score")

        if role == "user":
            st.markdown(f"**🧑 You:** {text}")
            if sentiment:
                st.markdown(
                    f"*Sentiment:* {sentiment_emoji(sentiment)} `{sentiment}` "
                    f"(confidence: {score:.2f})"
                )
        else:
            st.markdown(f"**🤖 Bot:** {text}")

        st.markdown("---")


    user_input = st.text_input("Type your message", "", key="user_input_field")

    col1, col2 = st.columns(2)
    with col1:
        send_clicked = st.button("Send")
    with col2:
        end_clicked = st.button("End Conversation & Analyze Sentiment")


    if send_clicked and user_input.strip():
        try:
            response = get_chat_response(user_input.strip())
            reply = response["reply"]
            sentiment = response["sentiment"]
            score = response["score"]


            st.session_state.chat_history.append(
                {
                    "role": "user",
                    "text": user_input.strip(),
                    "sentiment": sentiment,
                    "score": score,
                }
            )
            st.session_state.chat_history.append(
                {
                    "role": "bot",
                    "text": reply,
                }
            )


            st.rerun()
        except Exception as e:
            st.error(f"Error contacting API: {e}")


    if end_clicked:
        if not st.session_state.chat_history:
            st.info("No conversation yet to analyze.")
        else:
            result = analyze_conversation_sentiment(st.session_state.chat_history)
            st.subheader("🧾 Conversation Sentiment Summary")
            st.markdown(result["summary_text"])


            st.markdown(
                f"- **Overall sentiment:** {sentiment_emoji(result['overall'])} "
                f"`{result['overall']}`"
            )
            st.markdown(
                f"- **Positive messages:** {result['counts'].get('positive', 0)}"
            )
            st.markdown(
                f"- **Neutral messages:** {result['counts'].get('neutral', 0)}"
            )
            st.markdown(
                f"- **Negative messages:** {result['counts'].get('negative', 0)}"
            )


            if st.button("Start New Conversation"):
                st.session_state.chat_history = []
                st.rerun()


if __name__ == "__main__":
    main()
