import streamlit as st
import component as lch
import textwrap

st.title("Youtube Video assistant")

st.write("This app allows you to ask questions about a YouTube video.")

video_url = st.text_input("Enter YouTube video URL:")
if video_url:
    llm_chain = lch.process_youtube_video(video_url)
    query = st.text_input("Ask a question about the video:")

    if st.button("Submit"):
        if query:
            response = lch.answer_query(llm_chain, query)
            st.write("Response:")
            st.write(textwrap.fill(response, width=80))
        else:
            st.warning("Please enter a question.")
