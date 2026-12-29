import streamlit as st

st.title("Spam Detector")

st.write("Enter a message you want to analyze")

message = st.text_area("Enter message here",
             height=200,
             placeholder="Paste email or text messgae here")

import joblib 
@st.cache_resource
def load_model():
    return joblib.load("nb_best_model.pkl")

model = load_model()

from runBest import predict_message

prediction,probability = predict_message(model,message)




if st.button("Analyze"):
    if not message.strip():
        st.warning("Please enter a message")
    else:
        st.write("Analyzing message...")
else:
    if (prediction == 0):
        st.success("Likely legitimate")    
    elif(prediction == 1):
        st.error("Spam detected")
    else:
        st.warning("Unable to analyze this message")

st.divider(gap="medium")



col1,col2,col3 = st.columns(3)

col1.metric("Characters", len(message))
col2.metric("Words", len(message.split()))
col3.metric("Exclamation marks", message.count("!"))





st.metric("Estimated Spam Probability",
          f"{probability:.2%}")

st.progress(float(probability))


