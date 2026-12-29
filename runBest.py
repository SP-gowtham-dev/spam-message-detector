import joblib

model = joblib.load("nb_best_model.pkl")

def predict_message(model, message):
    prediction = model.predict([message])[0]
    probability = model.predict_proba([message])[0][1]

    return prediction, probability
