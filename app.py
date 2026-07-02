import pickle
from flask import Flask, request, render_template

app = Flask(__name__)

# Load the trained model and vectorizer
with open("LinearSVCTuned.pkl", "rb") as file:
    model = pickle.load(file)

with open("tfidf_vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        user_input = request.form["text"]
        
        # Use the same vectorizer as during training
        transformed_input = vectorizer.transform([user_input])
        
        prediction = model.predict(transformed_input)[0]
        
        return render_template("index.html", prediction=prediction)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
