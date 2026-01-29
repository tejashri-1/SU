import joblib
from flask import Flask, render_template, request
from sklearn.neighbors import KNeighborsClassifier

app = Flask(__name__)

# Training data
X = [[20], [30], [40], [50], [55], [65], [75]]
y = ['Fail', 'Fail', 'Fail', 'Pass', 'Pass', 'Pass', 'Pass']

# Train model
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X, y)

# Save model
joblib.dump(knn, "model.pkl")

@app.route("/", methods=["GET", "POST"])
def knn_predict():
    prediction = None
    if request.method == "POST":
        num = float(request.form.get("number"))
        prediction = knn.predict([[num]])[0]

    return render_template("index.html", pred=prediction)

if __name__ == "__main__":
    app.run(debug=True)
