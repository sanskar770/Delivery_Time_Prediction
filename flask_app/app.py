from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)
model = joblib.load("../model_pipeline.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        data = {
            "distance_km": float(request.form["distance_km"]),
            "preparation_time_min": float(request.form["preparation_time_min"]),
            "courier_experience_yrs": float(request.form["courier_experience_yrs"]),
            "time_of_day": request.form["time_of_day"],
            "weather": request.form["weather"],
            "traffic_level": request.form["traffic_level"],
            "vehicle_type": request.form["vehicle_type"]
        }

        df = pd.DataFrame([data])
        prediction = round(model.predict(df)[0], 2)

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
