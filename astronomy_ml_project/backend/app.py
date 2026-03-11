from flask import Flask, request, jsonify
import pickle
from flask_cors import CORS

# create flask app
app = Flask(__name__)
CORS(app)

# load trained model
model = pickle.load(open("../model/star_model.pkl", "rb"))

@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    temperature = data["temperature"]
    luminosity = data["luminosity"]
    radius = data["radius"]
    magnitude = data["magnitude"]

    features = [[temperature, luminosity, radius, magnitude]]

    star_types = {
    0: "Brown Dwarf",
    1: "Red Dwarf",
    2: "White Dwarf",
    3: "Main Sequence",
    4: "Supergiant",
    5: "Hypergiant"
}


    prediction = int(model.predict(features)[0])
    
    #return jsonify({"star_type": int(prediction)})
    return jsonify({
    "star_type": prediction,
    "star_name": star_types[prediction]
})

if __name__ == "__main__":
    app.run(debug=True)