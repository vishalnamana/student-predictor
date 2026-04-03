from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# Load data
data = pd.read_csv("student_data.csv")
X = data[['hours_study', 'attendance']]
y = data['marks']

# Train model
model = LinearRegression()
model.fit(X, y)

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None

    if request.method == 'POST':
        hours = float(request.form['hours'])
        attendance = float(request.form['attendance'])

        new_data = pd.DataFrame([[hours, attendance]], 
                                columns=['hours_study', 'attendance'])
        
        prediction = model.predict(new_data)[0]

    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)