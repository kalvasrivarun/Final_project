from flask import Flask, render_template, request, redirect, url_for, flash, session
import numpy as np
import joblib
import os
import json
from werkzeug.security import check_password_hash, generate_password_hash
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'change_me_secret')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
USER_STORE = os.path.join(BASE_DIR, 'users.json')

model = load_model('LSTM_GRU_model.h5')
tokenizer = joblib.load('LSTM_GRU_tokenizer.pkl')
max_len = 150  


def load_users():
    if not os.path.exists(USER_STORE):
        users = {
            'admin@gmail.com': generate_password_hash('admin')
        }
        save_users(users)
        return users

    with open(USER_STORE, 'r', encoding='utf-8') as file:
        return json.load(file)


def save_users(users):
    with open(USER_STORE, 'w', encoding='utf-8') as file:
        json.dump(users, file, indent=2)

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/chart')
def chart():
    return render_template('chart.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username'].strip()
        password = request.form['password']

        users = load_users()
        stored_password = users.get(username)

        if stored_password and check_password_hash(stored_password, password):
            session['username'] = username
            return redirect(url_for('predict'))

        flash('Invalid username or password. Please try again.', 'error')

    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username'].strip()
        password = request.form['password']
        confirm = request.form['confirm_password']

        if not username or not password:
            flash('Please fill in all fields.', 'error')
            return render_template('register.html')

        if password != confirm:
            flash('Passwords do not match.', 'error')
            return render_template('register.html')

        users = load_users()
        if username in users:
            flash('Username already exists. Choose another one.', 'error')
            return render_template('register.html')

        users[username] = generate_password_hash(password)
        save_users(users)

        flash('Registration successful. Please log in.', 'success')
        return redirect(url_for('login'))

    return render_template('register.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    flash('You have been logged out.', 'success')
    return redirect(url_for('home'))

@app.route('/predict', methods=['POST', 'GET'])
def predict():
    if 'username' not in session:
        flash('Please login first to continue.', 'error')
        return redirect(url_for('login'))

    if request.method == 'POST':
        input_text = request.form['text_input']
        input_seq = tokenizer.texts_to_sequences([input_text])
        input_padded = pad_sequences(input_seq, maxlen=max_len)

        prediction = model.predict(input_padded)
        predicted_class = np.argmax(prediction, axis=1)[0]

        if predicted_class == 0:
            result = "Given Text is belonging to 'Control' text"
        else:
            result = "Given Text is belonging to 'Depression' text"

        return render_template('result.html', prediction=result)

    return render_template('input.html')

@app.route('/result', methods=['GET', 'POST'])
def result():
    return render_template('result.html')

if __name__ == '__main__':
    app.run(debug=True)
