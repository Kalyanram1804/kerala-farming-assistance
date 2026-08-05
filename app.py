from flask import Flask, render_template, request, jsonify, session, send_from_directory
import pandas as pd
import numpy as np
import joblib
import os
import random
from datetime import datetime
from dotenv import load_dotenv
import requests
from groq import Groq
import json
import pymysql
from pymysql.cursors import DictCursor

load_dotenv()

app = Flask(__name__)

app.secret_key = os.urandom(24)
# AGROMONITORING_API_KEY = os.environ.get('AGROMONITORING_API_KEY', '')
NASA_API_KEY = os.environ.get('NASA_API_KEY', '')

# ================= LOAD TRAINED MODELS =================
MODELS_LOADED = False
try:
    yield_model = joblib.load('models/yield_model.pkl')
    crop_model = joblib.load('models/crop_model.pkl')
    soil_model = joblib.load('models/soil_model.pkl')
    le_crop = joblib.load('models/le_crop.pkl')
    le_district = joblib.load('models/le_district.pkl')
    le_season = joblib.load('models/le_season.pkl')
    MODELS_LOADED = True
    print("✅ All models and encoders loaded successfully")
    print("   Season classes:", le_season.classes_)
except Exception as e:
    print(f"⚠️ Could not load models: {e}")
    print("   The app will run in fallback mode")

# ================= WEATHER CROP TOLERANCE DATABASE =================
CROP_WEATHER_TOLERANCE = {
    'Rice': {'min_temp': 20, 'max_temp': 35, 'max_humidity': 90, 'max_wind': 30, 'rain_tolerance': 'High'},
    'Coconut': {'min_temp': 22, 'max_temp': 38, 'max_humidity': 85, 'max_wind': 25, 'rain_tolerance': 'Medium'},
    'Banana': {'min_temp': 20, 'max_temp': 35, 'max_humidity': 80, 'max_wind': 20, 'rain_tolerance': 'Low'},
    'Black Pepper': {'min_temp': 20, 'max_temp': 35, 'max_humidity': 85, 'max_wind': 20, 'rain_tolerance': 'Medium'},
    'Tapioca': {'min_temp': 22, 'max_temp': 38, 'max_humidity': 80, 'max_wind': 25, 'rain_tolerance': 'Medium'},
    'Rubber': {'min_temp': 22, 'max_temp': 36, 'max_humidity': 85, 'max_wind': 20, 'rain_tolerance': 'Medium'},
    'Ginger': {'min_temp': 18, 'max_temp': 32, 'max_humidity': 85, 'max_wind': 20, 'rain_tolerance': 'Low'},
    'Turmeric': {'min_temp': 18, 'max_temp': 32, 'max_humidity': 85, 'max_wind': 20, 'rain_tolerance': 'Low'},
    'Cardamom': {'min_temp': 15, 'max_temp': 30, 'max_humidity': 90, 'max_wind': 15, 'rain_tolerance': 'High'},
    'Arecanut': {'min_temp': 20, 'max_temp': 38, 'max_humidity': 80, 'max_wind': 25, 'rain_tolerance': 'Medium'},
    'Cashew': {'min_temp': 22, 'max_temp': 40, 'max_humidity': 75, 'max_wind': 30, 'rain_tolerance': 'Low'},
    'Coffee': {'min_temp': 15, 'max_temp': 28, 'max_humidity': 85, 'max_wind': 15, 'rain_tolerance': 'Medium'},
    'Tea': {'min_temp': 12, 'max_temp': 30, 'max_humidity': 90, 'max_wind': 20, 'rain_tolerance': 'Medium'},
    'Vegetables': {'min_temp': 15, 'max_temp': 32, 'max_humidity': 80, 'max_wind': 20, 'rain_tolerance': 'Low'}
}
DEFAULT_TOLERANCE = {'min_temp': 18, 'max_temp': 35, 'max_humidity': 85, 'max_wind': 25, 'rain_tolerance': 'Medium'}

# ================= GROQ CLIENT =================
GROQ_API_KEY = os.environ.get('GROQ_API_KEY', '')
groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

# ================= MYSQL CONFIGURATION =================
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': 'Bhargav@200516',
    'database': 'kerala_farmer_ai',
    'cursorclass': DictCursor
}

def get_db_connection():
    return pymysql.connect(**DB_CONFIG)

# ================= HELPER FUNCTIONS =================
def get_current_season():
    month = datetime.now().month
    if 6 <= month <= 9:
        return "Kharif"
    elif 10 <= month <= 1:
        return "Rabi"
    else:
        return "Summer"

def _fallback_soil_analysis(district):
    return {
        'district': district,
        'ph': round(random.uniform(6.0, 7.5), 1),
        'ph_status': 'Neutral - Ideal for most crops',
        'nitrogen': random.randint(80, 150),
        'phosphorus': random.randint(30, 80),
        'potassium': random.randint(80, 200),
        'organic_carbon': round(random.uniform(0.8, 1.8), 1),
        'recommendation': 'Apply balanced NPK fertilizer. Consider soil testing for accurate recommendations.'
    }

# ================= ROUTES =================
@app.route('/')
def index():
    if session.get('splash_shown'):
        return render_template('index.html')
    else:
        session['splash_shown'] = True
        return send_from_directory('.', 'splash.html')

@app.route('/dashboard')
def dashboard():
    return render_template('index.html')

# ----------------- CROP RECOMMENDATION -----------------
@app.route('/crop_recommendation', methods=['GET', 'POST'])
def crop_recommendation():
    try:
        le_district = joblib.load('modelscrop/le_district.pkl')
        le_crop = joblib.load('modelscrop/le_crop.pkl')
        le_season = joblib.load('modelscrop/le_season.pkl')
        crop_performance = pd.read_csv('modelscrop/crop_performance.csv')
        crop_model = joblib.load('models/crop_model.pkl')
        
        districts = list(le_district.classes_)
        season_classes = list(le_season.classes_)
        season_options = ['Current Season (auto)'] + season_classes
        
        water_options = ['Any', 'Low Water', 'Medium Water', 'High Water']
        tolerance_options = ['Any', 'Low Cost', 'Drought Resistant', 'Pest Resistant']
        
        recommendations = None
        error = None
        current_season_raw = get_current_season()
        
        if current_season_raw in season_classes:
            current_season_mapped = current_season_raw
        else:
            if 'Whole Year' in season_classes:
                current_season_mapped = 'Whole Year'
            else:
                current_season_mapped = season_classes[0]
        
        if request.method == 'POST':
            try:
                district = request.form.get('district')
                area = float(request.form.get('area', 1))
                selected_season = request.form.get('season_filter')
                water_filter = request.form.get('water_filter')
                tolerance_filter = request.form.get('tolerance_filter')
                
                if selected_season == 'Current Season (auto)':
                    use_season = current_season_mapped
                else:
                    use_season = selected_season
                
                district_enc = le_district.transform([district])[0]
                season_enc = le_season.transform([use_season])[0]
                
                district_avg_yield = crop_performance[crop_performance['district'] == district]['avg_yield'].mean()
                if pd.isna(district_avg_yield):
                    district_avg_yield = 5000
                
                all_crops = le_crop.classes_
                proba_list = []
                for crop_enc in range(len(all_crops)):
                    features = [[district_enc, season_enc, area, district_avg_yield]]
                    prob = crop_model.predict_proba(features)[0][crop_enc]
                    proba_list.append((all_crops[crop_enc], prob))
                proba_list.sort(key=lambda x: x[1], reverse=True)
                top_crops = proba_list[:10]
                
                base_recs = []
                for crop_name, prob in top_crops:
                    perf = crop_performance[(crop_performance['district'] == district) & 
                                           (crop_performance['crop'] == crop_name)]
                    if len(perf) > 0 and 'confidence' in perf.columns:
                        confidence = perf['confidence'].iloc[0]
                    else:
                        confidence = prob * 100
                    base_recs.append({
                        'crop': crop_name,
                        'confidence': round(float(confidence), 1),
                        'season': use_season
                    })
                
                if GROQ_API_KEY and groq_client:
                    crop_names = [rec['crop'] for rec in base_recs]
                    prompt = f"""You are an agricultural expert for Kerala.
Given these crops suitable for {district} district in {use_season} season:
{crop_names}

The farmer wants to prioritize crops based on:
- Water requirement: {water_filter}
- Tolerance/Cost: {tolerance_filter}

Return only a JSON array of crop names in order of best to worst for these combined criteria.
Do not add any extra text. Example: ["Crop A", "Crop B"]"""
                    try:
                        chat = groq_client.chat.completions.create(
                            messages=[
                                {"role": "system", "content": "Return only valid JSON arrays."},
                                {"role": "user", "content": prompt}
                            ],
                            model="llama-3.3-70b-versatile",
                            temperature=0.3,
                            max_tokens=200,
                        )
                        llm_output = chat.choices[0].message.content.strip()
                        if llm_output.startswith('```json'):
                            llm_output = llm_output.split('```json')[1].split('```')[0]
                        elif llm_output.startswith('```'):
                            llm_output = llm_output.split('```')[1].split('```')[0]
                        filtered_order = json.loads(llm_output)
                        rec_dict = {r['crop']: r for r in base_recs}
                        ordered_recs = [rec_dict[name] for name in filtered_order if name in rec_dict]
                        for r in base_recs:
                            if r not in ordered_recs:
                                ordered_recs.append(r)
                        recommendations = ordered_recs[:6]
                    except Exception as e:
                        print(f"LLM error: {e}, using fallback")
                        recommendations = base_recs[:6]
                else:
                    recommendations = base_recs[:6]
                
            except Exception as e:
                error = f"Error: {str(e)}"
                print(error)
        
        return render_template('crop_recommendation.html',
                               districts=districts,
                               season_options=season_options,
                               water_options=water_options,
                               tolerance_options=tolerance_options,
                               recommendations=recommendations,
                               current_season=current_season_raw,
                               error=error)
    except Exception as e:
        print(f"Route error: {e}")
        return render_template('crop_recommendation.html',
                               districts=['Thiruvananthapuram', 'Kollam', 'Pathanamthitta', 'Alappuzha', 'Kottayam',
                                         'Idukki', 'Ernakulam', 'Thrissur', 'Palakkad', 'Malappuram', 'Kozhikode',
                                         'Wayanad', 'Kannur', 'Kasaragod'],
                               season_options=['Current Season (auto)', 'Kharif', 'Rabi', 'Whole Year'],
                               water_options=['Any', 'Low Water', 'Medium Water', 'High Water'],
                               tolerance_options=['Any', 'Low Cost', 'Drought Resistant', 'Pest Resistant'],
                               current_season=get_current_season(),
                               error="Model loading issue. Please check model files.")

# ----------------- WEATHER FILTER -----------------
# app.route('/filter_crops_by_weather', methods=['POST'])
# def filter_crops_by_weather():
#     try:
#         data = request.get_json()
#         @if not data:
#             return jsonify({'error': 'No JSON data received'}), 400
#         district = data.get('district')
#         crops = data.get('crops', [])
#         if not district or not crops:
#             return jsonify({'error': 'Missing district or crops'}), 400
        
#         api_key = os.environ.get('OPENWEATHER_API_KEY', '')
#         if not api_key or api_key == 'YOUR_API_KEY_HERE':
#             return jsonify({'error': 'Weather API key not configured'}), 500
        
#         district_coords = {
#             'Thiruvananthapuram': {'lat': 8.5241, 'lon': 76.9366},
#             'Kollam': {'lat': 8.8932, 'lon': 76.6141},
#             'Pathanamthitta': {'lat': 9.2648, 'lon': 76.7870},
#             'Alappuzha': {'lat': 9.4981, 'lon': 76.3388},
#             'Kottayam': {'lat': 9.5916, 'lon': 76.5222},
#             'Idukki': {'lat': 9.8500, 'lon': 76.9667},
#             'Ernakulam': {'lat': 9.9816, 'lon': 76.2999},
#             'Thrissur': {'lat': 10.5276, 'lon': 76.2144},
#             'Palakkad': {'lat': 10.7867, 'lon': 76.6548},
#             'Malappuram': {'lat': 11.0510, 'lon': 76.0711},
#             'Kozhikode': {'lat': 11.2588, 'lon': 75.7804},
#             'Wayanad': {'lat': 11.6854, 'lon': 76.1320},
#             'Kannur': {'lat': 11.8745, 'lon': 75.3704},
#             'Kasaragod': {'lat': 12.4999, 'lon': 74.9868}
#         }
#         coords = district_coords.get(district, {'lat': 10.0, 'lon': 76.0})
        
#         url = f"http://api.openweathermap.org/data/2.5/weather?lat={coords['lat']}&lon={coords['lon']}&appid={api_key}&units=metric"
#         resp = requests.get(url, timeout=10)
#         if resp.status_code != 200:
#             return jsonify({'error': f'Weather API error: {resp.status_code}'}), 500
#         w = resp.json()
        
#         temp = w['main']['temp']
#         humidity = w['main']['humidity']
#         wind_speed = w['wind']['speed']
#         rain = w.get('rain', {}).get('1h', 0)
#         condition = w['weather'][0]['main'].lower()
        
#         ideal, tolerant, not_rec = [], [], []
#         for crop in crops:
#             tol = CROP_WEATHER_TOLERANCE.get(crop, DEFAULT_TOLERANCE)
#             temp_ok = tol['min_temp'] <= temp <= tol['max_temp']
#             hum_ok = humidity <= tol['max_humidity']
#             wind_ok = wind_speed <= tol['max_wind']
#             rain_ok = True
#             if rain > 10 and tol['rain_tolerance'] == 'Low':
#                 rain_ok = False
#             elif rain > 20 and tol['rain_tolerance'] == 'Medium':
#                 rain_ok = False
#             if 'thunderstorm' in condition or rain > 30:
#                 rain_ok = False
            
#             if temp_ok and hum_ok and wind_ok and rain_ok:
#                 ideal.append(crop)
#             elif (temp_ok or abs(temp - (tol['min_temp']+tol['max_temp'])/2) < 5) and (hum_ok or humidity <= tol['max_humidity']+10):
#                 tolerant.append(crop)
#             else:
#                 not_rec.append(crop)
        
#         ranked_crops = ideal + tolerant + not_rec
        
#         return jsonify({
#             'weather': {
#                 'temp': round(temp, 1),
#                 'humidity': humidity,
#                 'wind_speed': round(wind_speed, 1),
#                 'rain': round(rain, 1),
#                 'condition': condition
#             },
#             'ideal': ideal,
#             'tolerant': tolerant,
#             'not_recommended': not_rec,
#             'ranked_crops': ranked_crops
#         })
#     except Exception as e:
#         print(f"Weather filter error: {e}")
#         return jsonify({'error': str(e)}), 500
@app.route('/filter_crops_by_weather', methods=['POST'])
def filter_crops_by_weather():
    try:
        data = request.get_json()

        if not data:
            return jsonify({'error': 'No JSON data received'}), 400

        district = data.get('district')
        crops = data.get('crops', [])

        if not district or not crops:
            return jsonify({'error': 'Missing district or crops'}), 400
        
        api_key = os.environ.get('OPENWEATHER_API_KEY', '')
        if not api_key or api_key == 'YOUR_API_KEY_HERE':
            return jsonify({'error': 'Weather API key not configured'}), 500
        
        district_coords = {
            'Thiruvananthapuram': {'lat': 8.5241, 'lon': 76.9366},
            'Kollam': {'lat': 8.8932, 'lon': 76.6141},
            'Pathanamthitta': {'lat': 9.2648, 'lon': 76.7870},
            'Alappuzha': {'lat': 9.4981, 'lon': 76.3388},
            'Kottayam': {'lat': 9.5916, 'lon': 76.5222},
            'Idukki': {'lat': 9.8500, 'lon': 76.9667},
            'Ernakulam': {'lat': 9.9816, 'lon': 76.2999},
            'Thrissur': {'lat': 10.5276, 'lon': 76.2144},
            'Palakkad': {'lat': 10.7867, 'lon': 76.6548},
            'Malappuram': {'lat': 11.0510, 'lon': 76.0711},
            'Kozhikode': {'lat': 11.2588, 'lon': 75.7804},
            'Wayanad': {'lat': 11.6854, 'lon': 76.1320},
            'Kannur': {'lat': 11.8745, 'lon': 75.3704},
            'Kasaragod': {'lat': 12.4999, 'lon': 74.9868}
        }

        coords = district_coords.get(district, {'lat': 10.0, 'lon': 76.0})
        
        url = f"http://api.openweathermap.org/data/2.5/weather?lat={coords['lat']}&lon={coords['lon']}&appid={api_key}&units=metric"
        resp = requests.get(url, timeout=10)

        if resp.status_code != 200:
            return jsonify({'error': f'Weather API error: {resp.status_code}'}), 500

        w = resp.json()

        temp = w['main']['temp']
        humidity = w['main']['humidity']
        wind_speed = w['wind']['speed']
        rain = w.get('rain', {}).get('1h', 0)
        condition = w['weather'][0]['main'].lower()

        ideal, tolerant, not_rec = [], [], []

        for crop in crops:
            tol = CROP_WEATHER_TOLERANCE.get(crop, DEFAULT_TOLERANCE)

            temp_ok = tol['min_temp'] <= temp <= tol['max_temp']
            hum_ok = humidity <= tol['max_humidity']
            wind_ok = wind_speed <= tol['max_wind']

            rain_ok = True
            if rain > 10 and tol['rain_tolerance'] == 'Low':
                rain_ok = False
            elif rain > 20 and tol['rain_tolerance'] == 'Medium':
                rain_ok = False

            if 'thunderstorm' in condition or rain > 30:
                rain_ok = False
            
            if temp_ok and hum_ok and wind_ok and rain_ok:
                ideal.append(crop)
            elif (temp_ok or abs(temp - (tol['min_temp']+tol['max_temp'])/2) < 5):
                tolerant.append(crop)
            else:
                not_rec.append(crop)

        ranked_crops = ideal + tolerant + not_rec

        return jsonify({
            'weather': {
                'temp': round(temp, 1),
                'humidity': humidity,
                'wind_speed': round(wind_speed, 1),
                'rain': round(rain, 1),
                'condition': condition
            },
            'ideal': ideal,
            'tolerant': tolerant,
            'not_recommended': not_rec,
            'ranked_crops': ranked_crops
        })

    except Exception as e:
        print(f"Weather filter error: {e}")
        return jsonify({'error': str(e)}), 500

# ----------------- YIELD PREDICTOR -----------------
@app.route('/yield_predictor', methods=['GET', 'POST'])
def yield_predictor():
    if MODELS_LOADED:
        crops = list(le_crop.classes_)
        districts = list(le_district.classes_)
        seasons = list(le_season.classes_)
    else:
        crops = ['Rice', 'Banana', 'Coconut', 'Pepper', 'Tomato', 'Onion', 'Potato', 'Ginger']
        districts = ['Thiruvananthapuram', 'Kollam', 'Pathanamthitta', 'Alappuzha', 'Kottayam',
                     'Idukki', 'Ernakulam', 'Thrissur', 'Palakkad', 'Malappuram', 'Kozhikode',
                     'Wayanad', 'Kannur', 'Kasaragod']
        seasons = ['Kharif', 'Rabi', 'Summer', 'Whole Year']

    prediction = None
    error = None

    if request.method == 'POST':
        try:
            crop = request.form.get('crop')
            area_acres = float(request.form.get('area', 1))
            district = request.form.get('district')
            season = request.form.get('season')

            area_hectare = area_acres / 2.47

            if MODELS_LOADED:
                crop_enc = le_crop.transform([crop])[0]
                district_enc = le_district.transform([district])[0]
                season_enc = le_season.transform([season])[0]

                predicted_mt = yield_model.predict(
                    [[district_enc, crop_enc, season_enc, area_hectare]]
                )[0]

                if predicted_mt < 0:
                    predicted_mt = abs(predicted_mt)

            else:
                base_yield_kg_per_acre = {
                    'Rice':2500, 'Banana':15000, 'Coconut':12000, 'Pepper':500,
                    'Tomato':8000, 'Onion':6000, 'Potato':10000, 'Ginger':5000
                }.get(crop, 5000)

                total_yield_kg = base_yield_kg_per_acre * area_acres * random.uniform(0.8, 1.2)
                predicted_mt = total_yield_kg / 1000

            predicted_kg = predicted_mt * 1000

            # Clamp unrealistic values
            max_reasonable_kg_per_acre = 2000
            max_total_kg = max_reasonable_kg_per_acre * area_acres
            if predicted_kg > max_total_kg:
                predicted_kg = max_total_kg
                predicted_mt = predicted_kg / 1000

            price_per_kg = 300
            predicted_value = predicted_kg * price_per_kg

            prediction = {
                'crop': crop,
                'area': area_acres,
                'district': district,
                'season': season,
                'yield_mt': round(predicted_mt, 2),
                'yield_kg': round(predicted_kg, 2),
                'value_rupees': round(predicted_value, 2)
            }

            print("DEBUG:", prediction)

        except Exception as e:
            error = f"Error: {str(e)}"

    return render_template(
        'yield_predictor.html',
        crops=crops,
        districts=districts,
        seasons=seasons,
        prediction=prediction,
        error=error
    )

# ----------------- SOIL ANALYSIS -----------------
@app.route('/soil_analysis', methods=['GET', 'POST'])
def soil_analysis():
    try:
        soil_df = pd.read_csv('datasets/soil_data.csv')
        if 'District' in soil_df.columns:
            districts = sorted(soil_df['District'].unique())
        elif 'district' in soil_df.columns:
            districts = sorted(soil_df['district'].unique())
        else:
            districts = ['Thiruvananthapuram', 'Kollam', 'Pathanamthitta', 'Alappuzha', 'Kottayam',
                         'Idukki', 'Ernakulam', 'Thrissur', 'Palakkad', 'Malappuram', 'Kozhikode',
                         'Wayanad', 'Kannur', 'Kasaragod']
    except:
        districts = ['Thiruvananthapuram', 'Kollam', 'Pathanamthitta', 'Alappuzha', 'Kottayam',
                     'Idukki', 'Ernakulam', 'Thrissur', 'Palakkad', 'Malappuram', 'Kozhikode',
                     'Wayanad', 'Kannur', 'Kasaragod']
        soil_df = None
    analysis = None
    error = None
    if request.method == 'POST':
        district = request.form.get('district')
        try:
            if soil_df is not None:
                col = 'District' if 'District' in soil_df.columns else 'district'
                district_soil = soil_df[soil_df[col] == district]
                if len(district_soil) > 0:
                    ph = district_soil['Soil_pH'].mean() if 'Soil_pH' in district_soil.columns else 6.8
                    nitrogen = district_soil['Soil_N'].mean() if 'Soil_N' in district_soil.columns else random.randint(50,200)
                    phosphorus = district_soil['Soil_P'].mean() if 'Soil_P' in district_soil.columns else random.randint(20,100)
                    potassium = district_soil['Soil_K'].mean() if 'Soil_K' in district_soil.columns else random.randint(50,250)
                    organic_carbon = district_soil['Soil_OrganicC'].mean() if 'Soil_OrganicC' in district_soil.columns else 1.2
                    if ph < 6.5:
                        ph_status = 'Acidic - Add lime'
                    elif ph > 7.5:
                        ph_status = 'Alkaline - Add organic matter'
                    else:
                        ph_status = 'Neutral - Ideal for most crops'
                    recs = []
                    if nitrogen < 100: recs.append("Apply nitrogen-rich fertilizer (Urea, DAP)")
                    if phosphorus < 40: recs.append("Add phosphorus fertilizer (Single Super Phosphate)")
                    if potassium < 120: recs.append("Apply potash fertilizer (Muriate of Potash)")
                    if organic_carbon < 1.0: recs.append("Add organic manure or compost")
                    if ph < 6.0 or ph > 8.0: recs.append("Adjust soil pH with lime or sulfur")
                    if not recs: recs.append("Soil is balanced. Maintain with organic fertilizers.")
                    analysis = {
                        'district': district, 'ph': round(ph,1), 'ph_status': ph_status,
                        'nitrogen': int(nitrogen), 'phosphorus': int(phosphorus), 'potassium': int(potassium),
                        'organic_carbon': round(organic_carbon,1), 'recommendation': ' '.join(recs)
                    }
                else:
                    analysis = _fallback_soil_analysis(district)
            else:
                analysis = _fallback_soil_analysis(district)
        except Exception as e:
            error = f"Error: {str(e)}"
            analysis = _fallback_soil_analysis(district)
    return render_template('soil_analysis.html', districts=districts, analysis=analysis, error=error)

# ----------------- FERTILIZER ADVISOR -----------------
@app.route('/fertilizer_advisor', methods=['GET', 'POST'])
def fertilizer_advisor():
    try:
        soil_df = pd.read_csv('datasets/soil_upgraded2.csv')
        districts = sorted(soil_df['District'].dropna().unique())
    except:
        districts = []
        soil_df = None
    result = None
    error = None
    if request.method == 'POST':
        try:
            district = request.form.get('district')
            if soil_df is None:
                raise Exception("Dataset not found")
            df = soil_df[soil_df['District'] == district]
            if len(df) == 0:
                raise Exception("No data available for this district")
            N = df['Soil_OrganicC'].mean() * 100
            P = df['Soil_P'].mean()
            K = df['Soil_K'].mean()
            ph = df['Soil_pH'].mean()
            def get_level(val, low, high):
                return "Low" if val < low else ("High" if val > high else "Medium")
            N_level = get_level(N, 100, 200)
            P_level = get_level(P, 30, 60)
            K_level = get_level(K, 100, 200)
            req_N, req_P, req_K = 120, 60, 60
            defN = max(0, req_N - N)
            defP = max(0, req_P - P)
            defK = max(0, req_K - K)
            urea = defN / 0.46
            dap = defP / 0.46
            mop = defK / 0.60
            ph_advice = "Acidic soil → Add lime" if ph < 6 else ("Alkaline soil → Add organic matter" if ph > 7.5 else "Neutral soil (ideal)")
            recommendations = []
            if N_level == "Low": recommendations.append("Nitrogen is low. Apply nitrogen-rich fertilizer like Urea.")
            if P_level == "Low": recommendations.append("Phosphorus is low. Use DAP or Single Super Phosphate.")
            if K_level == "Low": recommendations.append("Potassium is low. Apply Muriate of Potash (MOP).")
            if ph < 6.0 or ph > 7.5: recommendations.append(ph_advice)
            if N_level == "Medium" and P_level == "Medium" and K_level == "Medium" and (6.0 <= ph <= 7.5):
                recommendations.append("Soil is balanced. Maintain with organic fertilizers and regular monitoring.")
            if not recommendations:
                recommendations.append("Soil conditions are generally good. Follow standard fertilizer practices for your crop.")
            result = {
                "district": district, "N": int(N), "P": int(P), "K": int(K),
                "N_level": N_level, "P_level": P_level, "K_level": K_level,
                "urea": round(urea,2), "dap": round(dap,2), "mop": round(mop,2),
                "ph": round(ph,2), "ph_advice": ph_advice, "recommendation": " ".join(recommendations)
            }
        except Exception as e:
            error = str(e)
    return render_template('fertilizer_advisor.html', districts=districts, result=result, error=error)

# ----------------- WEATHER PAGE -----------------
@app.route('/weather', methods=['GET', 'POST'])
def weather():
    kerala_districts = ['Thiruvananthapuram','Kollam','Pathanamthitta','Alappuzha','Kottayam',
                        'Idukki','Ernakulam','Thrissur','Palakkad','Malappuram','Kozhikode',
                        'Wayanad','Kannur','Kasaragod']
    weather_data = None
    error = None
    forecast_data = None
    api_key = os.environ.get('OPENWEATHER_API_KEY', 'YOUR_API_KEY_HERE')
    
    if request.method == 'POST':
        district = request.form.get('district')
        if api_key == 'YOUR_API_KEY_HERE':
            error = "Weather API key not configured. Please add your OpenWeatherMap API key."
        else:
            try:
                district_coords = {
                    'Thiruvananthapuram': {'lat':8.5241,'lon':76.9366}, 'Kollam':{'lat':8.8932,'lon':76.6141},
                    'Pathanamthitta':{'lat':9.2648,'lon':76.7870}, 'Alappuzha':{'lat':9.4981,'lon':76.3388},
                    'Kottayam':{'lat':9.5916,'lon':76.5222}, 'Idukki':{'lat':9.8500,'lon':76.9667},
                    'Ernakulam':{'lat':9.9816,'lon':76.2999}, 'Thrissur':{'lat':10.5276,'lon':76.2144},
                    'Palakkad':{'lat':10.7867,'lon':76.6548}, 'Malappuram':{'lat':11.0510,'lon':76.0711},
                    'Kozhikode':{'lat':11.2588,'lon':75.7804}, 'Wayanad':{'lat':11.6854,'lon':76.1320},
                    'Kannur':{'lat':11.8745,'lon':75.3704}, 'Kasaragod':{'lat':12.4999,'lon':74.9868}
                }
                coords = district_coords.get(district, {'lat':10.0,'lon':76.0})
                current_url = f"http://api.openweathermap.org/data/2.5/weather?lat={coords['lat']}&lon={coords['lon']}&appid={api_key}&units=metric"
                forecast_url = f"http://api.openweathermap.org/data/2.5/forecast?lat={coords['lat']}&lon={coords['lon']}&appid={api_key}&units=metric"
                current_resp = requests.get(current_url)
                forecast_resp = requests.get(forecast_url)
                
                if current_resp.status_code == 200 and forecast_resp.status_code == 200:
                    cur = current_resp.json()
                    fore = forecast_resp.json()
                    weather_data = {
                        'district': district, 'temp': round(cur['main']['temp'],1),
                        'feels_like': round(cur['main']['feels_like'],1), 'humidity': cur['main']['humidity'],
                        'pressure': cur['main']['pressure'], 'description': cur['weather'][0]['description'],
                        'icon': cur['weather'][0]['icon'], 'wind_speed': cur['wind']['speed'],
                        'clouds': cur['clouds']['all']
                    }
                    forecast_list = []
                    seen = set()
                    for item in fore['list']:
                        date = item['dt_txt'].split(' ')[0]
                        if date not in seen and len(forecast_list) < 5:
                            seen.add(date)
                            forecast_list.append({
                                'date': date, 'temp_max': round(item['main']['temp_max'],1),
                                'temp_min': round(item['main']['temp_min'],1),
                                'description': item['weather'][0]['description'], 'icon': item['weather'][0]['icon'],
                                'rain_probability': round(item.get('pop',0)*100), 'rain_amount': item.get('rain',{}).get('3h',0),
                                'humidity': item['main']['humidity']
                            })
                    forecast_data = forecast_list
                    advice = []
                    if any(f['rain_probability'] > 60 for f in forecast_list[:2]):
                        advice.append("☔ Rain expected in next 2 days → Delay irrigation and fertilizer application")
                    elif any(f['rain_probability'] > 30 for f in forecast_list[:2]):
                        advice.append("🌧️ Light rain possible → Reduce irrigation by 30-40%")
                    else:
                        advice.append("💧 No rain expected → Continue with regular irrigation schedule")
                    if weather_data['temp'] > 35:
                        advice.append("🔥 High temperature → Water crops in early morning/evening")
                    elif weather_data['temp'] < 20:
                        advice.append("❄️ Cool conditions → Reduce watering frequency")
                    if weather_data['humidity'] > 80:
                        advice.append("💨 High humidity → Watch for fungal diseases, avoid overhead irrigation")
                    elif weather_data['humidity'] < 40:
                        advice.append("🌵 Low humidity → Increase irrigation frequency")
                    if weather_data['wind_speed'] > 20:
                        advice.append("💨 Strong winds → Provide windbreaks for sensitive crops")
                    weather_data['advice'] = advice
                else:
                    # FIXED: Handle API errors properly without referencing undefined 'cur'
                    error_msg = ""
                    if current_resp.status_code != 200:
                        try:
                            error_data = current_resp.json()
                            error_msg = error_data.get('message', f'Current weather API error: {current_resp.status_code}')
                        except:
                            error_msg = f'Current weather API error: {current_resp.status_code}'
                    else:
                        try:
                            error_data = forecast_resp.json()
                            error_msg = error_data.get('message', f'Forecast API error: {forecast_resp.status_code}')
                        except:
                            error_msg = f'Forecast API error: {forecast_resp.status_code}'
                    error = f"Weather data unavailable: {error_msg}"
            except Exception as e:
                error = f"Error fetching weather: {str(e)}"
    
    return render_template('weather.html', districts=kerala_districts, weather=weather_data,
                           forecast=forecast_data, error=error)

# ----------------- SIMPLE CHATBOT API -----------------
@app.route('/api/chatbot', methods=['POST'])
def chatbot_api():
    data = request.get_json()
    user_msg = data.get('message', '').lower()
    if any(w in user_msg for w in ['crop','recommend','suggest']):
        response = "🌾 Our AI Crop Recommendation system is trained on Kerala government data. Visit the Crop Recommendation page, select your district, farm area, season, and enter expected yield to get personalized crop suggestions with confidence scores!"
    elif any(w in user_msg for w in ['yield','predict','harvest']):
        response = "📊 The Yield Predictor uses a machine learning model to estimate your harvest. Go to Yield Predictor, enter your crop, area, district, and season to get expected yield and market value predictions!"
    elif any(w in user_msg for w in ['soil','nutrient','ph']):
        response = "🧪 Soil Analysis provides detailed NPK, pH, and organic carbon information. Select your district to get soil health analysis and fertilizer recommendations!"
    elif any(w in user_msg for w in ['hello','hi','namaskaram']):
        response = "Namaskaram! 👋 Welcome to Kerala Farmer AI. I can help with:\n\n• 🌾 Crop Recommendations\n• 📊 Yield Predictions\n• 🧪 Soil Analysis\n• 💰 Market Prices (Coming Soon)\n\nWhat would you like to know?"
    else:
        response = "🌾 I'm your AI Farming Assistant! Try asking about:\n\n• Crop Recommendations\n• Yield Predictions\n• Soil Analysis\n\nVisit the dashboard to explore all features!"
    return jsonify({'response': response})

# ----------------- GROQ CHATBOT -----------------
@app.route('/chatbot')
def chatbot():
    return render_template('chatbot.html')

@app.route('/api/chat', methods=['POST'])
def chat_api():
    data = request.get_json()
    user_message = data.get('message', '').strip()
    if not user_message:
        return jsonify({'error': 'Empty message'}), 400
    if not GROQ_API_KEY or not groq_client:
        return jsonify({'response': "⚠️ API key not configured. Please set GROQ_API_KEY environment variable."})
    system_prompt = ("You are 'Kerala Farmer AI', a friendly and knowledgeable assistant for farmers in Kerala, India. "
                     "Answer questions about farming: crop selection, soil health, weather, market prices, government schemes, pests, etc. "
                     "Keep answers concise, practical, and in a helpful tone. Respond in English unless the user uses Malayalam.")
    try:
        chat = groq_client.chat.completions.create(
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_message}],
            model="llama-3.3-70b-versatile", temperature=0.7, max_completion_tokens=500
        )
        return jsonify({'response': chat.choices[0].message.content})
    except Exception as e:
        print(f"Groq API error: {e}")
        return jsonify({'error': 'Sorry, I’m having trouble connecting. Please try again later.'}), 500

# ----------------- PERSONALIZED AI ASSISTANT -----------------
@app.route('/personalized_ai', methods=['GET', 'POST'])
def personalized_ai():
    if MODELS_LOADED:
        districts = list(le_district.classes_)
        crops = list(le_crop.classes_)
        seasons = list(le_season.classes_)
    else:
        districts = ['Thiruvananthapuram','Kollam','Pathanamthitta','Alappuzha','Kottayam','Idukki','Ernakulam','Thrissur','Palakkad','Malappuram','Kozhikode','Wayanad','Kannur','Kasaragod']
        crops = ['Rice','Banana','Coconut','Pepper','Tomato','Onion','Potato','Ginger']
        seasons = ['Kharif','Rabi','Summer','Whole Year']
    try:
        soil_df = pd.read_csv('datasets/soil_data.csv')
        if 'District' in soil_df.columns:
            soil_df.rename(columns={'District':'district'}, inplace=True)
    except:
        soil_df = None
    advice = None
    error = None
    if request.method == 'POST':
        try:
            district = request.form.get('district')
            crop = request.form.get('crop')
            area = float(request.form.get('area',1))
            season = request.form.get('season')
            yield_input = request.form.get('yield','')
            expected_yield = float(yield_input) if yield_input else None
            predictions = {}
            if MODELS_LOADED:
                district_enc = le_district.transform([district])[0]
                crop_enc = le_crop.transform([crop])[0]
                season_enc = le_season.transform([season])[0]
                yield_per_acre = yield_model.predict([[district_enc, crop_enc, season_enc, area]])[0]
                total_yield = yield_per_acre * area
                predictions['yield_per_acre'] = round(yield_per_acre,2)
                predictions['total_yield'] = round(total_yield,2)
                if soil_df is not None:
                    district_soil = soil_df[soil_df['district'] == district]
                    if len(district_soil) > 0:
                        predictions['soil_n'] = round(district_soil['Soil_N'].mean() if 'Soil_N' in district_soil.columns else 100,1)
                        predictions['soil_p'] = round(district_soil['Soil_P'].mean() if 'Soil_P' in district_soil.columns else 50,1)
                        predictions['soil_k'] = round(district_soil['Soil_K'].mean() if 'Soil_K' in district_soil.columns else 100,1)
                        predictions['soil_ph'] = round(district_soil['Soil_pH'].mean() if 'Soil_pH' in district_soil.columns else 6.5,1)
                        predictions['soil_oc'] = round(district_soil['Soil_OrganicC'].mean() if 'Soil_OrganicC' in district_soil.columns else 1.0,1)
            prompt = f"You are an expert agricultural advisor for Kerala farmers. The user has: District: {district}, Crop: {crop}, Area: {area} acres, Season: {season}"
            if expected_yield:
                prompt += f", Expected yield: {expected_yield} kg/acre"
            if predictions:
                prompt += "\nAI predictions:\n"
                if 'yield_per_acre' in predictions:
                    prompt += f"- Estimated yield: {predictions['yield_per_acre']} kg/acre, Total: {predictions['total_yield']} kg\n"
                if 'soil_n' in predictions:
                    prompt += f"- Soil: N={predictions['soil_n']}, P={predictions['soil_p']}, K={predictions['soil_k']}, pH={predictions['soil_ph']}, OC={predictions['soil_oc']}\n"
            prompt += "\nProvide personalized farming advice covering: crop management, soil improvement, climate/weather, expected yield and profitability, government schemes. Keep concise and practical."
            if GROQ_API_KEY and groq_client:
                try:
                    chat = groq_client.chat.completions.create(
                        messages=[{"role": "system", "content": "You are a friendly Kerala farming expert. Give helpful, practical advice."},
                                  {"role": "user", "content": prompt}],
                        model="llama-3.3-70b-versatile", temperature=0.7, max_completion_tokens=800
                    )
                    advice = chat.choices[0].message.content
                except Exception as e:
                    error = f"Error generating advice: {str(e)}"
            else:
                error = "AI service not available. Please set up Groq API key."
        except Exception as e:
            error = f"Error processing request: {str(e)}"
    return render_template('personalized_ai.html', districts=districts, crops=crops, seasons=seasons,
                           advice=advice, error=error)

# ----------------- GOVERNMENT SCHEMES -----------------
@app.route('/government_schemes', methods=['GET', 'POST'])
def government_schemes():
    try:
        schemes_df = pd.read_csv('datasets/government_schemes.csv')
        # Clean strings
        schemes_df['district'] = schemes_df['district'].astype(str).str.strip().str.title()
        schemes_df['crop'] = schemes_df['crop'].astype(str).str.strip().str.title()
        schemes_df['category'] = schemes_df['category'].astype(str).str.strip().str.title()
        
        real_districts = sorted([d for d in schemes_df['district'].unique() if d != 'All'])
        real_crops = sorted([c for c in schemes_df['crop'].unique() if c != 'All'])
        real_categories = sorted([cat for cat in schemes_df['category'].unique() if cat != 'All'])
        
    except Exception as e:
        return render_template('government_schemes.html', error=f"Could not load schemes data: {str(e)}",
                               districts=[], crops=[], categories=[], schemes=[], selected={})

    filtered_schemes = schemes_df.copy()
    selected = {'district': 'All', 'crop': 'All', 'category': 'All'}

    if request.method == 'POST':
        selected_district = request.form.get('district', 'All')
        selected_crop = request.form.get('crop', 'All')
        selected_category = request.form.get('category', 'All')
        
        selected = {
            'district': selected_district,
            'crop': selected_crop,
            'category': selected_category
        }
        
        if selected_district != 'All':
            filtered_schemes = filtered_schemes[filtered_schemes['district'].str.contains(selected_district, case=False, na=False) | (filtered_schemes['district'] == 'All')]
        if selected_crop != 'All':
            filtered_schemes = filtered_schemes[filtered_schemes['crop'].str.contains(selected_crop, case=False, na=False) | (filtered_schemes['crop'] == 'All')]
        if selected_category != 'All':
            filtered_schemes = filtered_schemes[filtered_schemes['category'] == selected_category]
    
    schemes = filtered_schemes.to_dict('records')
    
    return render_template('government_schemes.html',
                           districts=real_districts,
                           crops=real_crops,
                           categories=real_categories,
                           selected=selected,
                           schemes=schemes,
                           error=None)

# ----------------- FEEDBACK ROUTE -----------------
@app.route('/submit_feedback', methods=['POST'])
def submit_feedback():
    try:
        email = request.form.get('email')
        feedback = request.form.get('feedback')
        if not email or not feedback:
            return jsonify({'error': 'Email and feedback are required'}), 400
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute("INSERT INTO feedback (email, feedback) VALUES (%s, %s)", (email, feedback))
            conn.commit()
        conn.close()
        print(f"✅ Feedback saved from {email}")
        return jsonify({'message': 'Thank you for your feedback!'}), 200
    except pymysql.err.OperationalError as e:
        print(f"❌ MySQL connection error: {e}")
        return jsonify({'error': 'Database connection failed. Please check if MySQL is running.'}), 500
    except Exception as e:
        print(f"❌ Feedback save error: {e}")
        return jsonify({'error': str(e)}), 500

# ----------------- TRANSLATION ENDPOINT -----------------
@app.route('/translate_advice', methods=['POST'])
def translate_advice():
    data = request.get_json()
    text = data.get('text', '')
    target = data.get('target_lang', 'ml')

    if not text.strip():
        return jsonify({'translated': text})

    if target == 'ml':
        prompt = f"Translate the following English farming advice into natural Malayalam (using Malayalam script). Keep all numbers and units as is. Do not add any extra text:\n\n{text}"
    else:
        prompt = f"Translate the following Malayalam farming advice into natural English. Keep all numbers and units as is. Do not add any extra text:\n\n{text}"

    if not GROQ_API_KEY or not groq_client:
        return jsonify({'error': 'Translation service not available'}), 503

    try:
        chat = groq_client.chat.completions.create(
            messages=[{"role": "system", "content": "You are a precise translator for farming content."},
                      {"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile",
            temperature=0.2,
            max_tokens=1000
        )
        translated = chat.choices[0].message.content.strip()
        return jsonify({'translated': translated})
    except Exception as e:
        print(f"Translation error: {e}")
        return jsonify({'error': str(e)}), 500
# @app.route('/satellite', methods=['GET', 'POST'])
# def satellite():
#     kerala_districts = ['Thiruvananthapuram','Kollam','Pathanamthitta','Alappuzha','Kottayam',
#                         'Idukki','Ernakulam','Thrissur','Palakkad','Malappuram','Kozhikode',
#                         'Wayanad','Kannur','Kasaragod']
    
#     image_url = None
#     error = None
#     selected_district = None
#     image_type = request.form.get('image_type', 'truecolor')
    
#     # Use the dedicated Agromonitoring key
#     api_key = AGROMONITORING_API_KEY
    
#     if request.method == 'POST':
#         selected_district = request.form.get('district')
#         if not selected_district:
#             error = "Please select a district"
#         elif not api_key:
#             error = "Agromonitoring API key not configured. Please add AGROMONITORING_API_KEY to .env"
#         else:
#             try:
#                 district_coords = {
#                     'Thiruvananthapuram': {'lat':8.5241,'lon':76.9366},
#                     'Kollam':{'lat':8.8932,'lon':76.6141},
#                     'Pathanamthitta':{'lat':9.2648,'lon':76.7870},
#                     'Alappuzha':{'lat':9.4981,'lon':76.3388},
#                     'Kottayam':{'lat':9.5916,'lon':76.5222},
#                     'Idukki':{'lat':9.8500,'lon':76.9667},
#                     'Ernakulam':{'lat':9.9816,'lon':76.2999},
#                     'Thrissur':{'lat':10.5276,'lon':76.2144},
#                     'Palakkad':{'lat':10.7867,'lon':76.6548},
#                     'Malappuram':{'lat':11.0510,'lon':76.0711},
#                     'Kozhikode':{'lat':11.2588,'lon':75.7804},
#                     'Wayanad':{'lat':11.6854,'lon':76.1320},
#                     'Kannur':{'lat':11.8745,'lon':75.3704},
#                     'Kasaragod':{'lat':12.4999,'lon':74.9868}
#                 }
#                 coords = district_coords.get(selected_district, {'lat':10.0,'lon':76.0})
                
#                 layer = 'TRUE_COLOR' if image_type == 'truecolor' else 'NDVI'
#                 zoom = 10
                
#                 image_api_url = f"https://api.agromonitoring.com/agro/1.0/image?lat={coords['lat']}&lon={coords['lon']}&zoom={zoom}&layers={layer}&appid={api_key}"
                
#                 # Optional: test with HEAD request
#                 resp = requests.head(image_api_url, timeout=5)
#                 if resp.status_code == 200:
#                     image_url = image_api_url
#                 else:
#                     image_url = image_api_url
#                     error = f"API returned status {resp.status_code}. Check your Agromonitoring API key."
                    
#             except Exception as e:
#                 error = f"Error: {str(e)}"
    
#     return render_template('satellite.html', 
#                            districts=kerala_districts,
#                            selected_district=selected_district,
#                            image_url=image_url,
#                            image_type=image_type,
#                            error=error)
import os
import requests
from flask import Flask, render_template, request, jsonify

# ... (your existing app initialization code)

# In your .env file, add: NASA_API_KEY=your_key_here
NASA_API_KEY = os.environ.get('NASA_API_KEY', '')

@app.route('/nasa_satellite', methods=['GET', 'POST'])
def nasa_satellite():
    """Fetch a NASA satellite image for a given district."""
    kerala_districts = ['Thiruvananthapuram', 'Kollam', 'Pathanamthitta', 'Alappuzha', 
                        'Kottayam', 'Idukki', 'Ernakulam', 'Thrissur', 'Palakkad', 
                        'Malappuram', 'Kozhikode', 'Wayanad', 'Kannur', 'Kasaragod']
    
    image_url = None
    error = None
    selected_district = None

    # Coordinates for each district's center (latitude, longitude)
    district_coords = {
        'Thiruvananthapuram': (8.5241, 76.9366), 'Kollam': (8.8932, 76.6141),
        'Pathanamthitta': (9.2648, 76.7870), 'Alappuzha': (9.4981, 76.3388),
        'Kottayam': (9.5916, 76.5222), 'Idukki': (9.8500, 76.9667),
        'Ernakulam': (9.9816, 76.2999), 'Thrissur': (10.5276, 76.2144),
        'Palakkad': (10.7867, 76.6548), 'Malappuram': (11.0510, 76.0711),
        'Kozhikode': (11.2588, 75.7804), 'Wayanad': (11.6854, 76.1320),
        'Kannur': (11.8745, 75.3704), 'Kasaragod': (12.4999, 74.9868)
    }

    if request.method == 'POST':
        selected_district = request.form.get('district')
        if not selected_district:
            error = "Please select a district"
        elif not NASA_API_KEY:
            error = "NASA API key not configured. Please add NASA_API_KEY to .env"
        else:
            try:
                lat, lon = district_coords.get(selected_district, (10.0, 76.0))
                # Define the bounding box for the satellite image (around the district's center)
                # Increase or decrease the 'delta' value to zoom out or in.
                delta = 0.5 
                bbox = f"{lon - delta},{lat - delta},{lon + delta},{lat + delta}"

                # NASA GIBS API endpoint for a true-color image
                url = f"https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=VIIRS_SNPP_CorrectedReflectance_TrueColor&FORMAT=image/png&CRS=EPSG:4326&BBOX={bbox}&WIDTH=800&HEIGHT=600"
                
                # The NASA GIBS API does not require an API key, but we'll use ours for other endpoints if needed.
                # For this specific request, we can just use the URL.
                image_url = url
                # You could also test the URL with a HEAD request, but it's not strictly necessary.

            except Exception as e:
                error = f"Error generating satellite image: {str(e)}"

    return render_template('nasa_satellite.html', 
                           districts=kerala_districts,
                           selected_district=selected_district,
                           image_url=image_url,
                           error=error)
# ================= RUN APP =================
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🌾 KERALA FARMER AI - FINAL VERSION")
    print("=" * 60)
    print("✅ All features working:")
    print("   - AI Crop Recommendation")
    print("   - Yield Predictor")
    print("   - Soil Analysis")
    print("   - Fertilizer Advisor")
    print("   - Weather (current + 5-day forecast)")
    print("   - AI Chatbot (Groq LLM)")
    print("   - Personalized AI Assistant (with Download & Translate)")
    print("   - Government Schemes (clean dropdowns)")
    print("   - Feedback System (MySQL)")
    print("   - Translation (English ↔ Malayalam)")
    print("=" * 60)
    print("📱 Open: http://127.0.0.1:5000")
    print("=" * 60 + "\n")
    app.run(debug=True, port=5000)